"""#895 の MLX 側（Mac だけ）: 製品の C3 の部品で学習して validation を予測する。

学習ループは `c3.C3Kind.train` と同じ手順。初期重みと各 epoch の並びは c3trial と同じ
data/init_<seed>.f32・order_<seed>.i32 を読む（export-init が書き出す）。
計時は c3trial と同じく、初期化とエンコードの後の学習ループだけ（毎バッチの資源検査は
c3trial に無いので省く）。

本文は prepare_data.py が書いた work/ から読む。学習ワーカーの仮想環境の python で動かす。
使い方:
  python mlx_side.py run <seed> cpu|gpu <出力 JSON>
  python mlx_side.py export-init   # data/init_*.f32・order_*.i32 を書き直す
"""

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "trainer/src"))

# E402: fandhe_edge_trainer は上の sys.path の追加の後でないと読めないため、import を後ろに置く
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
import numpy as np  # noqa: E402

from fandhe_edge_trainer import budget as budget_mod  # noqa: E402
from fandhe_edge_trainer.contract import TrainExample  # noqa: E402
from fandhe_edge_trainer.kinds import c3  # noqa: E402

WORK = HERE / "work"
DATA = HERE / "data"
CFG = c3.DEFAULT_CONFIG
MAX_BYTES = 512
LABELS = json.loads((DATA / "meta.json").read_text())["labels"]


def rows(part):
    return [json.loads(line) for line in (WORK / f"{part}.jsonl").read_text().splitlines()]


def budget(device):
    return budget_mod.ResourceBudget(wall_seconds=3600, rss_bytes=16 << 30, device=device)


def load_init(model, seed):
    """data/init_<seed>.f32 を model へ入れる。並びと転置は export_init と同じ。"""
    flat = np.fromfile(DATA / f"init_{seed}.f32", dtype=np.float32)
    p = model.parameters()
    targets = [("embed", None, "weight", None)]
    for i in range(len(CFG["widths"])):
        targets += [("convs", i, "weight", (0, 2, 1)), ("convs", i, "bias", None)]
    targets += [("out", None, "weight", (1, 0)), ("out", None, "bias", None)]
    off = 0
    for name, i, key, perm in targets:
        node = p[name] if i is None else p[name][i]
        shape = node[key].shape
        saved = shape if perm is None else tuple(shape[j] for j in perm)
        n = math.prod(saved)
        part = flat[off : off + n]
        if part.size != n:
            sys.exit(f"init_{seed}.f32 is too short")
        w = part.reshape(saved)
        node[key] = mx.array(w if perm is None else np.transpose(w, perm))
        off += n
    if off != flat.size:
        sys.exit(f"init_{seed}.f32 is too long")
    model.update(p)


def load_order(seed, n):
    """data/order_<seed>.i32 を [epochs, n] で読む。各 epoch が 0..n の並べ替えでなければ止める。"""
    order = np.fromfile(DATA / f"order_{seed}.i32", dtype=np.int32)
    if order.size != CFG["epochs"] * n:
        sys.exit(f"order_{seed}.i32: expected {CFG['epochs'] * n} rows")
    order = order.reshape(CFG["epochs"], n)
    if not (np.sort(order, axis=1) == np.arange(n)).all():
        sys.exit(f"order_{seed}.i32 is not a permutation per epoch")
    return order


def run(seed, device, out):
    examples = [TrainExample(input=r["input"], label=r["label"]) for r in rows("train")]
    val_rows = [(r["id"], r["input"]) for r in rows("validation")]
    lid = {lab: i for i, lab in enumerate(LABELS)}
    b = budget(device)
    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    # 構築は C3Kind.train と同じ順に行い、dropout の乱数の進み方を揃える。
    # 重みは保存済みの値で上書きする
    mx.random.seed(seed)
    model = c3.ByteCNN(
        len(LABELS), CFG["emb"], CFG["filters"], tuple(CFG["widths"]), CFG["dropout"]
    )
    load_init(model, seed)
    mx.eval(model.parameters())
    c3._zero_pad_row(model)
    orders = load_order(seed, len(examples))
    opt = optim.AdamW(learning_rate=CFG["lr"], weight_decay=CFG["weight_decay"])
    ids_arr = c3._encode_examples(examples, MAX_BYTES, b)
    labels_arr = np.array([lid[ex.label] for ex in examples], dtype=np.int32)

    def loss_fn(mdl, x, m, y):
        return nn.losses.cross_entropy(mdl(x, m), y, reduction="mean")

    step = nn.value_and_grad(model, loss_fn)
    bs = CFG["batch_size"]
    model.train()
    t0 = time.perf_counter()
    for order in orders:
        for start in range(0, len(order), bs):
            idx = order[start : start + bs]
            x_np = ids_arr[idx]
            x, m = mx.array(x_np), mx.array((x_np > 0).astype(np.float32))
            loss, grads = step(model, x, m, mx.array(labels_arr[idx]))
            opt.update(model, grads)
            c3._zero_pad_row(model)
            mx.eval(model.parameters(), opt.state, loss)
            if not math.isfinite(float(loss.item())):
                sys.exit("loss became non-finite")
    train_s = time.perf_counter() - t0
    model.eval()
    trained = c3.C3TrainedModel(
        model=model,
        config=dict(CFG),
        label_order=list(LABELS),
        max_bytes=MAX_BYTES,
        seed=seed,
        epochs_run=CFG["epochs"],
        resource_budget=b,
    )
    preds = c3.predict_labels(trained, val_rows, b)
    rec = {
        "impl": f"mlx-{device}",
        "seed": seed,
        "train_seconds": train_s,
        "pred": [lid[r["predicted_label"]] for r in preds],
    }
    Path(out).write_text(json.dumps(rec))


def export_init():
    """c3.py の C3Kind.train と同じ順（seed → 構築 → 詰め物行ゼロ）の初期重みと、epoch ごとの並び。

    重みの順: embed, (conv w を [out, in, k] に転置, conv b) x3, out w を転置, out b。
    """
    n_train = len(rows("train"))
    mx.set_default_device(mx.cpu)
    for seed in (42, 43, 44):
        mx.random.seed(seed)
        m = c3.ByteCNN(
            len(LABELS), CFG["emb"], CFG["filters"], tuple(CFG["widths"]), CFG["dropout"]
        )
        mx.eval(m.parameters())
        c3._zero_pad_row(m)
        p = m.parameters()
        ws = [np.array(p["embed"]["weight"], dtype=np.float32)]
        for i in range(len(CFG["widths"])):
            ws.append(np.transpose(np.array(p["convs"][i]["weight"], dtype=np.float32), (0, 2, 1)))
            ws.append(np.array(p["convs"][i]["bias"], dtype=np.float32))
        ws.append(np.array(p["out"]["weight"], dtype=np.float32).T)
        ws.append(np.array(p["out"]["bias"], dtype=np.float32))
        flat = np.concatenate([np.ascontiguousarray(w).ravel() for w in ws]).astype(np.float32)
        flat.tofile(DATA / f"init_{seed}.f32")
        rng = np.random.default_rng(seed)  # c3.py の学習ループと同じ並び
        order = np.stack([rng.permutation(n_train) for _ in range(CFG["epochs"])]).astype(np.int32)
        order.tofile(DATA / f"order_{seed}.i32")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "export-init":
        export_init()
    else:
        sys.exit(f"unknown command: {sys.argv[1]}")
