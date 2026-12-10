"""#895 の MLX 側（Mac だけ）: 製品の C3 で学習して validation を予測する。

初期重みと各 epoch の並びも書き出せる。

本文は prepare_data.py が書いた work/ から読む。学習ワーカーの仮想環境の python で動かす。
使い方:
  python mlx_side.py run <seed> cpu|gpu <出力 JSON>
  python mlx_side.py export-init   # data/init_*.f32・order_*.i32 を書き直す
"""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "trainer/src"))

import mlx.core as mx  # noqa: E402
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


def run(seed, device, out):
    examples = [TrainExample(input=r["input"], label=r["label"]) for r in rows("train")]
    val_rows = [(r["id"], r["input"]) for r in rows("validation")]
    req = SimpleNamespace(
        config={}, label_order=LABELS, max_bytes=MAX_BYTES, seed=seed, device=device
    )
    b = budget(device)
    t0 = time.perf_counter()
    trained = c3.C3Kind().train(examples, req, b)
    train_s = time.perf_counter() - t0
    preds = c3.predict_labels(trained, val_rows, b)
    lid = {lab: i for i, lab in enumerate(LABELS)}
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
