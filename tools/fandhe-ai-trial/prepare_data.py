"""#895 の学習・validation データを、公開済みの PR の件名から作り直す（標準ライブラリのみ）。

元のデータ（2026-11-06 の commit-type）と同じ手順をたどり、各段の sha256 を照合する。
1. main の SHA `BASE` までの squash コミットから PR 番号を集める（357 件）
2. 各 PR のタイトルと PR 内コミットの見出しを GitHub の GraphQL で取る（gh が要る）
3. Conventional Commits の件名から type と説明文を取り出し、train.jsonl を作る
4. fandhe-edge の register・inspect で group 単位に分ける（seed 42。製品と同じ分割）
5. train 885 件・validation 97 件の説明文をバイト id にし、data/ へ書く

本文は work/（git 管理外）と data/ のバイト id にだけ置く。work/ が既にあれば作らずに止まる。
使い方:
  python3 prepare_data.py --fandhe-edge <fandhe-edge の実行ファイル>   # work/ を新しく作る
  python3 prepare_data.py --verify   # 測定が読む全ファイルの sha256 を照合するだけ
"""

# git・gh・fandhe-edge を引数リストで呼ぶ（shell を通さない）。gh・git は PATH から引く
# ruff: noqa: S603, S607
import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
WORK = HERE / "work"
DATA = HERE / "data"
OWNER, NAME = "Fandhe-AI", "fandhe-edge-model"
BASE = "d1f37fb08d6dc3db74b57d26d76a2648ba2077fa"  # #700 の squash コミット
TYPES = ["feat", "fix", "refactor", "perf", "test", "docs", "ci", "build", "chore"]
MAX_BYTES = 512
# 測定が読む全ファイル（HERE からの相対パス）と、#895 で使ったものの sha256
EXPECT = {
    "work/subjects.tsv": "e02e0dc69347a0caaae56c65bf49d9dc090e5ddb099c4ac9c01427e4c004e0c0",
    "work/src/train.jsonl": "886404b6e057fa1e1b52d6bd7034e1982241a6d2c43262d75b7aa9e7cc95dc35",
    "work/proj/split.json": "11a82b7fd4bf7c5362910140f2c109d7b6c90aca068a5359cfab802a433b3df1",
    "data/train_ids.i32": "d71f8e1a4a0d4b7a8a78e8b568b03e3aaaf17a85555d57b4cff2bd290a2d9f6a",
    "data/train_labels.i32": "324197495fe01011ad8a0ff5038229c0e57c1a88ebcb58b40b063f4a99334995",
    "data/val_ids.i32": "88f50865438e562f5103f8064e7654b81193966cdfeb2d6ed7854168367c9f64",
    "data/val_labels.i32": "522b59f1625ab32755a50834dbabc66f59f4867a8271be5a6cb59b5977565c1f",
    "work/train.jsonl": "5ec8479ed5d3673c8672f196a9a9bde64c6d6eba8fc5946061b0e5ef15f3e9a7",
    "work/validation.jsonl": "6de78d4156c24f42a63e30000411f47fd46eddaaa8fa984df4a5eac368d46fbb",
    "data/meta.json": "518e00a4fd892a9263db844f573a1689a69f0113d8e6510dda61a7dafaf402f9",
    "data/init_42.f32": "50b9fc8caec634e03853133d4cdf2243e9d3f3b3a6511a1218627d7048487f11",
    "data/init_43.f32": "bf9ac3455259f0f0bfc2e54a52e05f23ba6e41c7ce524b161a7c269b175fc6ce",
    "data/init_44.f32": "b6b72510c6b6f2ad26eec0a74447bbe572721ad0aa55d6d7225051214ae2e86f",
    "data/order_42.i32": "cf66d3920c6b8dfacfdb1f3f36522d695e0e5dd04344c827986422ceaeac943e",
    "data/order_43.i32": "3a232d3152f0d955ee35c450a58304d0b023da7dbb0274cfdfa318f54a121d33",
    "data/order_44.i32": "54b57a4edc0f88812a359d2d34abf027ef3f07c6ec57e3834b098be8a6dabb60",
}


def check(name: str, data: bytes) -> None:
    got = hashlib.sha256(data).hexdigest()
    if got != EXPECT[name]:
        sys.exit(f"sha256 mismatch: {name}: {got} (expected {EXPECT[name]})")
    print(f"ok {name}")


def verify_all() -> None:
    for name in EXPECT:
        path = HERE / name
        if not path.is_file():
            sys.exit(f"missing: {name}")
        check(name, path.read_bytes())


def pr_numbers() -> list[int]:
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{BASE}^{{commit}}"]).returncode:
        sys.exit(f"commit {BASE} not found: fetch the full history of {OWNER}/{NAME}")
    log = subprocess.run(
        ["git", "-C", str(REPO), "log", BASE, "--format=%s"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted({int(m.group(1)) for m in re.finditer(r"\(#(\d+)\)$", log, re.M)})


def graphql(fields: str) -> dict:
    q = f'query{{repository(owner:"{OWNER}",name:"{NAME}"){{{fields}}}}}'
    out = subprocess.run(
        ["gh", "api", "graphql", "-f", f"query={q}"], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)["data"]["repository"]


def subjects(prs: list[int]) -> bytes:
    """PR のタイトルと PR 内コミットの見出し（GitHub が 72 字前後で「…」に切る）。Merge は除く。"""
    rows = set()
    for i in range(0, len(prs), 50):
        chunk = prs[i : i + 50]
        r = graphql(
            "".join(
                f"p{n}:pullRequest(number:{n}){{title commits(first:100)"
                f"{{totalCount nodes{{commit{{messageHeadline}}}}}}}}"
                for n in chunk
            )
        )
        for n in chunk:
            pr = r[f"p{n}"]
            if pr["commits"]["totalCount"] > 100:
                sys.exit(f"PR #{n} has more than 100 commits")
            heads = [c["commit"]["messageHeadline"] for c in pr["commits"]["nodes"]]
            rows.update(f"{n}\t{s}" for s in [pr["title"], *heads] if not s.startswith("Merge "))
    # LC_ALL=C sort -u と同じ並び（UTF-8 のバイト順）
    return "".join(f"{r}\n" for r in sorted(rows, key=lambda s: s.encode())).encode()


def make_data(tsv: str, out: Path) -> None:
    """件名から train.jsonl・evaluation.jsonl・definition.json を作る（元と同じ手順）。"""
    pat = re.compile(r"^([a-z]+)(\([^)]*\))?!?:\s*(.+)$")
    rows, seen = [], set()
    for line in tsv.splitlines():
        pr, subj = line.split("\t", 1)
        m = pat.match(subj)
        if not m or m.group(1) not in TYPES:
            continue
        desc = m.group(3).strip()
        if desc in seen:
            continue
        seen.add(desc)
        rows.append((int(pr), m.group(1), desc))

    def is_eval(pr: int) -> bool:  # PR 単位で 15% を凍結評価用に
        return int(hashlib.sha256(f"seed42-{pr}".encode()).hexdigest(), 16) % 100 < 15

    with open(out / "train.jsonl", "w") as ft, open(out / "evaluation.jsonl", "w") as fe:
        for i, (pr, t, desc) in enumerate(sorted(rows)):
            rec = {"id": f"c-{i}", "input": desc, "output": {"intent": t}, "group_id": f"pr-{pr}"}
            (fe if is_eval(pr) else ft).write(json.dumps(rec, ensure_ascii=False) + "\n")
    definition = {
        "schema": "fandhe-edge-model-definition/v1",
        "name": "commit_type",
        "version": 1,
        "judgment_type": "single_select",
        "options": [
            {"id": t, "display_name": t, "description": f"Conventional Commits type '{t}'"}
            for t in TYPES
        ],
        "io": {"input": "bytes"},
    }
    (out / "definition.json").write_text(json.dumps(definition, ensure_ascii=False))


def load_encoder():
    """学習ワーカーのバイトエンコード（NFKC → 空白の圧縮 → UTF-8 バイト + 1）を読み込む。"""
    path = REPO / "trainer/src/fandhe_edge_trainer/encoding.py"
    spec = importlib.util.spec_from_file_location("encoding", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.encode_bytes


def to_i32(rows: list[list[int]]) -> bytes:
    width = max(len(r) for r in rows)
    flat = [v for r in rows for v in r + [0] * (width - len(r))]
    return b"".join(v.to_bytes(4, "little", signed=True) for v in flat)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fandhe-edge", type=Path)
    g.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        verify_all()
        return
    fe_bin = args.fandhe_edge.resolve()

    try:
        WORK.mkdir()
    except FileExistsError:
        sys.exit(f"{WORK} already exists: move it aside to regenerate")
    src = WORK / "src"
    src.mkdir()
    tsv = subjects(pr_numbers())
    check("work/subjects.tsv", tsv)
    (WORK / "subjects.tsv").write_bytes(tsv)
    make_data(tsv.decode(), src)
    check("work/src/train.jsonl", (src / "train.jsonl").read_bytes())

    proj = WORK / "proj"
    for step in (["register", "--definition", "src/definition.json"], ["inspect"]):
        subprocess.run([str(fe_bin), *step, "--project-dir", "proj"], cwd=WORK, check=True)
    check("work/proj/split.json", (proj / "split.json").read_bytes())

    split = json.loads((proj / "split.json").read_text())["splits"]
    recs = [json.loads(line) for line in (src / "train.jsonl").read_text().splitlines()]
    encode = load_encoder()
    lid = {t: i for i, t in enumerate(TYPES)}
    outputs = {}
    for part, prefix in (("train", "train"), ("validation", "val")):
        ids = set(split[part]["record_ids"])
        rows = [r for r in recs if r["id"] in ids]  # train.jsonl の並び
        outputs[f"data/{prefix}_ids.i32"] = to_i32([encode(r["input"], MAX_BYTES) for r in rows])
        outputs[f"data/{prefix}_labels.i32"] = to_i32([[lid[r["output"]["intent"]]] for r in rows])
        # MLX 側（mlx_side.py）が製品の学習コードへ渡す本文
        outputs[f"work/{part}.jsonl"] = "".join(
            json.dumps(
                {"id": r["id"], "input": r["input"], "label": r["output"]["intent"]},
                ensure_ascii=False,
            )
            + "\n"
            for r in rows
        ).encode()
    for name, data in outputs.items():  # 全部が合ってから書く
        check(name, data)
    for name, data in outputs.items():
        (HERE / name).write_bytes(data)
    verify_all()


if __name__ == "__main__":
    main()
