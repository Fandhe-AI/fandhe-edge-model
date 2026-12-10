"""#895: run.sh の結果ディレクトリを集計し、Markdown の表を出す（標準ライブラリのみ）。

使い方: python3 summarize.py <結果ディレクトリ>
"""

import json
import re
import statistics
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = [42, 43, 44]
ORDER = ["mlx-cpu", "mlx-gpu", "fa-cpu", "fa-metal", "fa-cuda"]
# (遅い側, 速い側)。両方あるときだけ倍率を出す
RATIOS = [
    ("fa-cpu", "mlx-cpu"),
    ("fa-metal", "mlx-gpu"),
    ("fa-metal", "fa-cpu"),
    ("fa-cuda", "fa-cpu"),
]


def read_i32(path: Path) -> list[int]:
    b = path.read_bytes()
    return [int.from_bytes(b[i : i + 4], "little", signed=True) for i in range(0, len(b), 4)]


def mem(path: Path) -> tuple[float | None, float | None]:
    """最大 RSS と peak memory footprint（MB）。macOS の time -l と GNU time -v を読む。"""
    if not path.exists():
        return None, None
    t = path.read_text(errors="replace")
    if m := re.search(r"(\d+)\s+maximum resident set size", t):
        fp = re.search(r"(\d+)\s+peak memory footprint", t)
        return int(m.group(1)) / 1e6, int(fp.group(1)) / 1e6 if fp else None
    if m := re.search(r"Maximum resident set size \(kbytes\): (\d+)", t):
        return int(m.group(1)) * 1024 / 1e6, None
    return None, None


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def fmt(v: float | None, unit: str = "") -> str:
    return "—" if v is None else f"{v:.0f}{unit}" if unit == "MB" else f"{v:.1f}{unit}"


def main() -> None:
    res = Path(sys.argv[1])
    gold = read_i32(HERE / "data/val_labels.i32")
    runs: dict[str, dict[int, dict]] = {}
    for impl in ORDER:
        for s in SEEDS:
            p = res / f"{impl}_{s}.json"
            if p.exists():
                j = json.loads(p.read_text())
                rss, fp = mem(res / f"{impl}_{s}.time")
                j["correct"] = sum(int(a == g) for a, g in zip(j["pred"], gold, strict=True))
                j["rss"], j["fp"] = rss, fp
                runs.setdefault(impl, {})[s] = j
    if not runs:
        sys.exit(f"no results in {res}")

    med = {}
    print(
        f"| | 学習時間の中央値 | 学習時間（seed {' / '.join(map(str, SEEDS))}）"
        f" | validation の正解（{len(gold)} 件中）"
        " | 最大 RSS の中央値 | peak memory footprint の中央値 |"
    )
    print("| --- | --- | --- | --- | --- | --- |")
    for impl, by_seed in runs.items():
        rs = [by_seed.get(s) for s in SEEDS]
        ts = [r["train_seconds"] for r in rs if r]
        med[impl] = statistics.median(ts)

        def m(k, rs=rs):
            vals = [r[k] for r in rs if r and r[k] is not None]
            return statistics.median(vals) if vals else None

        each = " / ".join("—" if r is None else f"{r['train_seconds']:.1f}" for r in rs)
        corr = " / ".join("—" if r is None else str(r["correct"]) for r in rs)
        print(
            f"| {impl} | {med[impl]:.1f} 秒 | {each} 秒 | {corr}"
            f" | {fmt(m('rss'), 'MB')} | {fmt(m('fp'), 'MB')} |"
        )

    print()
    for slow, fast in RATIOS:
        if slow in med and fast in med:
            print(f"- {slow} / {fast}（中央値の比）: {med[slow] / med[fast]:.2f} 倍")
    majority = max(gold.count(k) for k in set(gold))
    print(f"- 最も多いラベルだけを答えた場合の正解: {majority} / {len(gold)}")

    impls = list(runs)
    print(
        f"\n予測の違い（{len(gold)} 件のうち予測が違う件数）と"
        " McNemar（片方だけ正解の件数・両側正確検定の p）\n"
    )
    print("| 組 | seed | 予測が違う | 左だけ正解 | 右だけ正解 | p |")
    print("| --- | --- | --- | --- | --- | --- |")
    for i, a in enumerate(impls):
        for b in impls[i + 1 :]:
            for s in SEEDS:
                if s in runs[a] and s in runs[b]:
                    pa, pb = runs[a][s]["pred"], runs[b][s]["pred"]
                    diff = sum(x != y for x, y in zip(pa, pb, strict=True))
                    lo = sum(x == g != y for x, y, g in zip(pa, pb, gold, strict=True))
                    ro = sum(y == g != x for x, y, g in zip(pa, pb, gold, strict=True))
                    print(f"| {a} vs {b} | {s} | {diff} | {lo} | {ro} | {mcnemar_p(lo, ro):.3f} |")

    load = res / "load.jsonl"
    if load.exists():
        print("\n開始時の 1 分 load average\n")
        for line in load.read_text().splitlines():
            r = json.loads(line)
            print(f"- {r['tag']}: {r['load1']}（待ち {r['waited']} 秒）")


if __name__ == "__main__":
    main()
