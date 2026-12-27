#!/usr/bin/env bash
# #895: fandhe-ai 0.17.2 で C3 を seed 42・43・44 で学習し、学習時間と validation の正解を表にする。
# - 前提: このリポの全履歴・gh（ログイン済み）・cargo・python3・C コンパイラ（Linux は perl・make も）
# - 手順: データの作り直しと sha256 照合 → ビルド → 実装ごとに交互に学習 → 集計（README.md）
# - 環境変数: IMPLS（既定は OS から決める）・LOAD_MAX（既定 12）・PROFILE=1（1 step の内訳も測る）
set -uo pipefail
cd "$(dirname "$0")" || exit 1
REPO=$(cd ../.. && pwd)
OS=$(uname -s)
LOAD_MAX=${LOAD_MAX:-12}
[[ $LOAD_MAX =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "error: LOAD_MAX must be a number" >&2; exit 1; }
MLX_PY=${MLX_PYTHON:-$REPO/trainer/.venv/bin/python}

step() { printf '\n== %s\n' "$*"; }
die() { echo "error: $*" >&2; exit 1; }

if [ -z "${IMPLS:-}" ]; then
  IMPLS="fa-cpu"
  if [ "$OS" = Darwin ]; then
    IMPLS="$IMPLS fa-metal"
    if [ -x "$MLX_PY" ]; then IMPLS="mlx-cpu mlx-gpu $IMPLS"; else echo "note: $MLX_PY not found, MLX skipped"; fi
  elif command -v nvidia-smi >/dev/null; then
    IMPLS="$IMPLS fa-cuda"
  fi
fi
# 下の read は先頭行しか読まないので、2 行目以降を黙って捨てないよう改行を拒む（#931）
[[ $IMPLS != *$'\n'* ]] || die "IMPLS must be a single line"
read -r -a IMPL_LIST <<< "$IMPLS"
# 結果のファイル名・c3trial の --device・summarize.py の列に使うので、扱う実装だけを通す（#910）。
# ビルドや results/ の作成より前に拒む
[ "${#IMPL_LIST[@]}" -gt 0 ] || die "IMPLS is empty"
for impl in "${IMPL_LIST[@]}"; do
  case $impl in
    mlx-cpu | mlx-gpu | fa-cpu | fa-metal | fa-cuda) ;;
    *) die "unknown impl in IMPLS: $impl (allowed: mlx-cpu mlx-gpu fa-cpu fa-metal fa-cuda)" ;;
  esac
done

for c in git gh cargo python3; do command -v "$c" >/dev/null || die "$c not found"; done

# work/ が無いときだけ新しく作る。既にあれば消さずに照合し、合わなければ止まる
if [ ! -e work ]; then
  step "fandhe-edge をビルドしてデータを作り直す"
  (cd "$REPO" && cargo build --release --locked -p fandhe-edge-cli) || die "build fandhe-edge failed"
  python3 -I prepare_data.py --fandhe-edge "$REPO/target/release/fandhe-edge" || die "prepare_data failed"
fi
step "測定が読む全ファイルの sha256 を照合する"
python3 -I prepare_data.py --verify || die "inputs differ from #895: move work/ aside and rerun to regenerate"

step "c3trial をビルドする（fandhe-ai 0.17.2）"
cargo build --release --locked --manifest-path c3trial/Cargo.toml --target-dir c3trial/target || die "build c3trial failed"
B=c3trial/target/release/c3trial


R=results/$(date +%Y%m%d-%H%M%S)
mkdir -p "$R"
{
  date
  uname -a
  if [ "$OS" = Darwin ]; then
    sysctl -n machdep.cpu.brand_string hw.ncpu hw.memsize
    pmset -g | grep -i lowpowermode
    pmset -g batt | head -1
  else
    nproc
    grep -m1 'model name' /proc/cpuinfo || true
    free -b | head -2
  fi
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  echo "IMPLS=$IMPLS LOAD_MAX=$LOAD_MAX"
} > "$R/env.txt" 2>&1

# 最大 RSS を取る /usr/bin/time の引数（無ければ測らない）
TIME=()
if [ "$OS" = Darwin ]; then TIME=(/usr/bin/time -l)
elif /usr/bin/time -v true >/dev/null 2>&1; then TIME=(/usr/bin/time -v)
else echo "note: GNU time not found, memory not measured"; fi

load1() {
  if [ "$OS" = Darwin ]; then sysctl -n vm.loadavg | awk '{print $2}'; else cut -d' ' -f1 /proc/loadavg; fi
}

run_one() {
  local impl=$1 seed=$2 tag="$1_$2" waited=0 l1
  while :; do
    l1=$(load1)
    awk -v l1="$l1" -v max="$LOAD_MAX" 'BEGIN { exit !(l1 + 0 < max + 0) }' && break
    [ "$waited" -ge 300 ] && break
    sleep 10
    waited=$((waited + 10))
  done
  echo "{\"tag\":\"$tag\",\"load1\":$l1,\"waited\":$waited}" >> "$R/load.jsonl"
  local cmd
  case $impl in
    mlx-cpu | mlx-gpu) cmd=("$MLX_PY" -I mlx_side.py run "$seed" "${impl#mlx-}" "$R/$tag.json") ;;
    fa-cpu | fa-metal | fa-cuda) cmd=("$B" train --data data --seed "$seed" --device "${impl#fa-}" --out "$R/$tag.json") ;;
    *) die "unknown impl: $impl" ;;
  esac
  ${TIME[@]+"${TIME[@]}"} "${cmd[@]}" 2> "$R/$tag.time"
  local rc=$?
  echo "$tag exit=$rc (load1 $l1, waited ${waited}s)"
  [ "$rc" -eq 0 ] || { tail -5 "$R/$tag.time"; rm -f "$R/$tag.json"; }
}

step "学習する（$IMPLS。周ごとに順番を入れ替える）"
SEEDS=(42 43 44)
n=${#IMPL_LIST[@]}
for r in 0 1 2; do
  for ((i = 0; i < n; i++)); do run_one "${IMPL_LIST[$(((i + r) % n))]}" "${SEEDS[$r]}"; done
done

if [ "${PROFILE:-0}" = 1 ]; then
  step "1 step の内訳を測る（seed 42 の並び・warmup 10・70 step の中央値）"
  for impl in "${IMPL_LIST[@]}"; do
    case $impl in fa-cpu | fa-metal | fa-cuda) "$B" profile --data data --device "${impl#fa-}" --steps 70 --warmup 10 --out "$R/profile_${impl#fa-}.jsonl" ;; esac
  done
fi

step "集計（$R/summary.md）"
python3 -I summarize.py "$R" | tee "$R/summary.md"
