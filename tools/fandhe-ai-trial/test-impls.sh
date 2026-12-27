#!/usr/bin/env bash
# #910: run.sh が IMPLS を許可リストで検証し、外れた値をビルドの前に拒むことを確かめる。
# PATH を dirname・uname だけに絞り、許可された値は「git not found」で止まる（ビルドへ進まない）
set -u
cd "$(dirname "$0")" || exit 1
BASH_BIN=$(command -v bash)
# 準備に失敗したら、空の $bin で trap や check へ進まないよう即終了する（#931）
bin=$(mktemp -d) || exit 1
trap 'rm -f "$bin/dirname" "$bin/uname"; rmdir "$bin"' EXIT
ln -s "$(command -v dirname)" "$bin/dirname" || exit 1
ln -s "$(command -v uname)" "$bin/uname" || exit 1
fail=0

check() { # check <IMPLS> <stderr に含まれるべき文字>
  local err
  err=$(IMPLS=$1 PATH=$bin "$BASH_BIN" run.sh 2>&1 >/dev/null)
  if [ $? -ne 1 ] || [[ $err != *"$2"* ]]; then
    echo "FAIL: IMPLS='$1': want exit 1 with '$2', got: $err"
    fail=1
  fi
}

check "fa-evil" "unknown impl in IMPLS: fa-evil"
check "fa-cpu fa-../x" "unknown impl in IMPLS: fa-../x"
check "cpu" "unknown impl in IMPLS: cpu"
check "   " "IMPLS is empty"
check $'fa-cpu\nfa-evil' "IMPLS must be a single line"
check "mlx-cpu mlx-gpu fa-cpu fa-metal fa-cuda" "git not found"
[ "$fail" -eq 0 ] && echo "ok"
exit "$fail"
