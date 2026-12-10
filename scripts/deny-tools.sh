#!/usr/bin/env bash
# tools/ 配下の計測用の独立 crate を、それぞれ専用の deny.toml で cargo deny にかける。
# - 対象: git が追跡する tools/*/Cargo.toml（製品の workspace の外。.claude/rules/dependency-policy.md）
# - 前提: PIN_CARGO_DENY_VERSION（Makefile が定義元）。対象が無ければ何もせず成功する
# - --config を必ず渡す: 省略すると cargo-deny は作業ディレクトリ（ルート）の deny.toml を使うため
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./lib.sh
source "${DIR}/lib.sh"

reject_args "$(basename "$0")" "$@"

# git の失敗で対象 0 件に見えて skip しないよう、先に作業ツリーであることを確かめる
git rev-parse --is-inside-work-tree >/dev/null
manifests=()
while IFS= read -r -d '' m; do
  case "$m" in
    */target/*)
      echo "error: ${m} is under a target/ directory (not checked by check-dependency-approvals)" >&2
      exit 1
      ;;
  esac
  manifests+=("$m")
done < <(git ls-files -z -- 'tools/Cargo.toml' 'tools/*/Cargo.toml')
if [ "${#manifests[@]}" -eq 0 ]; then
  echo "skip: no tool workspaces under tools/"
  exit 0
fi

ensure_cargo_deny
for m in "${manifests[@]}"; do
  dir="$(dirname "$m")"
  if [ ! -f "${dir}/deny.toml" ] || [ -L "${dir}/deny.toml" ]; then
    echo "error: ${dir}/deny.toml is missing" >&2
    exit 1
  fi
  echo "cargo deny: ${dir}"
  cargo deny --manifest-path "$m" --locked --config "${dir}/deny.toml" \
    check advisories bans licenses sources
done
