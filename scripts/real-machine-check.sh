#!/bin/sh
# Mac 実機での動作確認（項目 A〜K）を、PC を変えても同じ手順で再現する入口スクリプト。特定の TASK に対応しない横断の確認ツール
# （REQ-18・REQ-21・REQ-26・REQ-27・REQ-28・REQ-30・REQ-31・REQ-32・REQ-33・REQ-34・REQ-39・REQ-41〔K。TASK-41.11-1〕）。REQ-38 の
# sandbox 下の通信 0 件は `sandbox-monitor.sh` の担当で対象外。呼び出し元: 人が macOS 実機で直接実行する（`make real-machine-check
# ARGS='...'`。`make ci` には含めない）／crates/cli/tests/real_machine_check_script.rs（偽の make・cargo を使うテストハーネス）。本スクリプトは引数検証・作業ディレクトリの用意・
# CLI の特定だけを行い、項目の実行・要約・伏せ処理・record.json / record.md の生成は scripts/real_machine_check_record.py が行う（「実機」の証拠としての確定は人が行う）。
# 使い方: real-machine-check.sh --work-dir DIR [--items LIST] [--repeat N] [--quiet-machine] [--with-ci] [--p95-limit-us N]
#   [--package-limit-bytes N] [--overall-timeout-sec N] [--g-budget-seconds N] [--i-device cpu|gpu] [--k-package DIR] [--k-runs N]
#   `--key VALUE` と `--key=VALUE` の両方を受ける（値の範囲は引数検証が正）。--work-dir は必須で、存在しないか空、リポジトリ配下でないこと（物理パスで比較）。
#   --items: A〜K の部分集合（カンマ区切り・大文字・重複不可。既定 B,C,D,E,F,G,H,J。実行順は A→K）。E・J は B と一緒に指定する。
#     A（--with-ci が要る。通信しうる）・I（GPU を長く占有）・K（--k-package が必須。人が用意し読み取りのみ。REQ-41）は明示したときだけ実行する。
#   --quiet-machine: 静かな状態という人の申告。あり、かつ低電力モードがオフのときだけ p95 の区分が real_machine。
#   --i-device: I の証拠種別の申告（cpu→cpu_real_machine・gpu→gpu_real_machine_declared。既定 cpu）。train は現状 CPU 固定で、gpu は人が別手段で切り替えたときだけ指定する。
#   --overall-timeout-sec: 全体の上限（既定 14400 秒。契約に定めのない暫定値。REQ-39）。超えたら実行中の項目は failed・残りは not_run。
# 環境変数: FANDHE_EDGE_BIN は CLI のバイナリ（`/` を含むパス。不在・実行不能なら 64）で、未設定なら cargo build --locked --release で作る。
#   FANDHE_EDGE_MAKE_CMD・FANDHE_EDGE_CARGO_CMD・FANDHE_EDGE_TIME_CMD はテスト専用の代役（絶対パス）で、設定すると evidence_hint は test_harness。
# 契約:
#   - 引数の誤りは CLI・make・cargo を起動する前に {"code":"invalid_input","message":"<固定>"} を 1 行出して exit 64。
#   - 終了コード（REQ-21）: 全項目 ok なら 0、項目の失敗（未実行の要求項目を含む）や実行中の commit・worktree_clean・CLI の sha256 の変化は
#     10、スクリプト自身の実行不能や最終 JSON を stdout へ書けない場合は 70。stdout は最後に JSON を 1 つだけ（REQ-33）。パスは書かない。
#   - 子プロセスには上限時間と出力サイズ上限を設ける（REQ-39。値は real_machine_check_record.py の定数）。cargo は --locked、A 以外の子には
#     CARGO_NET_OFFLINE=true、全ての子に RUSTUP_AUTO_INSTALL=0（REQ-38）。環境採取は固定の絶対パスと最小の環境で起動し PATH・GIT_* を引き継がない。
#   - SIGINT・SIGTERM・SIGHUP は子のグループを止め、その時点までの record を書いて exit 70。2 回受けたら KILL して即 exit 70（record なし）。
# -f: パス名展開を止める（`--items '*'` がカレントのファイル名に化けて検証を通るのを防ぐ）
set -euf
# SIGPIPE で shell が死ぬと 141 になる。無視して printf の失敗を戻り値で受け、70 へ写す（REQ-21）
trap '' PIPE

# 固定メッセージの JSON を 1 行出して終了する。$1=終了コード $2=code 名 $3=固定メッセージ
fail() {
    # stdout へ書けなかった（閉じたパイプ・満杯）場合は本来の値によらず 70（REQ-21）
    if printf '{"code":"%s","message":"%s"}\n' "$2" "$3" 2>/dev/null; then
        exit "$1"
    fi
    exit 70
}

# ---- 引数の検証（ここで失敗したら make・cargo・CLI を起動しない） ----
work_dir=
items=B,C,D,E,F,G,H,J
repeat=50
quiet=0
with_ci=0
p95_limit=50000
pkg_limit=1000
g_budget=3600
i_device=cpu
k_package=
k_runs=20
overall_timeout=14400
seen=
while [ $# -gt 0 ]; do
    key=$1
    val=
    has_val=0
    case "$key" in
        --*=*)
            val=${key#*=}
            key=${key%%=*}
            has_val=1
            ;;
    esac
    case "$key" in
        --help)
            fail 0 ok "usage: real-machine-check.sh --work-dir DIR [--items LIST] [--repeat N] [--quiet-machine] [--with-ci] [--p95-limit-us N] [--package-limit-bytes N] [--overall-timeout-sec N] [--g-budget-seconds N] [--i-device cpu|gpu] [--k-package DIR] [--k-runs N]"
            ;;
        --quiet-machine | --with-ci)
            [ "$has_val" -eq 0 ] || fail 64 invalid_input "option does not take a value"
            case "$seen" in *" $key "*) fail 64 invalid_input "duplicate option" ;; esac
            seen="$seen $key "
            if [ "$key" = --quiet-machine ]; then quiet=1; else with_ci=1; fi
            shift
            continue
            ;;
        --work-dir | --items | --repeat | --p95-limit-us | --package-limit-bytes | --overall-timeout-sec | --g-budget-seconds | --i-device | --k-package | --k-runs) ;;
        *) fail 64 invalid_input "unknown option" ;;
    esac
    if [ "$has_val" -eq 0 ]; then
        [ $# -ge 2 ] || fail 64 invalid_input "missing option value"
        val=$2
        shift 2
    else
        shift
    fi
    case "$seen" in *" $key "*) fail 64 invalid_input "duplicate option" ;; esac
    seen="$seen $key "
    case "$key" in
        --work-dir) work_dir=$val ;;
        --items) items=$val ;;
        --repeat) repeat=$val ;;
        --p95-limit-us) p95_limit=$val ;;
        --package-limit-bytes) pkg_limit=$val ;;
        --overall-timeout-sec) overall_timeout=$val ;;
        --g-budget-seconds) g_budget=$val ;;
        --i-device) i_device=$val ;;
        --k-package) k_package=$val ;;
        --k-runs) k_runs=$val ;;
    esac
done

[ -n "$work_dir" ] || fail 64 invalid_input "--work-dir is required"

# --items: A〜K の部分集合（大文字・重複なし・空要素なし）。分割の前に文字種を絞る（二重の守り。
# 範囲指定 A-F は照合順序に左右されるため使わない）
case "$items" in
    *[!ABCDEFGHIJK,]*) fail 64 invalid_input "--items must be a comma-separated subset of A,B,C,D,E,F,G,H,I,J,K" ;;
    '' | ,* | *, | *,,*) fail 64 invalid_input "--items must be a comma-separated subset of A,B,C,D,E,F,G,H,I,J,K" ;;
esac
item_seen=
old_ifs=$IFS
IFS=,
for it in $items; do
    case "$it" in
        A | B | C | D | E | F | G | H | I | J | K) ;;
        *)
            IFS=$old_ifs
            fail 64 invalid_input "--items must be a comma-separated subset of A,B,C,D,E,F,G,H,I,J,K"
            ;;
    esac
    case "$item_seen" in
        *" $it "*)
            IFS=$old_ifs
            fail 64 invalid_input "--items must not contain duplicates"
            ;;
    esac
    item_seen="$item_seen $it "
done
IFS=$old_ifs
case "$item_seen" in
    *" A "*)
        [ "$with_ci" -eq 1 ] || fail 64 invalid_input "item A requires --with-ci (make ci may use the network)"
        ;;
esac
# E は B の成果物（package/ と train.jsonl）を使うため、B なしの指定は起動前に拒否する
case "$item_seen" in
    *" E "*)
        case "$item_seen" in
            *" B "*) ;;
            *) fail 64 invalid_input "item E requires item B" ;;
        esac
        ;;
esac

# J も B の成果物（B/project の package と版管理台帳）を旧プロジェクトとして使う
case "$item_seen" in
    *" J "*)
        case "$item_seen" in
            *" B "*) ;;
            *) fail 64 invalid_input "item J requires item B" ;;
        esac
        ;;
esac

# K と --k-package は対（片方だけは起動前に拒否する）
case "$item_seen" in
    *" K "*) [ -n "$k_package" ] || fail 64 invalid_input "item K requires --k-package" ;;
    *) [ -z "$k_package" ] || fail 64 invalid_input "--k-package requires item K" ;;
esac
case "$k_runs" in
    [1-9] | [1-9][0-9] | [1-9][0-9][0-9] | 1000) ;;
    *) fail 64 invalid_input "--k-runs must be an integer from 1 to 1000" ;;
esac

# 整数オプション（先頭 0 は拒否。桁数を制限して算術の桁あふれを避ける）
case "$repeat" in
    [1-9] | [1-9][0-9] | [1-9][0-9][0-9] | 1000) ;;
    *) fail 64 invalid_input "--repeat must be an integer from 1 to 1000" ;;
esac
case "$p95_limit" in
    [1-9] | [1-9][0-9]* ) ;;
    *) fail 64 invalid_input "--p95-limit-us must be an integer from 1 to 3600000000" ;;
esac
case "$p95_limit" in
    *[!0-9]* | ????????????????*) fail 64 invalid_input "--p95-limit-us must be an integer from 1 to 3600000000" ;;
esac
# 上限は定義ファイルの limits.max_infer_p95_us の上限（crates/core/src/definition.rs の
# MAX_LIMIT_INFER_P95_US = 3,600,000,000 µs）と対。超過を C-1 の register まで持ち越さず、
# ここで引数の誤り（64）にする。15 桁以内に絞った後なので算術の桁あふれは起きない
[ "$p95_limit" -le 3600000000 ] || fail 64 invalid_input "--p95-limit-us must be an integer from 1 to 3600000000"
case "$pkg_limit" in
    [1-9] | [1-9][0-9]*) ;;
    *) fail 64 invalid_input "--package-limit-bytes must be a positive integer" ;;
esac
case "$pkg_limit" in
    *[!0-9]* | ????????????????*) fail 64 invalid_input "--package-limit-bytes must be a positive integer" ;;
esac

case "$g_budget" in
    [1-9] | [1-9][0-9]*) ;;
    *) fail 64 invalid_input "--g-budget-seconds must be an integer from 1 to 921600" ;;
esac
case "$g_budget" in
    *[!0-9]* | ???????*) fail 64 invalid_input "--g-budget-seconds must be an integer from 1 to 921600" ;;
esac
# 上限は crates/train/src/search.rs の `MAX_SEARCH_BUDGET_SECONDS`（3600 × 256）と対。7 桁以上は
# 上で拒否済みのため算術の桁あふれは起きない
[ "$g_budget" -le 921600 ] || fail 64 invalid_input "--g-budget-seconds must be an integer from 1 to 921600"
case "$i_device" in
    cpu | gpu) ;;
    *) fail 64 invalid_input "--i-device must be cpu or gpu" ;;
esac

case "$overall_timeout" in
    [1-9] | [1-9][0-9]*) ;;
    *) fail 64 invalid_input "--overall-timeout-sec must be an integer from 1 to 86400" ;;
esac
case "$overall_timeout" in
    *[!0-9]* | ??????*) fail 64 invalid_input "--overall-timeout-sec must be an integer from 1 to 86400" ;;
esac
[ "$overall_timeout" -le 86400 ] || fail 64 invalid_input "--overall-timeout-sec must be an integer from 1 to 86400"

# パスを物理パスへ正規化する（未作成の末尾は字句的に連結。macOS に realpath -m が無いため）。
# 未作成部分に `..` を含む・祖先がディレクトリでない場合は 1 を返す。結果は canon_out へ入れる
canon_out=
canon_path() {
    _p=$1
    case "$_p" in /*) ;; *) _p="$PWD/$_p" ;; esac
    _rest=
    while [ ! -e "$_p" ] && [ ! -L "$_p" ]; do
        _base=${_p##*/}
        _p=${_p%/*}
        [ -n "$_p" ] || _p=/
        case "$_base" in
            '' | .) ;;
            ..) return 1 ;;
            *) _rest="/$_base$_rest" ;;
        esac
    done
    [ -d "$_p" ] || return 1
    _phys=$(cd -P -- "$_p" && pwd -P) || return 1
    canon_out="${_phys%/}$_rest"
}

# 末尾の `/` と `/.` を取り除いてから symlink を判定する（`link/` や `link/.` は `[ -L ]` が偽になり
# 拒否を通り抜けるため。`/` 単独は残す）
while :; do
    case "$work_dir" in
        */.) work_dir=${work_dir%/.} ;;
        ?*/) work_dir=${work_dir%/} ;;
        *) break ;;
    esac
    [ -n "$work_dir" ] || work_dir=/
done
if [ -e "$work_dir" ] || [ -L "$work_dir" ]; then
    if [ ! -d "$work_dir" ] || [ -L "$work_dir" ]; then
        fail 64 invalid_input "work directory is not a directory"
    fi
    [ -z "$(ls -A -- "$work_dir")" ] || fail 64 invalid_input "work directory is not empty"
fi
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P) || fail 70 runtime_error "cannot resolve repository root"
canon_path "$work_dir" || fail 64 invalid_input "cannot resolve work directory"
work_canon=$canon_out
# リポジトリには何も書かない。作業ディレクトリがリポジトリ配下（または同一・祖先）なら拒否する
case "$work_canon/" in
    "$root/"*) fail 64 invalid_input "work directory must be outside the repository" ;;
esac
case "$root/" in
    "$work_canon/"*) fail 64 invalid_input "work directory must be outside the repository" ;;
esac

# ---- 前提（python3・CLI・make/cargo の代役）。項目を起動する前に fail-closed で確認する ----
command -v python3 >/dev/null 2>&1 || fail 70 runtime_error "python3 is required"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1 \
    || fail 70 runtime_error "python3 3.9 or newer is required"

# 代役（テスト専用）は絶対パスの実行ファイルに限る（PATH で探さない。誤って別の実行ファイルを起動しない）
check_cmd() {
    [ -n "$2" ] || return 0
    case "$2" in
        /*) ;;
        *) fail 64 invalid_input "$1 must be an absolute path to an executable" ;;
    esac
    if [ ! -f "$2" ] || [ ! -x "$2" ]; then
        fail 64 invalid_input "$1 must be an absolute path to an executable"
    fi
}
check_cmd FANDHE_EDGE_MAKE_CMD "${FANDHE_EDGE_MAKE_CMD:-}"
check_cmd FANDHE_EDGE_CARGO_CMD "${FANDHE_EDGE_CARGO_CMD:-}"
check_cmd FANDHE_EDGE_TIME_CMD "${FANDHE_EDGE_TIME_CMD:-}"

# FANDHE_EDGE_BIN は絶対の物理パスへ正規化してから渡す（ハッシュを取る対象と実行する対象を同一にする）。
# 相対パスは呼び出し時のカレントを基準に解決し、`/` を含まない裸の名前は拒否する
bin_args=
if [ -n "${FANDHE_EDGE_BIN:-}" ]; then
    bin=$FANDHE_EDGE_BIN
    case "$bin" in
        */*) ;;
        *) fail 64 invalid_input "FANDHE_EDGE_BIN must be a path containing a slash" ;;
    esac
    case "$bin" in /*) ;; *) bin="$PWD/$bin" ;; esac
    bin_dir=$(cd -P -- "$(dirname -- "$bin")" 2>/dev/null && pwd -P) \
        || fail 64 invalid_input "FANDHE_EDGE_BIN must be a path to an executable file"
    bin="${bin_dir%/}/$(basename -- "$bin")"
    if [ ! -f "$bin" ] || [ ! -x "$bin" ]; then
        fail 64 invalid_input "FANDHE_EDGE_BIN must be a path to an executable file"
    fi
fi

# K のパッケージは読み取りだけ。末尾の `/` と `/.` を除き、symlink・非ディレクトリ・`-` 始まり等の
# 名前を拒否して、物理パスへ正規化する（値はメッセージに出さない）
if [ -n "$k_package" ]; then
    while :; do
        case "$k_package" in
            */.) k_package=${k_package%/.} ;;
            ?*/) k_package=${k_package%/} ;;
            *) break ;;
        esac
    done
    if [ ! -d "$k_package" ] || [ -L "$k_package" ]; then
        fail 64 invalid_input "--k-package must be a directory with a plain name"
    fi
    k_parent=$(cd -P -- "$(dirname -- "$k_package")" 2>/dev/null && pwd -P) \
        || fail 64 invalid_input "--k-package must be a directory with a plain name"
    k_base=$(basename -- "$k_package")
    case "$k_base" in
        '' | [!A-Za-z0-9_]* | *[!A-Za-z0-9._-]* | ?????????????????????????????????????????????????????????????????*)
            fail 64 invalid_input "--k-package must be a directory with a plain name"
            ;;
    esac
    k_package="${k_parent%/}/$k_base"
fi

# 作業ディレクトリ（最上位を含む）は本人だけが読み書きできる権限で作る
umask 077
mkdir -p -- "$work_canon" || fail 70 runtime_error "cannot create work directory"
chmod 700 "$work_canon" || fail 70 runtime_error "cannot create work directory"
# mktemp は O_EXCL で作るため、予測可能な名前への symlink 事前配置を辿らない（#359）
probe=$(mktemp "$work_canon/.write-probe.XXXXXX" 2>/dev/null) || fail 70 runtime_error "cannot write to work directory"
rm -f -- "$probe"

# 以降は python3 が項目の実行と記録を行い、stdout の JSON と終了コードを返す。
# 任意の引数は値があるときだけ展開する。未設定の CLI は python3 が cargo build の成果物から特定する
set -- run \
    --repo-root "$root" \
    --work-dir "$work_canon" \
    --items "$items" \
    --repeat "$repeat" \
    --p95-limit-us "$p95_limit" \
    --package-limit-bytes "$pkg_limit" \
    --overall-timeout-sec "$overall_timeout" \
    --g-budget-seconds "$g_budget" \
    --i-device "$i_device" \
    --k-runs "$k_runs"
[ -z "$k_package" ] || set -- "$@" --k-package "$k_package"
[ -z "${bin:-}" ] || set -- "$@" --bin "$bin" --bin-override
[ "$quiet" -eq 0 ] || set -- "$@" --quiet-machine
[ "$with_ci" -eq 0 ] || set -- "$@" --with-ci
# python 3.12 は閉じた fd 1 を /dev/null に開き直すため、record 側の emit は stdout の閉塞を
# 検出できず 0 を返す。起動前にシェル側で fd 1 を確かめ、閉じていれば環境変数で emit に
# 伝えて 70（runtime_error）にさせる（record は emit の前に書き終える。REQ-21・#676）。
# bash/dash とも閉じた fd への `>&1` は成功扱いになるため、/dev/fd/1 の有無で判定する。
# exec を保つのはシグナルを python が直接受けるため。
if [ ! -e /dev/fd/1 ]; then
  FANDHE_RMC_STDOUT_CLOSED=1
  export FANDHE_RMC_STDOUT_CLOSED
else
  # 外から持ち込まれた値で誤って 70 にしない
  unset FANDHE_RMC_STDOUT_CLOSED
fi
exec python3 -I "$root/scripts/real_machine_check_record.py" "$@"
