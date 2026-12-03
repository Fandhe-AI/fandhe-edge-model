#!/bin/sh
# sandbox（通信遮断）下で `fandhe-edge` の 7 工程（register → inspect → train → select → evaluate〔評価データがあるとき、選定された候補に凍結した評価データを
# 1 回だけ適用。REQ-27〕→ package → infer）を順に実行し、通信なしで完走することを確認する（REQ-38・TASK-38.1-1。出典は PoC-14・PoC-16）。
# 呼び出し元: 人が macOS 実機で直接実行する（REQ-38 の実機確認は人の担当）／`sandbox-monitor.sh`（TASK-38.1-2）／
#   crates/cli/tests/sandbox_run_script.rs（偽の launcher を使うテストハーネス）。拒否ログの監視・陽性対照は担当外。
# 使い方: sandbox-run.sh --definition PATH --project-dir DIR --out-dir DIR [--candidates N] [--infer-text TEXT] [--smoke] [--extended]
#   `--key VALUE` と `--key=VALUE` の両方を受ける。--project-dir は存在しないこと、--out-dir は存在しないか空で、両者が同一・包含関係に
#   ないこと（物理パスで比較。既存の内容は削除・上書きしない）。違反は invalid_input(64)。
# 契約:
#   - 各工程を `<launcher> -p '(version 1)(allow default)(deny network*)' <bin> <工程> ...` で起動する。プロファイルは定数で弱める経路を設けない。
#     train のワーカー（Python）の子も sandbox を継承する前提（PoC-16 の実測）。launcher は絶対パス /usr/bin/sandbox-exec 固定で、テスト専用の
#     FANDHE_EDGE_SANDBOX_EXEC は stdout と run.meta.json に sandbox_exec_override:true・evidence_hint:"test_harness" を記録する。
#     launcher が実行可能な通常ファイルでなければ CLI を起動せず runtime_error(70)（fail-closed）。陽性対照は monitor が行う（TASK-38.2）。
#   - `--extended`: 7 工程の後、別プロジェクト <project-dir>-extended（存在しないこと）で register・inspect・`train --all --smoke`・
#     `--status`・`--cancel` を実行し、本プロジェクトの package へ `infer --version-ledger <project-dir>/version_ledger.json --version-id v1`
#     を実行する。--smoke との併用は 64、evaluate が skipped なら 70。評価ありの evaluate は calibration・abstention がオブジェクトであることも検証する。
#   - 工程が 0 以外ならそこで停止する。evaluate の status:"skipped"（exit 0）は続行し skipped と記録する（REQ-17）。終了コード（REQ-21）:
#     全工程 0 なら 0、停止時はその工程の終了コード（7 種のみ。契約外は 70）、検証エラー 64、launcher・バイナリの不在・期限切れ・出力超過 70。
#   - exit 0 の工程の stdout は単一の JSON オブジェクトで、工程ごとの契約（TASK-33.1-2）に合うこと（step・status。code は欠如可でトップレベルにあれば "ok"。
#     infer は step を持たず id・predicted_label が要り、11・12 は status が out_of_scope・abstain なら完了）。外れたら 70。stdout は集計 JSON 1 行（REQ-33）で、利用者の値・argv の値は出さず記録しない。
#   - 資源上限（REQ-39）: 工程ごとの期限 FANDHE_EDGE_SANDBOX_STEP_TIMEOUT_SECS（1〜86400 秒、不正値は既定 3600）、stdout 1 MiB・stderr 8 MiB。
#     超過はプロセスグループごと KILL して 70。stdin は /dev/null。プロセス管理は cli-infer-noninteractive.sh と同じ構造（共通化は別課題）。出力先は <out-dir>/run.meta.json のみで、工程の本文は永続化しない。
# 前提: cargo build・uv sync は sandbox の外で先に済ませる（REQ-38）。バイナリは FANDHE_EDGE_BIN（無ければ ${CARGO_TARGET_DIR:-<repo>/target}/debug/
#   fandhe-edge）、学習ワーカーは FANDHE_EDGE_TRAINER_DIR（絶対パス）。--definition・--project-dir はカレント配下（REQ-39）。package は <project-dir>/package。
set -eu

# 期限監視のプロセスグループ隔離（set -m）と process substitution のため通常モードの
# bash で再実行する（1 回だけ。無ければ fail-closed）
if [ -z "${BASH_VERSION:-}" ] || [ -o posix ]; then
    if [ -z "${FANDHE_EDGE_REEXEC:-}" ] && command -v bash >/dev/null 2>&1; then
        FANDHE_EDGE_REEXEC=1
        export FANDHE_EDGE_REEXEC
        exec bash "$0" ${1+"$@"}
    fi
    printf '%s\n' '{"code":"runtime_error","message":"bash is required for process group isolation"}'
    exit 70
fi

PROFILE='(version 1)(allow default)(deny network*)'
DEFAULT_LAUNCHER=/usr/bin/sandbox-exec
MAX_OUT_BYTES=1048576
MAX_ERR_BYTES=8388608

# 固定メッセージの JSON を 1 行出して終了する。$1=終了コード $2=code 名 $3=固定メッセージ
fail() {
    printf '{"code":"%s","message":"%s"}\n' "$2" "$3"
    exit "$1"
}

# ---- 引数の検証（ここで失敗したら CLI を起動しない） ----
definition=
project_dir=
out_dir=
candidates=1
infer_text='sandbox check 0123456789'
smoke=0
extended=0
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
            fail 0 ok "usage: sandbox-run.sh --definition PATH --project-dir DIR --out-dir DIR [--candidates N] [--infer-text TEXT] [--smoke] [--extended]"
            ;;
        --extended)
            [ "$has_val" -eq 0 ] || fail 64 invalid_input "option does not take a value"
            case "$seen" in *" extended "*) fail 64 invalid_input "duplicate option" ;; esac
            seen="$seen extended "
            extended=1
            shift
            continue
            ;;
        --smoke)
            [ "$has_val" -eq 0 ] || fail 64 invalid_input "option does not take a value"
            case "$seen" in *" smoke "*) fail 64 invalid_input "duplicate option" ;; esac
            seen="$seen smoke "
            smoke=1
            shift
            continue
            ;;
        --definition | --project-dir | --out-dir | --candidates | --infer-text) ;;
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
        --definition) definition=$val ;;
        --project-dir) project_dir=$val ;;
        --out-dir) out_dir=$val ;;
        --candidates) candidates=$val ;;
        --infer-text) infer_text=$val ;;
    esac
done

[ -n "$definition" ] || fail 64 invalid_input "--definition is required"
[ -n "$project_dir" ] || fail 64 invalid_input "--project-dir is required"
[ -n "$out_dir" ] || fail 64 invalid_input "--out-dir is required"
case "$candidates" in
    [1-9] | [1-9][0-9]) ;;
    *) fail 64 invalid_input "--candidates must be an integer from 1 to 16" ;;
esac
[ "$candidates" -le 16 ] || fail 64 invalid_input "--candidates must be an integer from 1 to 16"
if [ -e "$project_dir" ] || [ -L "$project_dir" ]; then
    fail 64 invalid_input "project directory already exists"
fi
if [ -e "$out_dir" ] || [ -L "$out_dir" ]; then
    if [ ! -d "$out_dir" ] || [ -L "$out_dir" ]; then
        fail 64 invalid_input "output directory is not a directory"
    fi
    [ -z "$(ls -A -- "$out_dir")" ] || fail 64 invalid_input "output directory is not empty"
fi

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
canon_project=
canon_path "$project_dir" || fail 64 invalid_input "cannot resolve project directory"
canon_project=$canon_out
canon_path "$out_dir" || fail 64 invalid_input "cannot resolve output directory"
# --out-dir の作成が未作成の --project-dir を先に作ってしまわないよう、同一・包含を拒否する
case "$canon_out/" in
    "$canon_project/"*) fail 64 invalid_input "output directory must be separate from project directory" ;;
esac
case "$canon_project/" in
    "$canon_out/"*) fail 64 invalid_input "output directory must be separate from project directory" ;;
esac

# --extended の別プロジェクト（train --all は既存の候補ディレクトリを拒否するため分ける）
# 末尾の `/` は外してから付ける（`<dir>/-extended` で元のプロジェクトの中を指さない。`/` のみは既存の検証が拒否）
_pd=$project_dir
while [ "${_pd%/}" != "$_pd" ] && [ -n "${_pd%/}" ]; do _pd=${_pd%/}; done
ext_project="${_pd}-extended"
if [ "$extended" -eq 1 ]; then
    # 評価の省略を拒否する（smoke は evaluate を起動しない。REQ-17・REQ-27）
    [ "$smoke" -eq 0 ] || fail 64 invalid_input "--extended cannot be combined with --smoke"
    if [ -e "$ext_project" ] || [ -L "$ext_project" ]; then
        fail 64 invalid_input "extended project directory already exists"
    fi
    canon_path "$ext_project" || fail 64 invalid_input "cannot resolve extended project directory"
    _ext=$canon_out
    canon_path "$out_dir" || fail 64 invalid_input "cannot resolve output directory"
    case "$canon_out/" in
        "$_ext/"*) fail 64 invalid_input "output directory must be separate from project directory" ;;
    esac
    case "$_ext/" in
        "$canon_out/"*) fail 64 invalid_input "output directory must be separate from project directory" ;;
    esac
fi

# ---- 前提（launcher・バイナリ）。CLI を起動する前に fail-closed で確認する ----
override=false
launcher=$DEFAULT_LAUNCHER
if [ -n "${FANDHE_EDGE_SANDBOX_EXEC:-}" ]; then
    launcher=$FANDHE_EDGE_SANDBOX_EXEC
    override=true
fi
if [ ! -f "$launcher" ] || [ ! -x "$launcher" ]; then
    fail 70 runtime_error "sandbox launcher not found or not executable"
fi
if [ -n "${FANDHE_EDGE_BIN:-}" ]; then
    bin=$FANDHE_EDGE_BIN
else
    root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
    bin="${CARGO_TARGET_DIR:-$root/target}/debug/fandhe-edge"
fi
if [ ! -f "$bin" ] || [ ! -x "$bin" ]; then
    fail 70 runtime_error "fandhe-edge binary not found or not executable"
fi

# 工程ごとの期限（先頭 0 は算術式で 8 進解釈されるため不正値として既定へ戻す）
step_timeout=${FANDHE_EDGE_SANDBOX_STEP_TIMEOUT_SECS:-3600}
case "$step_timeout" in
    '' | *[!0-9]* | 0* | ??????) step_timeout=3600 ;;
esac
[ "$step_timeout" -le 86400 ] || step_timeout=3600

mkdir -p -- "$out_dir" || fail 70 runtime_error "cannot create output directory"
# 書き込み不能な既存の空ディレクトリを工程実行の前に検出する（set -e で JSON なしに終了させない。REQ-21・REQ-33）
probe="$out_dir/.write-probe.$$"
{ : >"$probe"; } 2>/dev/null || fail 70 runtime_error "cannot write run record"
rm -f -- "$probe"

work=$(mktemp -d) || fail 70 runtime_error "cannot create temporary directory"
child=
wd=
reaped=1
# 終了時の後始末。未回収の工程グループと監視役が残っていれば KILL する
cleanup() {
    if [ "$reaped" -eq 0 ] && [ -n "$child" ]; then
        kill -s KILL -- "-$child" 2>/dev/null || true
    fi
    if [ -n "$wd" ]; then
        kill -s KILL -- "-$wd" 2>/dev/null || true
    fi
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 70' TERM INT HUP

# 工程グループ（pgid = $child）に属するプロセスの PID を run_pids へ集める。拒否ログ
# （sandbox-monitor.sh・sandbox_deny_report.py）が「本ツール起因」を PID で照合するための
# 記録で、run.meta.json の process_pids に書く（REQ-38・TASK-38.1-2）。pgrep の取得は
# ポーリング間隔（0.1 秒）ごとで、それより短命なプロセスは記録できない（その拒否は
# 帰属不明として pending になる。過大に本ツール起因と断定しない側）。上限 MAX_RUN_PIDS 件。
run_pids=
run_pid_n=0
MAX_RUN_PIDS=4096
sample_pids() {
    [ "$run_pid_n" -lt "$MAX_RUN_PIDS" ] || return 0
    # pgrep -g は工程グループの PID を 1 行 1 件で直接列挙する（ps の列幅・桁あふれに依存しない。
    # macOS・Linux の procps 共通）。pgrep が無い・失敗・空の場合は何も記録しない
    # （その拒否は帰属不明 pending になる。fail-closed）
    _new=$(pgrep -g "$child" 2>/dev/null | awk -v seen="$run_pids" '
        BEGIN { n = split(seen, a, " "); for (i = 1; i <= n; i++) s[a[i]] = 1 }
        $1 ~ /^[0-9]+$/ && !($1 in s) { s[$1] = 1; printf "%s ", $1 }') || return 0
    for _p in $_new; do
        [ "$run_pid_n" -lt "$MAX_RUN_PIDS" ] || break
        run_pids="$run_pids$_p "
        run_pid_n=$((run_pid_n + 1))
    done
}

# 工程グループに生存プロセスが残っているか。0=生存 1=なし 2=一覧取得失敗（生存不明）
group_alive() {
    _ps=$(ps -A -o pgid= -o stat= 2>/dev/null) || return 2
    [ -n "$_ps" ] || return 2
    printf '%s\n' "$_ps" | awk -v g="$child" '
        $1 == g && $2 !~ /^Z/ { found = 1 }
        END { exit found ? 0 : 1 }'
}

utc_now() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# 終了コードから 7 種の code 名へ写す（fixtures/exitcode/exit_codes.json と同一。REQ-21）
code_name() {
    case "$1" in
        0) echo ok ;;
        10) echo judged_fail ;;
        11) echo out_of_scope ;;
        12) echo pending ;;
        20) echo limit_exceeded ;;
        64) echo invalid_input ;;
        *) echo runtime_error ;;
    esac
}

steps_json=
steps_meta=
step_no=0
failed_step=null
final_rc=0
step_rc=0

# 1 工程を sandbox 下で起動し、契約内へ写した終了コードを step_rc に入れる。
# 引数: <ファイル接頭辞> <CLI の argv...>
run_step() {
    prefix=$1
    shift
    so="$work/$prefix.stdout"
    se="$work/$prefix.stderr"
    rcf="$work/rc"
    rm -f "$rcf" "$rcf.tmp"
    : >"$so"
    : >"$se"
    # テスト専用の絞り込み: STEP_TIMEOUT_ONLY が設定されていれば、その工程名だけに短い期限を掛け、
    # 他工程は既定 3600 秒にする（負荷下で前段が短い期限を超えるのを避ける。未設定なら全工程に掛ける）
    this_timeout=$step_timeout
    if [ -n "${FANDHE_EDGE_SANDBOX_STEP_TIMEOUT_ONLY:-}" ] && [ "$name" != "$FANDHE_EDGE_SANDBOX_STEP_TIMEOUT_ONLY" ]; then
        this_timeout=3600
    fi
    deadline=$((SECONDS + this_timeout + 1))
    # 工程は set -m で独立したプロセスグループ（pgid = 子の PID）として起動する
    set -m
    (
        rc_child=0
        # head -c で書き込み時点に上限 +1 バイトで打ち切る（REQ-39）。head も同じグループ
        "$launcher" -p "$PROFILE" "$bin" "$@" </dev/null \
            > >(head -c $((MAX_OUT_BYTES + 1)) >"$so") \
            2> >(head -c $((MAX_ERR_BYTES + 1)) >"$se") || rc_child=$?
        echo "$rc_child" >"$rcf.tmp"
        mv "$rcf.tmp" "$rcf"
    ) </dev/null >/dev/null 2>&1 &
    child=$!
    reaped=0
    # 監視役（独立グループ）: 本スクリプトが突然死しても工程グループを KILL する
    wrapper_pid=$$
    (
        while kill -0 "$wrapper_pid" 2>/dev/null; do sleep 1; done
        kill -s KILL -- "-$child" 2>/dev/null || true
    ) </dev/null >/dev/null 2>&1 &
    wd=$!

    limit_kind=
    while :; do
        sample_pids
        if [ -e "$rcf" ]; then
            alive=0
            group_alive || alive=$?
            if [ "$alive" -eq 1 ]; then
                break
            elif [ "$alive" -eq 2 ]; then
                limit_kind=monitor_error
                break
            fi
        fi
        if [ "$SECONDS" -ge "$deadline" ]; then
            limit_kind=timeout
            break
        fi
        sleep 0.1
        size=$(wc -c <"$so" 2>/dev/null || echo 0)
        if [ "${size:-0}" -gt "$MAX_OUT_BYTES" ]; then
            limit_kind=output_limit
            break
        fi
        esize=$(wc -c <"$se" 2>/dev/null || echo 0)
        if [ "${esize:-0}" -gt "$MAX_ERR_BYTES" ]; then
            limit_kind=output_limit
            break
        fi
    done
    if [ -n "$limit_kind" ]; then
        kill -s TERM -- "-$child" 2>/dev/null || true
        sleep 1
        kill -s KILL -- "-$child" 2>/dev/null || true
    fi
    wait "$child" 2>/dev/null || true
    reaped=1
    kill -s KILL -- "-$wd" 2>/dev/null || true
    wait "$wd" 2>/dev/null || true
    wd=

    step_rc=70
    if [ -z "$limit_kind" ] && [ -r "$rcf" ]; then
        step_rc=$(cat "$rcf")
        case "$step_rc" in '' | *[!0-9]*) step_rc=70 ;; esac
        # 契約外の値（126・127・シグナル終了の 128+N 等）は runtime_error へ写す（REQ-21）
        case "$step_rc" in 0 | 10 | 11 | 12 | 20 | 64 | 70) ;; *) step_rc=70 ;; esac
    fi
    if [ -z "$limit_kind" ]; then
        # head -c の打ち切りで上限を超えていた場合
        if [ "$(wc -c <"$so")" -gt "$MAX_OUT_BYTES" ] || [ "$(wc -c <"$se")" -gt "$MAX_ERR_BYTES" ]; then
            step_rc=70
        fi
    fi
}

# 工程を実行して記録する。失敗したら failed_step・final_rc を設定して 1 を返す。
# 引数: <工程名> <候補番号|-> <CLI の argv...>
do_step() {
    name=$1
    cand=$2
    shift 2
    step_no=$((step_no + 1))
    nn=$(printf '%02d' "$step_no")
    if [ "$cand" = "-" ]; then
        prefix="${nn}_$name"
        cand_json=null
    else
        prefix="${nn}_${name}_c$cand"
        cand_json=$cand
    fi
    t0=$(utc_now)
    run_step "$prefix" "$@"
    t1=$(utc_now)
    status=null
    # infer の判定行は対象外（11）・保留（12）でも工程としては完了（REQ-21・REQ-22・#478・#497）。
    # 判定行の status が終了コードと一致することを下の構造検証で確かめ、記録には元の終了コードを残す。
    infer_rc=0
    infer_status=ok
    if [ "$name" = infer ] && { [ "$step_rc" -eq 11 ] || [ "$step_rc" -eq 12 ]; }; then
        infer_rc=$step_rc
        if [ "$step_rc" -eq 11 ]; then infer_status=out_of_scope; else infer_status=abstain; fi
        step_rc=0
    fi
    if [ "$step_rc" -eq 0 ]; then
        # 終了コード 0 でも出力を信用しない。stdout が単一の JSON オブジェクトで、
        # トップレベルに code があるなら "ok"（終了コード 0 と整合）であることを検証する。
        # 出力は skipped / ok / invalid のいずれかの固定語（evaluate は status も見る）
        verdict=$(python3 -c '
import json, sys
try:
    v = json.loads(sys.stdin.buffer.read().decode("utf-8"))
except Exception:
    print("invalid")
    sys.exit(0)
name = sys.argv[1]
if not isinstance(v, dict) or not v or ("code" in v and v.get("code") != "ok"):
    print("invalid")
elif name == "infer":
    # infer の判定 JSON は step を持たず、終了コードに対応する status と id・predicted_label を持つ
    if v.get("status") == sys.argv[2] and "step" not in v and isinstance(v.get("id"), str) and isinstance(v.get("predicted_label"), str):
        print("ok")
    else:
        print("invalid")
elif v.get("step") != name:
    print("invalid")
elif name == "evaluate" and v.get("status") == "skipped":
    # --extended: 評価の省略（評価データなしを含む）は失敗として止める
    print("invalid" if sys.argv[3] == "1" else "skipped")
elif v.get("status") == "ok":
    if name == "evaluate" and sys.argv[3] == "1" and not (isinstance(v.get("calibration"), dict) and isinstance(v.get("abstention"), dict)):
        # --extended: 校正・保留（REQ-22）が出ていない評価を完了として扱わない
        print("invalid")
    elif name == "select":
        # select の出力の candidate（非負整数）を後段の evaluate の対象にする
        c = v.get("candidate")
        if isinstance(c, int) and not isinstance(c, bool) and c >= 0:
            print("ok " + str(c))
        else:
            print("invalid")
    else:
        print("ok")
else:
    print("invalid")
' "$name" "$infer_status" "$extended" <"$work/$prefix.stdout" 2>/dev/null) || verdict=invalid
        case "$verdict" in
            skipped) status='"skipped"' ;;
            ok) [ "$name" != "evaluate" ] || status='"ok"' ;;
            "ok "*) selected_candidate=${verdict#ok } ;;
            *) step_rc=70 ;;
        esac
    fi
    rec_rc=$step_rc
    if [ "$step_rc" -eq 0 ] && [ "$infer_rc" -ne 0 ]; then rec_rc=$infer_rc; fi
    cn=$(code_name "$rec_rc")
    obytes=$(wc -c <"$work/$prefix.stdout" | tr -d ' ')
    ebytes=$(wc -c <"$work/$prefix.stderr" | tr -d ' ')
    rm -f "$work/$prefix.stdout" "$work/$prefix.stderr"
    entry=$(printf '{"step":"%s","candidate":%s,"exit_code":%s,"code":"%s","status":%s}' \
        "$name" "$cand_json" "$rec_rc" "$cn" "$status")
    steps_json="${steps_json:+$steps_json,}$entry"
    meta_entry=$(printf '{"step":"%s","candidate":%s,"exit_code":%s,"code":"%s","status":%s,"started_utc":"%s","ended_utc":"%s","stdout_bytes":%s,"stderr_bytes":%s}' \
        "$name" "$cand_json" "$rec_rc" "$cn" "$status" "$t0" "$t1" "$obytes" "$ebytes")
    steps_meta="${steps_meta:+$steps_meta,}$meta_entry"
    if [ "$step_rc" -ne 0 ]; then
        failed_step="\"$name\""
        final_rc=$step_rc
        return 1
    fi
    return 0
}

started=$(utc_now)

# smoke 時に実行しない evaluate を、skipped の工程として記録する（工程は起動しない。exit 0）
record_skipped_evaluate() {
    step_no=$((step_no + 1))
    t_skip=$(utc_now)
    entry=$(printf '{"step":"evaluate","candidate":%s,"exit_code":0,"code":"ok","status":"skipped"}' "$1")
    steps_json="${steps_json:+$steps_json,}$entry"
    meta_entry=$(printf '{"step":"evaluate","candidate":%s,"exit_code":0,"code":"ok","status":"skipped","started_utc":"%s","ended_utc":"%s","stdout_bytes":0,"stderr_bytes":0}' "$1" "$t_skip" "$t_skip")
    steps_meta="${steps_meta:+$steps_meta,}$meta_entry"
}

# 7 工程を順に実行する（選定を評価より先に行う。REQ-27）。途中の失敗で停止する（以降の工程は起動しない。fail-closed）
run_all() {
    do_step register - register --definition "$definition" --project-dir "$project_dir" || return 0
    do_step inspect - inspect --project-dir "$project_dir" || return 0
    i=0
    while [ "$i" -lt "$candidates" ]; do
        if [ "$smoke" -eq 1 ]; then
            do_step train "$i" train --project-dir "$project_dir" --candidate "$i" --smoke || return 0
        else
            do_step train "$i" train --project-dir "$project_dir" --candidate "$i" || return 0
        fi
        i=$((i + 1))
    done
    # 最終 test の結果を見て候補を選べないよう、validation による選定（select）を先に確定し、
    # 選定された候補だけを evaluate する（evaluate は選定記録のない候補を拒否する。REQ-27）
    selected_candidate=
    do_step select - select --project-dir "$project_dir" || return 0
    if [ "$smoke" -eq 1 ]; then
        # `--smoke` の短縮学習候補は最終 test を適用できない（evaluate が拒否する。検証専用モデルが
        # 本番候補の構成ロックを使い切らないため）。評価は実行せず、評価未実施を skipped として
        # 記録する（評価済みを装わない。REQ-17・REQ-27）。
        record_skipped_evaluate "$selected_candidate"
    else
        do_step evaluate "$selected_candidate" evaluate --project-dir "$project_dir" --candidate "$selected_candidate" || return 0
    fi
    # `--smoke` で短縮学習した候補は、検証専用の `--allow-smoke` を渡さないと package できない
    # （配布用ではない。REQ-27）。評価データがあるプロジェクトでは、smoke 候補は evaluate できず評価完了
    # 記録が無いため `--allow-smoke` でも package は拒否される（ゲートは緩めない）。smoke ランは評価データの
    # ない fixture（`fixtures/sandbox_run`）で使うこと。評価データありの経路は smoke なしで `fixtures/sandbox_run_eval` を使う。
    if [ "$smoke" -eq 1 ]; then
        do_step package - package --project-dir "$project_dir" --allow-smoke || return 0
    else
        do_step package - package --project-dir "$project_dir" || return 0
    fi
    do_step infer - infer --package "$project_dir/package" --text "$infer_text" || return 0
    [ "$extended" -eq 1 ] || return 0
    run_extended || return 0
}

# --extended の追加工程（REQ-38・#469）。全工程 0 のみ許容し、失敗で停止する
run_extended() {
    do_step register - register --definition "$definition" --project-dir "$ext_project" || return 1
    do_step inspect - inspect --project-dir "$ext_project" || return 1
    do_step train - train --project-dir "$ext_project" --all --smoke --budget-seconds 600 || return 1
    do_step train - train --project-dir "$ext_project" --status || return 1
    do_step train - train --project-dir "$ext_project" --cancel || return 1
    do_step infer - infer --package "$project_dir/package" --text "$infer_text" \
        --version-ledger "$project_dir/version_ledger.json" --version-id v1 || return 1
}
run_all
ended=$(utc_now)

if [ "$final_rc" -eq 0 ]; then
    top_code=ok
    msg="all stages completed under sandbox"
    # 評価が skipped の工程を含むなら、評価未実施を集計の文言にも明示する（REQ-17）
    case "$steps_json" in
        *'"step":"evaluate"'*'"status":"skipped"'*) msg="stages completed under sandbox but evaluation was skipped" ;;
    esac
else
    top_code=$(code_name "$final_rc")
    msg="stopped at a failing stage"
fi
# 実機での判定を Agent が確定させない。上書き（ハーネス）実行だけを test_harness と記す
hint=requires_human_review
launcher_label=$DEFAULT_LAUNCHER
[ "$override" = false ] || launcher_label=override
[ "$override" = false ] || hint=test_harness

pids_json=
for _p in $run_pids; do pids_json="${pids_json:+$pids_json,}$_p"; done
if ! printf '{"started_utc":"%s","ended_utc":"%s","exit_code":%s,"failed_step":%s,"sandbox_exec":"%s","sandbox_profile":"%s","sandbox_exec_override":%s,"evidence_hint":"%s","process_pids":[%s],"steps":[%s]}\n' \
    "$started" "$ended" "$final_rc" "$failed_step" "$launcher_label" "$PROFILE" "$override" "$hint" "$pids_json" "$steps_meta" \
    >"$out_dir/run.meta.json" 2>/dev/null; then
    # 記録の書き込み失敗も契約どおりの JSON（runtime_error・exit 70）で返す
    fail 70 runtime_error "cannot write run record"
fi

printf '{"code":"%s","message":"%s","failed_step":%s,"steps":[%s],"sandbox_profile":"%s","sandbox_exec_override":%s,"run_meta":"run.meta.json"}\n' \
    "$top_code" "$msg" "$failed_step" "$steps_json" "$PROFILE" "$override"
exit "$final_rc"
