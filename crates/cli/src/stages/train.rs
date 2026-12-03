//! `train` 工程: 候補 1 件を学習ワーカー（子プロセス）で学習する（REQ-18・REQ-19・REQ-27・
//! REQ-33・REQ-34・REQ-39・TASK-33.1-2・#136）。
//!
//! # 手順
//!
//! 1. `split.json`（`inspect` の記録）で分割を再現・検証する（不一致は停止。REQ-17）
//! 2. `kind` を省略した既定候補（[`resolve_with_explicit_kinds`]。暫定・オーナー確認前。`--kind` で明示した
//!    追加学習の種類は後ろへ足す。REQ-41・TASK-41.10-1）の
//!    `--candidate` 番目を選ぶ（範囲外は `invalid_input`）
//! 3. `candidates/<N>/` に train 分割の `train_input.jsonl`（trainer 形式）・学習リクエスト
//!    `request.json` を置き、[`run_train`] で子プロセスを起動する（固定 argv・シェル非経由・
//!    許可リストの環境のみ・壁時計タイムアウトつき。REQ-39）
//! 4. 結果を `result.json` へ保存する（`select` が再検証つきで読み戻す）
//!
//! 開始時（副作用の前）に評価データの凍結ハッシュを確認し、不一致・凍結記録の欠落は `invalid_input` で停止する
//! （[`super::inspect::ensure_evaluation_frozen`]。REQ-17）。
//!
//! 学習ワーカーへ渡す validation は `id` と `input` のみ（正解ラベルは渡さない。REQ-27）。
//!
//! # ジョブ記録とやり直し（REQ-34・TASK-34.2・TASK-34.3・#485）
//!
//! 学習ジョブは単発・`--all` とも [`TrainJob::run_recorded_in`] で実行し、`candidates/<N>/job/` に
//! `job.json`（状態）と `job.lock`（生存確認の flock。PID は使わない）を残す。ジョブが失敗で終わった
//! 単発の `train` は `candidates/<N>/` を片付けずに残し（[`status`] が報告できるように）、ジョブの
//! 開始前・成功後の失敗では、その呼び出しで作った `candidates/<N>/` だけを保持 fd 起点で片付ける。
//!
//! 開始時に `candidates/<N>/` が既にあれば [`discard_failed_candidate`] の規則で扱う: `result.json` あり・
//! `succeeded`・記録なしは `candidate directory already exists`、`queued`・`running`・`cancelling` は `job is running`
//! （いずれも 64）、`failed`・`cancelled`（記録が `running` のまま所有者が消えたものは、状態確認が `failed`＋
//! `owner_lost` へ書き戻してから）は丸ごと消して新規に学習する（チェックポイントからの再開は提供しない）。
//! 判定は保持した候補ディレクトリの fd 起点で行い、削除は名前が今も同じ実体を指すことを確かめてから
//! 保持 fd 起点で行う（symlink は辿らない。差し替えられていれば何も消さず 70）。`train --all` の開始時も
//! 同じ規則で既存の候補ディレクトリを扱う（全候補がやり直せる場合だけ消す）。
//!
//! # 中断時の報告（REQ-21・REQ-33・REQ-34・TASK-34.3・#486）
//!
//! ジョブの開始後に終わった失敗（ワーカー失敗・クラッシュ・壁時計超過・キャンセル）は、従来の
//! `{"code","message"}` に `step`・`candidate`・`job`（ジョブ記録の状態）・`restart`（やり直し案内。
//! `resumable` は常に `false`）を足した [`TrainInterruptedReport`] で返す（[`TrainError::Interrupted`]）。
//! 終了コード・`code`・`message` は従来の写像のまま。ジョブの開始前・成功後の失敗は従来の 2 キー。`--all` では探索を
//! 中断した候補の失敗（プロセス失敗・キャンセル）だけがこの形で、探索が続く候補のワーカー失敗は従来どおり。
//! 再開の口（`--resume` 等）は作らない（チェックポイントからの再開は提供しない。REQ-34）。
//!
//! # `--status`（#485）
//!
//! [`status`] は記録のある候補のジョブ状態（[`read_job_status_in`] の結果をそのまま）とやり直し案内を
//! 返す。学習の副作用が無いため凍結の検査はしない。書き込みは `running` の残骸を `failed`＋`owner_lost` へ
//! 書き戻す `job.json` だけ（MCP では参照系だが、この書き戻しを伴う。REQ-36）。
//!
//! # `--cancel` とキャンセル（REQ-34・REQ-39・TASK-34.1・#484）
//!
//! [`cancel`] は実行中（`running`・`cancelling`）のジョブの `job/` に空のキャンセル要求
//! `cancel.request` を保持 fd 起点・`O_EXCL` で作って即座に戻る（非同期。既にあれば `already_cancelling`、
//! 終端なら `already_finished`）。シグナル・PID は使わない。学習の副作用が無いため凍結の検査はしない。
//! MCP（REQ-36）では学習と同じく副作用の大きい群に置く（`--status` は参照系）。
//!
//! 実行中の `train`（単発・`--all` 共通の [`run_recorded_job`]）は監視スレッドで `cancel.request` の出現を
//! [`CANCEL_POLL_INTERVAL`] ごとに確かめ、現れたら [`fandhe_edge_train::job::JobHandle::cancel`] でキャンセルを
//! 立てる。以降は学習ワーカー層の協調キャンセル（stdin の EOF。猶予の後は `SIGKILL`、子孫は supervisor の
//! `killpg` と lifeline。REQ-39）。キャンセルで終わった単発の `train` は `runtime_error`（70）・
//! `message:"training cancelled"` の [`TrainInterruptedReport`]（`job.state:"cancelled"`）で、候補ディレクトリは
//! 残す（次の `train` が「ジョブ記録とやり直し」の規則で消す）。`out_dir` が公開済みの可能性があれば
//! `CancelOutcomeUnconfirmed`（`failed`・70）。`--all` のキャンセルは探索全体の中断で、全候補ディレクトリを
//! 片付け、`search_record.json` は書かずに同じ形の 70 を返す。`--all` では実行中に要求を検出した候補が
//! 壁時計超過・ワーカー失敗・成功のどれで終わっても中断として扱う（壁時計超過で探索が次の候補へ進まない）。
//! 監視スレッドを起動できなければジョブを始めず 70（`cannot start cancel watcher`）。
//!
//! Ctrl-C（`SIGINT`）にはハンドラを置かない（既知の限界）。端末から止めた `train` の記録は `running` のまま
//! 残り、次の `--status` が `failed`＋`owner_lost` として検出する（子孫は lifeline で止まる）。
//!
//! # 記録の読み書きの閉じ込め（REQ-39・#510）
//!
//! `candidates/<N>/` と `job/` は保持 fd 起点（`O_NOFOLLOW`）で開き、`job/` の中の `job.json`・`job.lock`・
//! `job.check.lock`・一時ファイルの読み書きも、その保持 fd を起点にした [`ConfinedJobDir`]（ガード層の
//! `openat` 系。学習ワーカー層の [`JobDirOps`] の実装）で行う。パスを再解決しないため、検証後に `job/` や
//! その親が symlink へ差し替えられても、プロジェクトの外を読み書きしない（差し替え・移動を検出すると拒否）。
//!
//! # `--all`（探索予算内の全候補。REQ-18・TASK-18.1・TASK-18.2・#482・#483）
//!
//! [`run_all`] は既定候補の全件を、学習ワーカー層の [`run_search`]（1 プロセス・1 時計で探索予算全体を
//! 追跡し、持ち時間は均等割り固定）と [`WorkerCandidateRunner`] で宣言順に学習する。探索・選定・予算到達の
//! 判定は学習ワーカー層のものをそのまま使い、本モジュールは再実装しない。候補 N の学習ジョブの直前に
//! `candidates/<N>/` を作って `train_input.jsonl`・`request.json`（配分した持ち時間入り）・`job/` を置き、
//! 探索後に `evaluated` の候補だけ `result.json` を書く。それ以外（予算到達・失敗・未着手）の候補ディレクトリは
//! 片付ける（選定対象にしない）。探索記録はプロジェクト直下の `search_record.json`（#483）。
//!
//! 終了コード: `evaluated` が 1 件以上なら 0。0 件で予算到達があれば `limit_exceeded`（20）、予算到達が
//! 無ければ宣言順で最初の失敗候補のワーカー失敗コードの写像（単発の `train` と同じ。採点の失敗は 70）。探索自体の失敗は
//! `search_error_report` で元のエラーコードへ写す（リクエスト構築の失敗は `TrainRequestError` の写像で、`ConfigTooLarge` は 20。
//! 候補の準備の失敗はそのエラーのまま、学習プロセスの起動・実行の失敗は単発の `train` と同じ写像）。キャンセルとそれ以外の探索の失敗は
//! `runtime_error`（70）。探索が完了していれば
//! 失敗時も `search_record.json` は残す。
//!
//! # ベースモデルの所在（`--base-model-dir`。REQ-41・REQ-39・REQ-40・#628）
//!
//! `--kind qwen2_lora` の候補は、定義ファイルの `base_model`（同一性と来歴）と `--base-model-dir`（場所）を
//! 要する（どちらか欠ければ 64。`--kind qwen2_lora` なしの `--base-model-dir` も 64）。場所は cwd 配下へ
//! 閉じ込め（`../`・cwd 外の絶対パス・symlink は 64）、学習する候補が `qwen2_lora` なら定義の
//! `base_model.sha256` の全ファイルを実ファイルと照合する（不一致・欠落は 64、上限超過は 20。
//! [`verify_base_model_sha256`]）。照合は候補ディレクトリの作成・学習ワーカーの起動より前（`--all` は探索の
//! 開始前に 1 回）。学習リクエストの `config` には、定義から `base_model_sha256`・`base_model_name`・任意の
//! `base_model_license`・`base_model_origin` を、照合済みの場所（正準化した絶対パス）を `base_model_dir` として
//! 入れる。`select`・`evaluate`・`package` は `base_model_dir` だけを保存値から写して照合する
//! （[`request_matches_candidate`]）。stdout の形は変えない。
//!
//! # 学習ワーカーの発見（暫定）
//!
//! 環境変数 [`TRAINER_DIR_ENV`]（絶対パスのみ）。未設定なら開発ツリーの `trainer/`
//! （ビルド時の `CARGO_MANIFEST_DIR` 起点）。配布形態は未確定のため暫定（オーナー確認事項）。

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

use fandhe_edge_core::definition::Definition;
use fandhe_edge_core::exitcode::{ErrorReport, ExitCode};
use fandhe_edge_core::stage_report::{TrainAllCandidate, TrainAllReport, TrainReport};
use fandhe_edge_data::inspect::ValidRecord;
use fandhe_edge_data::preprocess_boundary::{EmptyInputConsistency, compare_empty_input_encodings};
use fandhe_edge_data::split::{Split, SplitResult};
use fandhe_edge_data::split_record::SplitRecord;
use fandhe_edge_train::error::TrainProcessError;
use fandhe_edge_train::job::{CancelOutcome, JobHandle, JobState, RecordedRun, TrainJob};
use fandhe_edge_train::job_record::{
    JobDirOps, JobRecordError, JobStatusReport, read_job_status_in, unix_now,
};
use fandhe_edge_train::kind_resolution::{
    CommonTrainParams, EXPLICIT_ONLY_KINDS, candidate_numbers, resolve_with_explicit_kinds,
};
use fandhe_edge_train::limits::MAX_QWEN2_LORA_BATCH_SIZE;
use fandhe_edge_train::limits::{MAX_REQUEST_BYTES, MAX_RESULT_BYTES_WITH_VALIDATION};
use fandhe_edge_train::process::{RunLimits, TrainRunEnd, WorkerCandidateRunner, WorkerLauncher};
use fandhe_edge_train::request::{
    Device, TrainRequest, TrainRequestParams, ValidationInput, label_order_from_definition,
};
use fandhe_edge_train::restart::{RestartGuidance, guidance_for_run, guidance_for_state};
use fandhe_edge_train::result::TrainOutcome;
use fandhe_edge_train::search::{
    CandidateSearchResult, SearchBudget, SearchCandidate, SearchError, SearchInput, SearchRecord,
    run_search,
};
use fandhe_edge_train::stage_files::{
    MAX_SEARCH_RECORD_BYTES, StageFileError, TrainCancelEntry, TrainInterruptedReport,
    TrainStatusEntry, allotted_time_limit_seconds, outcome_json_vec, search_record_json_vec,
    trainer_jsonl,
};
use fandhe_edge_train::time_allotment::{
    CandidateRunner, CandidateTimeError, Clock, PerCandidatePolicy, SystemClock,
};

use fandhe_edge_guard::base_model::verify_base_model_sha256;
use fandhe_edge_guard::package::{ConfinedPackage, confine_package};
use fandhe_edge_guard::path::PathRejection;

use super::inspect::split_rows;
use crate::args::TrainArgs;
use crate::error_report::{ToErrorReport, train_outcome_error_report};
use crate::project::{
    CANCEL_REQUEST_FILE, CANDIDATES_DIR, CreatedDir, DEFAULT_MAX_BYTES, JOB_DIR, MODEL_DIR,
    Project, REQUEST_FILE, RESULT_FILE, SEARCH_RECORD_FILE, SPLIT_FILE, TRAIN_BATCH_SIZE_FILE,
    TRAIN_DEVICE_FILE, TRAIN_INPUT_FILE, TRAIN_SEED_FILE, fail, invalid, runtime,
};

/// 学習ワーカーのディレクトリ（`launch.py` と `.venv`）を指す環境変数。絶対パスのみ受理する。
pub const TRAINER_DIR_ENV: &str = "FANDHE_EDGE_TRAINER_DIR";

/// 環境変数がなければ使う開発ツリーの `trainer/`（暫定）。
const DEFAULT_TRAINER_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../trainer");

/// 学習ワーカーのランチャーを作る。
///
/// # Errors
/// 環境変数が絶対パスでない場合は `invalid_input`、ランチャーの検証失敗は下位層の写像。
pub fn worker_launcher() -> Result<WorkerLauncher, ErrorReport> {
    let dir: PathBuf = match std::env::var_os(TRAINER_DIR_ENV) {
        Some(v) => {
            let p = PathBuf::from(v);
            if !p.is_absolute() {
                return Err(invalid("trainer directory must be an absolute path"));
            }
            p
        }
        None => std::fs::canonicalize(DEFAULT_TRAINER_DIR)
            .map_err(|_| runtime("trainer directory is not available"))?,
    };
    WorkerLauncher::from_trainer_dir(&dir).map_err(|e| e.to_error_report())
}

/// 分割の `train` に割り当てられた行だけを入力順に返す（`train` 工程の学習データと、`package` の
/// p95 計測入力が共有する。validation・test 分割と凍結した評価データは含めない。REQ-27）。
///
/// 判定は `Split::Train` との一致 1 箇所に限る（否定条件で書くと `Split::Test` が混入するため）。
pub(crate) fn train_rows<'a>(
    records: &'a [ValidRecord],
    split: &'a SplitResult,
) -> impl Iterator<Item = &'a ValidRecord> + 'a {
    records
        .iter()
        .filter(|r| split.by_record.get(&r.id) == Some(&Split::Train))
}

/// 候補ディレクトリのプロジェクト内の相対パス。
#[must_use]
pub fn candidate_rel(index: usize) -> PathBuf {
    Path::new(CANDIDATES_DIR).join(index.to_string())
}

/// 探索の位置ごとの候補番号（番号は種類ごとに固定で欠番がありうる。REQ-19b・#697）。
///
/// # Errors
/// 未知の `--kind` は `invalid_input`。
pub fn numbers_of(explicit_kinds: &[String]) -> Result<Vec<usize>, ErrorReport> {
    candidate_numbers(explicit_kinds).map_err(|e| {
        ErrorReport::new(
            e.exit_code(),
            format!("kind resolution failed: {}", e.reason_code()),
        )
    })
}

/// 探索の位置 `index` の候補番号。位置への黙ったフォールバックはしない（不整合は 70）。
fn number_at(numbers: &[usize], index: usize) -> Result<usize, ErrorReport> {
    numbers
        .get(index)
        .copied()
        .ok_or_else(|| runtime("candidate resolution is inconsistent"))
}

/// 候補番号 `number` の探索の位置。未定義の番号（欠番・範囲外）は `invalid_input`。
///
/// # Errors
/// 番号が候補集合に無い場合。
pub fn position_of(explicit_kinds: &[String], number: usize) -> Result<usize, ErrorReport> {
    numbers_of(explicit_kinds)?
        .iter()
        .position(|n| *n == number)
        .ok_or_else(|| invalid("candidate index is out of range"))
}

/// 候補番号 `number` の候補を 1 件解決する（番号で引く唯一の入口。`root` は `candidates/<number>`）。
///
/// # Errors
/// 未定義の番号は `invalid_input`、ほかは [`resolve_candidates`] に同じ。
pub fn resolve_candidate(
    project: &Project,
    definition: &Definition,
    number: usize,
    seed: u32,
    explicit_kinds: &[String],
    device: Device,
) -> Result<SearchCandidate, ErrorReport> {
    let position = position_of(explicit_kinds, number)?;
    let mut all = resolve_candidates(project, definition, number, seed, explicit_kinds, device)?;
    if position >= all.len() {
        return Err(runtime("candidate resolution is inconsistent"));
    }
    Ok(all.swap_remove(position))
}

/// 既定候補の一覧を解決する（`root` は候補ディレクトリの絶対パス。文字列としてのみ使う）。
///
/// # Errors
/// 定義・パラメータの検査失敗は `invalid_input`。
pub fn resolve_candidates(
    project: &Project,
    definition: &Definition,
    index: usize,
    seed: u32,
    explicit_kinds: &[String],
    device: Device,
) -> Result<Vec<SearchCandidate>, ErrorReport> {
    let label_order = label_order_from_definition(definition)
        .map_err(|e| e.to_error_report())?
        .into_vec();
    let root = project
        .path(candidate_rel(index))
        .to_str()
        .map(str::to_string)
        .ok_or_else(|| invalid("project path is not valid UTF-8"))?;
    let resolution = resolve_with_explicit_kinds(
        explicit_kinds,
        CommonTrainParams {
            label_order,
            max_bytes: DEFAULT_MAX_BYTES,
            seed,
            device,
            root,
            train_path: TRAIN_INPUT_FILE.to_string(),
            out_dir: MODEL_DIR.to_string(),
            time_limit_seconds: None,
            rss_limit_bytes: None,
        },
    )
    .map_err(|e| {
        ErrorReport::new(
            e.exit_code(),
            format!("kind resolution failed: {}", e.reason_code()),
        )
    })?;
    let mut candidates = resolution.into_candidates();
    if let Some(base_model) = definition.base_model() {
        for c in candidates
            .iter_mut()
            .filter(|c| c.params.kind == BASE_MODEL_KIND)
        {
            insert_base_model_identity(&mut c.params, base_model);
        }
    }
    // タスクの説明（#666・REQ-41）: qwen2_lora の system プロンプトの冒頭に使う。c1・c3 などには入れない。
    if let Some(instruction) = definition.instruction() {
        for c in candidates
            .iter_mut()
            .filter(|c| c.params.kind == BASE_MODEL_KIND)
        {
            c.params
                .config
                .insert("system_instruction".to_string(), instruction.into());
        }
    }
    Ok(candidates)
}

/// ベースモデルを使う種類（定義の `base_model` と `--base-model-dir` を要する。REQ-41・#628）。
const BASE_MODEL_KIND: &str = "qwen2_lora";

/// 学習リクエストの `config.base_model_dir`（場所。`train` だけが入れ、後工程は保存値を写して照合する）。
const BASE_MODEL_DIR_KEY: &str = "base_model_dir";

/// 学習リクエストの `config.batch_size`（学習ワーカー契約の既存キー。`kind_defaults` の既定は 4）。
const BATCH_SIZE_KEY: &str = "batch_size";

/// `--batch-size` を qwen2_lora の候補の `config.batch_size` へ入れる（他の種類には入れない。指定と種類の
/// 組み合わせの検査は呼び出し側。REQ-41・#689）。`select`・`evaluate`・`package` は [`recorded_batch_size`] の
/// 値を同じ関数で入れて期待値を組むため、`request_matches_candidate` が厳密に照合する（同一性に関わるので
/// `base_model_dir` のような写しの例外にしない）。
pub fn apply_batch_size(candidate: &mut SearchCandidate, batch_size: Option<u32>) {
    if let Some(n) = batch_size
        && candidate.params.kind == BASE_MODEL_KIND
    {
        candidate
            .params
            .config
            .insert(BATCH_SIZE_KEY.to_string(), n.into());
    }
}

/// 定義の `base_model`（同一性と来歴）を学習リクエストの `config.base_model_*` へ写す（#628）。任意欄は
/// 定義に無ければ入れない（学習ワーカーは来歴を `null` にする）。`select`・`evaluate`・`package` も同じ
/// [`resolve_candidates`] で期待値を組むため、これらは厳密に照合される。
fn insert_base_model_identity(
    params: &mut TrainRequestParams,
    base_model: &fandhe_edge_core::definition::BaseModel,
) {
    let config = &mut params.config;
    config.insert(
        "base_model_sha256".to_string(),
        base_model
            .sha256()
            .iter()
            .map(|(name, digest)| (name.clone(), digest.to_hex()))
            .collect(),
    );
    config.insert("base_model_name".to_string(), base_model.name().into());
    if let Some(license) = base_model.license() {
        config.insert("base_model_license".to_string(), license.into());
    }
    if let Some(origin) = base_model.origin() {
        config.insert("base_model_origin".to_string(), origin.into());
    }
}

/// `train` の `--base-model-dir` を検査し、ベースモデルを使う候補があれば実ファイルを照合して場所を返す
/// （REQ-41・REQ-39・#628）。候補ディレクトリの作成・学習ワーカーの起動より前に呼ぶ。
///
/// - `--kind qwen2_lora` が無いのに `--base-model-dir` がある、`--kind qwen2_lora` があるのに
///   `--base-model-dir` か定義の `base_model` が無いときは 64
/// - 場所は cwd 配下へ閉じ込める（`../`・cwd 外の絶対パス・symlink は 64。`--previous-project-dir` と同じ）
/// - `verify` が真（学習する候補にベースモデルを使う種類がある）なら、定義の `base_model.sha256` の全ファイルを
///   照合する（不一致・欠落は 64、上限超過は 20）。返す値は正準化した絶対パスで、学習ワーカーは
///   `request.root` の外の別 root として開く
///
/// # Errors
/// 上記の拒否。
fn checked_base_model_dir(
    args: &TrainArgs,
    definition: &Definition,
    cwd: &Path,
    verify: bool,
) -> Result<Option<String>, ErrorReport> {
    let wanted = args.kinds.iter().any(|k| k == BASE_MODEL_KIND);
    let Some(dir) = &args.base_model_dir else {
        return if wanted {
            Err(invalid("base model directory is required for qwen2_lora"))
        } else {
            Ok(None)
        };
    };
    if !wanted {
        return Err(invalid(
            "option --base-model-dir requires --kind qwen2_lora",
        ));
    }
    let base_model = definition
        .base_model()
        .ok_or_else(|| invalid("base model is not declared in the definition"))?;
    let confined = confine_package(cwd, dir).map_err(|e| e.to_error_report())?;
    if verify {
        verify_base_model_sha256(&confined, base_model.sha256())
            .map_err(|e| e.to_error_report())?;
    }
    confined
        .dir()
        .to_str()
        .map(|s| Some(s.to_string()))
        .ok_or_else(|| invalid("base model directory is not valid UTF-8"))
}

/// 照合済みの場所をベースモデルを使う候補の `config.base_model_dir` へ入れる（#628）。
fn apply_base_model_dir(candidate: &mut SearchCandidate, dir: Option<&str>) {
    if let Some(dir) = dir
        && candidate.params.kind == BASE_MODEL_KIND
    {
        candidate
            .params
            .config
            .insert(BASE_MODEL_DIR_KEY.to_string(), dir.into());
    }
}

/// `train`（学習。単発・`--all`）の失敗の stdout。
#[derive(Debug)]
pub enum TrainError {
    /// ジョブの開始前の失敗など（従来の `{"code","message"}`）。
    Report(ErrorReport),
    /// ジョブの開始後に終わった失敗（モジュール doc「中断時の報告」。#486）。
    Interrupted(TrainInterruptedReport),
}

impl From<ErrorReport> for TrainError {
    fn from(report: ErrorReport) -> Self {
        Self::Report(report)
    }
}

/// 候補 `index` のジョブ記録の状態を読む（`--all` は片付けの前に呼ぶ）。記録が無い・照会に失敗した場合は
/// `None`（[`interrupted_error`] は従来の 2 キーへ倒す。照会の失敗で元の失敗の終了コードを変えないため）。
fn candidate_job_status(project: &Project, index: usize) -> Option<JobStatusReport> {
    let dir = project
        .open_subdir_optional(candidate_rel(index))
        .ok()
        .flatten()?;
    job_status_in(&dir).ok().flatten()
}

/// ジョブの開始後に終わった候補 `index` の失敗 `report` を [`TrainInterruptedReport`] にする（単発・`--all`
/// 共通。REQ-34・TASK-34.3・#486）。`job` が無ければ（記録を読めない）従来の 2 キーのまま返す。
fn interrupted_error(
    report: ErrorReport,
    index: usize,
    job: Option<JobStatusReport>,
    restart: RestartGuidance,
) -> TrainError {
    let Some(job) = job else {
        return TrainError::Report(report);
    };
    TrainInterruptedReport::new(report, index, job, restart)
        .map_or_else(TrainError::Report, TrainError::Interrupted)
}

/// `train --candidate <index>` を実行する。
///
/// # Errors
/// 前提（`inspect` 済み）の欠落・候補の範囲外・やり直せない既存の候補ディレクトリ（モジュール doc
/// 「ジョブ記録とやり直し」）・既存の `search_record.json`（`train --all` 済み）は `invalid_input`（64）、
/// ワーカーの失敗は結果の失敗コードに応じた終了コード、I/O 失敗は `runtime_error`（70）。ジョブの開始後に
/// 終わった失敗は [`TrainError::Interrupted`]（モジュール doc「中断時の報告」）。
pub fn run(args: &TrainArgs, index: usize, cwd: &Path) -> Result<TrainReport, TrainError> {
    let project = Project::open(cwd, &args.project_dir)?;
    // 副作用（学習・選定・書き出し）の前に、評価データが凍結記録どおりか確認する（REQ-17）。
    super::inspect::ensure_evaluation_frozen(&project)?;
    let definition = project.load_definition()?;
    let records = project.load_records(&definition)?;
    let (split, split_seed) = verified_split(&project, &records)?;
    // `train --all` 済みのプロジェクトへ予算外で候補を足さない（予算内と予算外で学習した候補が混ざって
    // 選定されるのを防ぐ。`--all` が既存の候補ディレクトリを拒否するのと対称。REQ-18・#482）。
    if project.exists(SEARCH_RECORD_FILE)? {
        return Err(invalid("search record already exists").into());
    }
    // 学習 seed は既定で分割の seed。`--train-seed` は学習だけを上書きし、分割・凍結は変えない。
    // 上書き時は実際に使った値を `train_seed.txt` に記録し、下流（evaluate・select・package）は
    // [`effective_train_seed`] でそれを正とする（`request.json` の seed 改ざんは従来どおり照合で弾く）。
    let seed = args.train_seed.unwrap_or(split_seed);

    let mut candidate =
        resolve_candidate(&project, &definition, index, seed, &args.kinds, args.device)?;
    if args.smoke {
        apply_smoke_checked(&mut candidate)?;
    }
    // `--batch-size` は qwen2_lora の候補にだけ意味を持つ。ほかの種類へ黙って捨てない（#689）。
    if args.batch_size.is_some() && candidate.params.kind != BASE_MODEL_KIND {
        return Err(invalid("option --batch-size requires --kind qwen2_lora").into());
    }
    apply_batch_size(&mut candidate, args.batch_size);
    // ベースモデルの場所と実ファイルの照合（#628）。候補ディレクトリの作成・学習ワーカーの起動より前に止める。
    let base_model_dir = checked_base_model_dir(
        args,
        &definition,
        cwd,
        candidate.params.kind == BASE_MODEL_KIND,
    )?;
    apply_base_model_dir(&mut candidate, base_model_dir.as_deref());

    let train_jsonl = trainer_jsonl(
        train_rows(&records, &split).map(|r| (r.input.as_str(), r.label_id.as_str())),
    )
    .map_err(|e| stage_file_error_report(e, "cannot build training data"))?;
    let request = build_train_request(candidate.params, &records, &split)?;
    let launcher = worker_launcher()?;

    let rel = candidate_rel(index);
    if !project.exists(CANDIDATES_DIR)? {
        project.create_dir(CANDIDATES_DIR)?;
    }
    if project.exists(&rel)? {
        discard_failed_candidate(&project, index)?;
    }
    // ジョブの開始前・成功後の失敗では、今回作った候補ディレクトリだけを片付けてから返す（同じ
    // `--candidate` を再試行できるようにする。名前替えの公開方式は使わない: 結果の `artifact_dir` は
    // 絶対パスで記録されるため、移動すると記録と実体がずれる）。ジョブが失敗で終わった場合は
    // `--status` のために残す（次の `train` が [`discard_failed_candidate`] で消す。REQ-34）。
    let created = project.create_dir_tracked(&rel)?;
    let trained = train_in_candidate_dir(
        &project,
        &rel,
        &launcher,
        &request,
        &train_jsonl,
        args.train_seed,
    );
    match trained {
        Ok(()) => Ok(TrainReport::new(index, candidate.candidate_id)),
        Err(TrainFailure {
            report,
            restart: Some(restart),
        }) => Err(interrupted_error(
            report,
            index,
            candidate_job_status(&project, index),
            restart,
        )),
        Err(TrainFailure {
            mut report,
            restart: None,
        }) => {
            if !project.remove_created_dir(&created) {
                // 元のエラーの終了コードは変えず、残骸があることだけ固定文言で付記する。
                report
                    .message
                    .push_str("; candidate directory could not be cleaned up");
            }
            Err(report.into())
        }
    }
}

/// 開始時に既にある `candidates/<index>/` を、モジュール doc「ジョブ記録とやり直し」の規則で扱う
/// （やり直せるときだけ丸ごと消す。REQ-34・#485）。
///
/// 判定より先に候補ディレクトリの fd を保持し、`result.json` の確認と `job/` の状態確認はその fd 起点で
/// 行う。削除は、名前が今も保持した実体を指すことを確かめてから保持 fd 起点で行い、差し替えられていれば
/// 何も消さず `runtime_error`（70。REQ-39）。
fn discard_failed_candidate(project: &Project, index: usize) -> Result<(), ErrorReport> {
    let held = project.track_existing_dir(candidate_rel(index))?;
    ensure_restartable(&held)?;
    project.remove_tracked_dir_if_unchanged(&held)
}

/// 保持済みの候補ディレクトリ `held` がやり直せる（消して新規に学習してよい）かを判定する（消さない）。
/// 単発の `train`（[`discard_failed_candidate`]）と `train --all` の開始時が共有する規則（REQ-34・#485）。
fn ensure_restartable(held: &CreatedDir) -> Result<(), ErrorReport> {
    if member_exists(held.handle(), RESULT_FILE)? {
        return Err(invalid("candidate directory already exists"));
    }
    match job_status_in(held.handle())?.map(|job| job.state) {
        Some(JobState::Failed | JobState::Cancelled) => {}
        Some(JobState::Queued | JobState::Running | JobState::Cancelling) => {
            return Err(invalid("job is running"));
        }
        // `succeeded`（`result.json` の保存前に止まった等）・記録なしは、何が残っているか分からないため
        // 消さない（保守側）。
        Some(JobState::Succeeded) | None => {
            return Err(invalid("candidate directory already exists"));
        }
    }
    Ok(())
}

/// 保持ディレクトリ `dir` 直下に `name` があるか（保持 fd 起点・`O_NOFOLLOW` で開いて確かめる。`NotFound`
/// のみ「無い」。symlink・通常ファイル以外も「ある」とする＝やり直しを拒む側へ倒す）。
fn member_exists(dir: &ConfinedPackage, name: &str) -> Result<bool, ErrorReport> {
    match dir.open_regular_member(Path::new(name)) {
        Ok(_) | Err(PathRejection::NotRegularFile { .. }) => Ok(true),
        Err(PathRejection::Unresolvable { source, .. })
            if source.kind() == std::io::ErrorKind::NotFound =>
        {
            Ok(false)
        }
        Err(e) => Err(e.to_error_report()),
    }
}

/// 単発の `train` の失敗。`restart` はジョブが失敗で終わった（候補ディレクトリを残し、中断として報告する）
/// ときのやり直し案内。
struct TrainFailure {
    report: ErrorReport,
    restart: Option<RestartGuidance>,
}

impl TrainFailure {
    /// ジョブの開始前・成功後の失敗（候補ディレクトリは片付ける）。
    fn cleanup(report: ErrorReport) -> Self {
        Self {
            report,
            restart: None,
        }
    }

    /// ジョブが失敗で終わった（候補ディレクトリは `--status` のために残す）。`restart` は
    /// [`guidance_for_run`] の結果で、中断には必ず `Some`（`None` は内部の不整合で、片付ける側へ倒す）。
    fn job(report: ErrorReport, restart: Option<RestartGuidance>) -> Self {
        Self { report, restart }
    }
}

/// 作成済みの候補ディレクトリへ学習入力を置き、学習ジョブを記録つきで実行して結果を保存する。
/// 失敗時の後始末は呼び出し元（[`run`]）が [`TrainFailure`] に従って行う。
fn train_in_candidate_dir(
    project: &Project,
    rel: &Path,
    launcher: &WorkerLauncher,
    request: &TrainRequest,
    train_jsonl: &[u8],
    train_seed_override: Option<u32>,
) -> Result<(), TrainFailure> {
    let job_dir = prepare_candidate_dir(project, rel, request, train_jsonl, train_seed_override)
        .map_err(TrainFailure::cleanup)?;

    // 単発の `train` は実行結果だけで写す（キャンセル要求と壁時計超過が重なれば壁時計を優先する規則のまま）。
    let (recorded, _) = run_recorded_job(launcher, request, job_dir);
    let (outcome, restart) = recorded.map_err(|e| match e {
        RecordedJobError::Run(e, restart) => TrainFailure::job(e.to_error_report(), restart),
        RecordedJobError::Cancelled(restart) => TrainFailure::job(cancelled_report(), restart),
        RecordedJobError::Begin(e) | RecordedJobError::Record(e) => {
            TrainFailure::cleanup(e.to_error_report())
        }
        RecordedJobError::Watcher => TrainFailure::cleanup(watcher_report()),
    })?;
    if let Some(report) = train_outcome_error_report(&outcome) {
        return Err(TrainFailure::job(report, restart));
    }
    let TrainOutcome::Ok(success) = &outcome else {
        return Err(TrainFailure::cleanup(runtime("unexpected train outcome")));
    };
    check_empty_input_preprocessing(success.empty_input_ids(), request.max_bytes())
        .map_err(TrainFailure::cleanup)?;
    let result_json = outcome_json_vec(&outcome)
        .map_err(|_| TrainFailure::cleanup(runtime("cannot serialize train result")))?;
    project
        .write_new(rel.join(RESULT_FILE), &result_json)
        .map_err(TrainFailure::cleanup)
}

/// [`run_recorded_job`] の失敗。
enum RecordedJobError {
    /// ジョブ記録を開始できなかった（子は起動していない・記録は残らない）。
    Begin(JobRecordError),
    /// ジョブが失敗した（終端記録は `failed`。書けなかった場合も次の状態確認が `owner_lost` を検出する）。
    /// 実行結果から決めたやり直し案内（[`guidance_for_run`]）を添える。
    Run(TrainProcessError, Option<RestartGuidance>),
    /// キャンセル要求（`cancel.request`）で止めた（終端記録は `cancelled`。#484）。
    Cancelled(Option<RestartGuidance>),
    /// 学習は成功したが終端記録を書けなかった（記録と結果が食い違うため成功として扱わない）。
    Record(JobRecordError),
    /// キャンセル要求の監視スレッドを起動できなかった（ジョブは開始していない。#484）。
    Watcher,
}

/// キャンセルで終わった学習ジョブの報告（`runtime_error`・70。#484）。
fn cancelled_report() -> ErrorReport {
    runtime("training cancelled")
}

/// キャンセル要求の監視スレッドを起動できなかったときの報告（`runtime_error`・70。#484）。
fn watcher_report() -> ErrorReport {
    runtime("cannot start cancel watcher")
}

/// 実行中の `train` が `cancel.request` を確かめる間隔（#484）。
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// `job_dir` に `cancel.request` が現れるまで [`CANCEL_POLL_INTERVAL`] ごとに確かめ、現れたら `handle` で
/// キャンセルを立てて `true` を返す。`stop` の送り手が drop されたら（ジョブの終了）すぐ `false` で戻る
/// （REQ-34・#484）。
///
/// 確認は保持 fd 起点・`O_NOFOLLOW`（[`member_exists`]）。「無い」と言えるのは `NotFound` だけで、symlink・
/// 通常ファイル以外・それ以外の失敗（`EACCES`・`job/` の差し替え等）はすべてキャンセルへ倒す（fail-closed）。
fn watch_cancel_request(
    job_dir: &ConfinedPackage,
    handle: &JobHandle,
    stop: &Receiver<()>,
) -> bool {
    // 要求が無いと確認できたとき（`Ok(false)`）以外はキャンセル側へ倒す（fail-closed）。
    let requested = || !matches!(member_exists(job_dir, CANCEL_REQUEST_FILE), Ok(false));
    loop {
        if requested() {
            handle.cancel();
            return true;
        }
        match stop.recv_timeout(CANCEL_POLL_INTERVAL) {
            Err(RecvTimeoutError::Timeout) => {}
            // 停止時にも最後に確認する。待っている間（ジョブの終了直前）に受理された要求を取りこぼさず、
            // `--all` の探索中断の判定へ渡す（ジョブは終わっているので `cancel` は何もしない）。
            Ok(()) | Err(RecvTimeoutError::Disconnected) => {
                let late = requested();
                if late {
                    handle.cancel();
                }
                return late;
            }
        }
    }
}

/// 学習ジョブを保持した `job_dir` に記録しながら実行する（単発の `train` と `train --all` が共有する。
/// REQ-34・TASK-34.2・#485）。記録の読み書きは保持 fd 起点（[`ConfinedJobDir`]。#510）で、パスは学習
/// ワーカーの起動（`request.json`・作業ディレクトリ）にだけ渡す。ワーカーが返した失敗
/// （`TrainOutcome::Error`）は `Ok` で返す（呼び出し元が写す）。`Ok` の 2 要素目は実行結果のやり直し案内
/// （[`guidance_for_run`]。成功なら `None`）。
///
/// 戻り値の 2 要素目は、実行中に監視スレッドがキャンセル要求を検出してキャンセルを立てたか（`--all` は
/// 実行結果が壁時計超過等でも探索全体の中断として扱う。[`all_job_result`]。#484）。
fn run_recorded_job(
    launcher: &WorkerLauncher,
    request: &TrainRequest,
    job_dir: ConfinedPackage,
) -> (
    Result<(TrainOutcome, Option<RestartGuidance>), RecordedJobError>,
    bool,
) {
    let path = job_dir.dir().to_path_buf();
    let job_dir = Arc::new(job_dir);
    let job = TrainJob::new();
    let handle = job.handle();
    // ジョブの実行中だけ `cancel.request` を監視する（#484）。`stop` を drop すると監視は即座に終わる。
    // 監視スレッドを起動できなければジョブを始めない（キャンセルできない学習を走らせない）。
    let (stop, stopped) = std::sync::mpsc::channel::<()>();
    let (recorded, cancel_requested) = std::thread::scope(|scope| {
        let watched = Arc::clone(&job_dir);
        let Ok(watcher) = std::thread::Builder::new()
            .name("cancel-watcher".to_string())
            .spawn_scoped(scope, move || {
                watch_cancel_request(&watched, &handle, &stopped)
            })
        else {
            return (Err(RecordedJobError::Watcher), false);
        };
        let recorded = job
            .run_recorded_in(
                launcher,
                request,
                &path,
                Box::new(ConfinedJobDir(job_dir)),
                &RunLimits::for_request(request),
            )
            .map_err(RecordedJobError::Begin);
        drop(stop);
        // 監視スレッドは panic しない（`Err` はキャンセルを立てる前の異常で、立てていない側に数える）。
        (recorded, watcher.join().unwrap_or(false))
    });
    let recorded = match recorded {
        Ok(recorded) => recorded,
        Err(e) => return (Err(e), cancel_requested),
    };
    (recorded_outcome(recorded), cancel_requested)
}

/// [`run_recorded_job`] の実行結果を、成果と案内・失敗の種類へ写す。
fn recorded_outcome(
    recorded: RecordedRun,
) -> Result<(TrainOutcome, Option<RestartGuidance>), RecordedJobError> {
    // 案内は写像の前の実行結果から決める（キャンセルは残置の観測を使う。#486）。
    let restart = guidance_for_run(&recorded.run);
    let outcome = match recorded.run {
        Ok(TrainRunEnd::Completed(run)) => run.outcome().clone(),
        Ok(TrainRunEnd::Cancelled(_)) => return Err(RecordedJobError::Cancelled(restart)),
        Err(e) => return Err(RecordedJobError::Run(e, restart)),
    };
    match (recorded.record, &outcome) {
        (Err(e), TrainOutcome::Ok(_)) => Err(RecordedJobError::Record(e)),
        _ => Ok((outcome, restart)),
    }
}

/// 保持した候補ディレクトリ `candidate_dir` のジョブ記録を確認する（記録が無ければ `None`）。
///
/// `job/` は保持 fd 起点の `open_subdir`（`O_NOFOLLOW`）で開き、記録の読み書きもその fd 起点
/// （[`ConfinedJobDir`]）で行う（REQ-34・REQ-39・#510）。
fn job_status_in(candidate_dir: &ConfinedPackage) -> Result<Option<JobStatusReport>, ErrorReport> {
    let job_dir = match candidate_dir.open_subdir(Path::new(JOB_DIR)) {
        Ok(dir) => dir,
        Err(PathRejection::Unresolvable { source, .. })
            if source.kind() == std::io::ErrorKind::NotFound =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e.to_error_report()),
    };
    match read_job_status_in(&ConfinedJobDir(Arc::new(job_dir)), unix_now()) {
        Ok(report) => Ok(Some(report)),
        // `job.json`・`job.lock` のどちらも無い（ジョブを開始する前に止まった）。
        Err(JobRecordError::Io {
            kind: std::io::ErrorKind::NotFound,
        }) => Ok(None),
        Err(e) => Err(e.to_error_report()),
    }
}

/// 保持した `job/` の fd を起点にした [`JobDirOps`] の実装（ガード層の `openat` 系。パスを再解決しない。
/// REQ-34・REQ-39・#510）。
///
/// 名前は `job/` 直下の 1 成分だけ。各操作は保持 fd の実パスが開いた時点の場所の配下にあることも
/// 確かめ、`job/` が移動・差し替えられていれば拒否する（[`JobRecordError::InvalidJobDir`]）。
///
/// 実行中の `train` は同じ fd を `cancel.request` の監視とも共有するため `Arc` で持つ（#484）。
#[derive(Debug)]
pub(crate) struct ConfinedJobDir(pub(crate) Arc<ConfinedPackage>);

/// ガード層の拒否をジョブ記録のエラーへ写す（パス・内容は含めない）。
fn job_dir_error(e: PathRejection) -> JobRecordError {
    match e {
        PathRejection::NotRegularFile { .. } => JobRecordError::NotRegularFile,
        PathRejection::Unresolvable { source, .. } => JobRecordError::Io {
            kind: source.kind(),
        },
        // 移動・差し替え（実パスがルート外）・未対応 OS など。
        _ => JobRecordError::InvalidJobDir,
    }
}

impl JobDirOps for ConfinedJobDir {
    fn open_regular(&self, name: &str) -> Result<Option<std::fs::File>, JobRecordError> {
        match self.0.open_regular_member(Path::new(name)) {
            Ok(file) => Ok(Some(file)),
            Err(PathRejection::Unresolvable { source, .. })
                if source.kind() == std::io::ErrorKind::NotFound =>
            {
                Ok(None)
            }
            Err(e) => Err(job_dir_error(e)),
        }
    }

    fn open_or_create(&self, name: &str) -> Result<std::fs::File, JobRecordError> {
        self.0
            .open_or_create_private_member(Path::new(name))
            .map_err(job_dir_error)
    }

    fn create_new(&self, name: &str) -> Result<std::fs::File, JobRecordError> {
        self.0
            .create_new_private_member(Path::new(name))
            .map_err(job_dir_error)
    }

    fn link(&self, from: &str, to: &str) -> Result<(), JobRecordError> {
        self.0
            .link_member(Path::new(from), Path::new(to))
            .map_err(job_dir_error)
    }

    fn replace(&self, from: &str, to: &str) -> Result<(), JobRecordError> {
        self.0
            .replace_member(Path::new(from), Path::new(to))
            .map_err(job_dir_error)
    }

    fn remove(&self, name: &str) -> Result<(), JobRecordError> {
        match self.0.remove_file_member(Path::new(name)) {
            Ok(()) => Ok(()),
            Err(PathRejection::Unresolvable { source, .. })
                if source.kind() == std::io::ErrorKind::NotFound =>
            {
                Ok(())
            }
            Err(e) => Err(job_dir_error(e)),
        }
    }

    fn sync_dir(&self) -> Result<(), JobRecordError> {
        self.0
            .sync_all()
            .map_err(|e| JobRecordError::Io { kind: e.kind() })
    }
}

/// `--status` で列挙する候補ディレクトリ数の上限（REQ-39）。
const MAX_STATUS_CANDIDATES: usize = 1024;

/// `train --status [--candidate N]`（REQ-34・TASK-34.2・TASK-34.3・#485）。
///
/// `candidate` 省略時は記録のある候補だけを添字順に返す（無ければ空）。各 `candidates/<N>` は先に
/// `O_NOFOLLOW` で開き、symlink・非ディレクトリは一覧から除外する（リンク先を見ない。REQ-39）。
/// 記録のある候補で 1 件でも照会が失敗すれば（`LockMissing` 等）、一覧全体をその失敗で返す
/// （一部だけを成功として返さない。保守側）。凍結の検査はしない。
///
/// # Errors
/// `--candidate N` に記録が無い・`candidates/<N>` が symlink や非ディレクトリ・記録の形式の不正は
/// `invalid_input`（64）、記録のサイズ超過・候補が多すぎる場合は `limit_exceeded`（20）、lock・I/O の
/// 失敗は `runtime_error`（70）。
pub fn status(
    args: &TrainArgs,
    candidate: Option<usize>,
    cwd: &Path,
) -> Result<Vec<TrainStatusEntry>, ErrorReport> {
    visit_jobs(args, candidate, cwd, |index, _, job| {
        Ok(Some(TrainStatusEntry::new(index, job)))
    })
}

/// `train --cancel [--candidate N]`（REQ-34・REQ-39・TASK-34.1・#484。モジュール doc「`--cancel` とキャンセル」）。
///
/// 非終端のジョブには `job/cancel.request` を保持 fd 起点・`O_EXCL` で作って `requested`（既にあれば
/// `already_cancelling`）、終端のジョブは `already_finished`（何も作らない）。`candidate` 省略時は非終端
/// （`running`・`cancelling`）の候補だけを添字順に返す（無ければ空）。要求を置くだけで、止まるのは待たない。
/// 状態の読み取りは [`status`] と同じ（`running` の残骸は `failed`＋`owner_lost` へ書き戻した上で
/// `already_finished`）。凍結の検査はしない。
///
/// 2 段で行う: 先に全候補の状態を読んで対象を決め、対象の `job/` を保持 fd で開く。ここまでに 1 件でも失敗
/// すれば、何も置かずにエラーを返す（一部だけ置いて報告から落とさない。fail-closed）。その後で対象へ要求を
/// 置く。保持する fd は非終端のジョブの分だけ（`job.lock` を保持する生きたプロセスの数が上限）。
///
/// # Errors
/// [`status`] と同じ。`cancel.request` を作れない（I/O 失敗・`job/` の差し替え）場合は経路の拒否の写像。
/// 作成自体が途中の候補で失敗した場合（`EACCES`・容量不足等。状態の読み取りと `job/` を開く検査は済んで
/// いる）は、それより前に置いた要求を報告できずにエラーを返す（置いた要求は残り、再度の `--cancel` が
/// `already_cancelling` と報告する）。
pub fn cancel(
    args: &TrainArgs,
    candidate: Option<usize>,
    cwd: &Path,
) -> Result<Vec<TrainCancelEntry>, ErrorReport> {
    let targets = visit_jobs(args, candidate, cwd, |index, dir, job| {
        if job.state.is_terminal() {
            // 終端は `--candidate N` の指定時だけ `already_finished` で返す（何も置かない）。
            return Ok(candidate.is_some().then_some((index, None)));
        }
        let job_dir = dir
            .open_subdir(Path::new(JOB_DIR))
            .map_err(|e| e.to_error_report())?;
        Ok(Some((index, Some(job_dir))))
    })?;
    targets
        .into_iter()
        .map(|(index, job_dir)| {
            let outcome = match job_dir {
                Some(dir) => request_cancel(&dir)?,
                None => CancelOutcome::AlreadyFinished,
            };
            Ok(TrainCancelEntry::new(index, outcome))
        })
        .collect()
}

/// 保持した `job/` にキャンセル要求を `O_EXCL` で作る（既存なら symlink でも `already_cancelling`。#484）。
fn request_cancel(job_dir: &ConfinedPackage) -> Result<CancelOutcome, ErrorReport> {
    match job_dir.create_new_private_member(Path::new(CANCEL_REQUEST_FILE)) {
        Ok(_) => Ok(CancelOutcome::Requested),
        Err(PathRejection::Unresolvable { source, .. })
            if source.kind() == std::io::ErrorKind::AlreadyExists =>
        {
            Ok(CancelOutcome::AlreadyCancelling)
        }
        Err(e) => Err(e.to_error_report()),
    }
}

/// 記録のある候補のジョブ状態を添字順に `visit` へ渡し、`Some` を集める（[`status`]・[`cancel`] の共通部。
/// 候補ディレクトリの fd は 1 件ずつ開いて閉じる）。`candidate` 指定時はその候補だけで、記録が無ければ
/// `invalid_input`（64）`job record not found`。
fn visit_jobs<T>(
    args: &TrainArgs,
    candidate: Option<usize>,
    cwd: &Path,
    mut visit: impl FnMut(usize, &ConfinedPackage, JobStatusReport) -> Result<Option<T>, ErrorReport>,
) -> Result<Vec<T>, ErrorReport> {
    let project = Project::open(cwd, &args.project_dir)?;
    if let Some(index) = candidate {
        let not_found = || invalid("job record not found");
        let dir = project
            .open_subdir_optional(candidate_rel(index))?
            .ok_or_else(not_found)?;
        let job = job_status_in(&dir)?.ok_or_else(not_found)?;
        return Ok(visit(index, &dir, job)?.into_iter().collect());
    }
    let Some(candidates_dir) = project.open_subdir_optional(CANDIDATES_DIR)? else {
        return Ok(Vec::new());
    };
    let names = candidates_dir
        .list_entry_names(MAX_STATUS_CANDIDATES)
        .map_err(|_| runtime("cannot list project directory"))?;
    if names.len() > MAX_STATUS_CANDIDATES {
        return Err(fail(
            ExitCode::LimitExceeded,
            "too many candidate directories",
        ));
    }
    // 添字の正準形（`candidate_rel` が作る名前）だけを候補とする。
    let mut indices: Vec<usize> = names
        .iter()
        .filter_map(|n| n.to_str())
        .filter_map(|s| s.parse::<usize>().ok().filter(|i| i.to_string() == s))
        .collect();
    indices.sort_unstable();
    let mut jobs = Vec::new();
    for index in indices {
        let dir = match candidates_dir.open_subdir(Path::new(&index.to_string())) {
            Ok(dir) => dir,
            // symlink・非ディレクトリ（`O_NOFOLLOW`・`O_DIRECTORY` の拒否）と、列挙後に消えたもの。
            Err(PathRejection::Escapes { .. }) => continue,
            Err(PathRejection::Unresolvable { source, .. })
                if source.kind() == std::io::ErrorKind::NotFound =>
            {
                continue;
            }
            Err(e) => return Err(e.to_error_report()),
        };
        if let Some(job) = job_status_in(&dir)?
            && let Some(entry) = visit(index, &dir, job)?
        {
            jobs.push(entry);
        }
    }
    Ok(jobs)
}

/// 作成済みの候補ディレクトリ `rel` へ `job/`・`train_input.jsonl`・`request.json`（・`--train-seed` の
/// 記録）を置き、作った直後に保持 fd で開いた `job/` を返す（単発の `train` と `train --all` が共有する）。
fn prepare_candidate_dir(
    project: &Project,
    rel: &Path,
    request: &TrainRequest,
    train_jsonl: &[u8],
    train_seed_override: Option<u32>,
) -> Result<ConfinedPackage, ErrorReport> {
    let request_json = request.to_json_vec().map_err(|e| e.to_error_report())?;
    project.create_dir(rel.join(JOB_DIR))?;
    let job_dir = project.open_subdir(rel.join(JOB_DIR))?;
    project.write_new(rel.join(TRAIN_INPUT_FILE), train_jsonl)?;
    project.write_new(rel.join(REQUEST_FILE), &request_json)?;
    if let Some(seed) = train_seed_override {
        project.write_new(rel.join(TRAIN_SEED_FILE), seed.to_string().as_bytes())?;
    }
    // 実行デバイスは request.json とは別に記録し、下流が両者の一致を要求する（#665）。cpu は作らない。
    if request.device() == Device::Gpu {
        project.write_new(rel.join(TRAIN_DEVICE_FILE), b"gpu")?;
    }
    // batch 件数も同様に request.json とは別に記録する（qwen2_lora で `--batch-size` を指定した候補だけ。#689）。
    if request.kind() == BASE_MODEL_KIND
        && let Some(n) = request
            .config()
            .get(BATCH_SIZE_KEY)
            .and_then(|v| v.as_u64())
    {
        project.write_new(rel.join(TRAIN_BATCH_SIZE_FILE), n.to_string().as_bytes())?;
    }
    Ok(job_dir)
}

///
/// 明示指定専用の種類（`qwen2_lora` 等）は設定キーが `epochs` でなく、`request_is_smoke_trained` も
/// `epochs` しか見ないため、smoke では扱えない（拒否する。REQ-41・TASK-41.10-1）。
fn apply_smoke_checked(candidate: &mut SearchCandidate) -> Result<(), ErrorReport> {
    if EXPLICIT_ONLY_KINDS
        .iter()
        .any(|(k, _, _)| *k == candidate.params.kind)
    {
        return Err(invalid(
            "smoke training is not supported for explicit-only kinds",
        ));
    }
    apply_smoke(candidate);
    Ok(())
}

/// `train --smoke`: 動作確認用の軽量実行（エポック数のみ 1 へ）。既定候補の設定は `epochs` を持つ。
fn apply_smoke(candidate: &mut SearchCandidate) {
    candidate
        .params
        .config
        .insert("epochs".to_string(), 1.into());
}

/// 候補 1 件の学習ジョブを、用意済みの `job/` で実行する関数の型（本番は [`run_recorded_job`] で
/// `job/` に記録しながら実行する。テストは偽の実行で差し替える）。
type JobFn<'a> =
    dyn FnMut(&TrainRequest, ConfinedPackage) -> Result<TrainOutcome, AllRunError> + 'a;

/// `train --all` を実行する（REQ-18・REQ-27・REQ-34・REQ-39・TASK-18.1・TASK-18.2・#482・#483）。
///
/// # Errors
/// 前提の欠落・既存の候補ディレクトリ・既存の `search_record.json` は `invalid_input`（64）。
/// 評価済みの候補が無いときの終了コードはモジュール doc「`--all`」のとおり。探索を中断した候補の
/// プロセス失敗・キャンセルは [`TrainError::Interrupted`]（モジュール doc「中断時の報告」）。
pub fn run_all(
    args: &TrainArgs,
    budget: SearchBudget,
    cwd: &Path,
) -> Result<TrainAllReport, TrainError> {
    let launcher_job = || -> Result<Box<JobFn<'static>>, ErrorReport> {
        let launcher = worker_launcher()?;
        Ok(Box::new(
            move |request: &TrainRequest, job_dir: ConfinedPackage| {
                let (recorded, cancel_requested) = run_recorded_job(&launcher, request, job_dir);
                all_job_result(recorded, cancel_requested)
            },
        ))
    };
    run_all_with(args, budget, cwd, launcher_job, &SystemClock::new())
}

/// `train --all` の候補 1 件の学習ジョブの結果を [`CandidateDirRunner`] の結果へ写す（REQ-34・#484）。
///
/// 実行中にキャンセル要求を検出していれば（`cancel_requested`）、実行結果が壁時計超過・ワーカー失敗・成功の
/// いずれでも探索全体の中断（[`AllRunError::Cancelled`]）にする（壁時計超過がキャンセルに勝って探索が次の
/// 候補へ進むのを防ぐ）。案内は実行結果のもの、無ければ（成功・記録の失敗）`out_dir` 未確認の案内。
/// 候補の間（実行中のジョブが無い時間）に置かれた要求は対象外（契約どおり）。
fn all_job_result(
    recorded: Result<(TrainOutcome, Option<RestartGuidance>), RecordedJobError>,
    cancel_requested: bool,
) -> Result<TrainOutcome, AllRunError> {
    if cancel_requested {
        let restart = match &recorded {
            Ok((_, restart))
            | Err(RecordedJobError::Run(_, restart) | RecordedJobError::Cancelled(restart)) => {
                *restart
            }
            Err(_) => None,
        };
        return Err(AllRunError::Cancelled(
            restart.or_else(|| guidance_for_state(JobState::Failed)),
        ));
    }
    recorded
        .map_err(|e| match e {
            RecordedJobError::Run(e, restart) => AllRunError::Process(e, restart),
            RecordedJobError::Cancelled(restart) => AllRunError::Cancelled(restart),
            RecordedJobError::Begin(e) | RecordedJobError::Record(e) => {
                AllRunError::Report(e.to_error_report())
            }
            RecordedJobError::Watcher => AllRunError::Report(watcher_report()),
        })
        // 探索が続く候補のワーカー失敗は従来どおり（案内は探索を中断する失敗にだけ添える）。
        .map(|(outcome, _)| outcome)
}

/// [`run_all`] の本体。学習ジョブの実行（`make_job`。前提の確認後に 1 回だけ呼ぶ）と時計を差し替えられる。
fn run_all_with<'a, M, C>(
    args: &TrainArgs,
    budget: SearchBudget,
    cwd: &Path,
    make_job: M,
    clock: &C,
) -> Result<TrainAllReport, TrainError>
where
    M: FnOnce() -> Result<Box<JobFn<'a>>, ErrorReport>,
    C: Clock,
{
    let project = Project::open(cwd, &args.project_dir)?;
    // 副作用の前に、評価データが凍結記録どおりか確認する（REQ-17）。
    super::inspect::ensure_evaluation_frozen(&project)?;
    let definition = project.load_definition()?;
    let records = project.load_records(&definition)?;
    let (split, split_seed) = verified_split(&project, &records)?;
    let split_record = read_split_record(&project)?;
    let seed = args.train_seed.unwrap_or(split_seed);

    // 候補 N の `root` は `candidates/<N>`。単発の `train --candidate N` と同じ解決を候補ごとに行う。
    let numbers = numbers_of(&args.kinds)?;
    // ベースモデルの照合は探索の開始前に 1 回（#628）。`--kind qwen2_lora` があれば候補に含まれる。
    let base_model_dir = checked_base_model_dir(args, &definition, cwd, true)?;
    // `--all` では qwen2_lora の候補（`--kind qwen2_lora` で足した 1 件）にだけ適用する。c1・c3 には入れない。
    // `--kind qwen2_lora` が無ければ適用先が無いため拒否する（#689）。
    if args.batch_size.is_some() && !args.kinds.iter().any(|k| k == BASE_MODEL_KIND) {
        return Err(invalid("option --batch-size requires --kind qwen2_lora").into());
    }
    let mut candidates = Vec::with_capacity(numbers.len());
    for &number in &numbers {
        let mut candidate = resolve_candidate(
            &project,
            &definition,
            number,
            seed,
            &args.kinds,
            args.device,
        )?;
        if args.smoke {
            apply_smoke_checked(&mut candidate)?;
        }
        apply_base_model_dir(&mut candidate, base_model_dir.as_deref());
        apply_batch_size(&mut candidate, args.batch_size);
        candidates.push(candidate);
    }
    // やり直しは新規（REQ-34）。既存の探索記録があれば何も作らずに止める。既存の候補ディレクトリは単発の
    // `train` と同じ規則（[`ensure_restartable`]）で、全候補がやり直せる場合だけ、学習ジョブの開始直前に
    // まとめて消す（1 件でもやり直せなければ何も消さずに止める）。
    if project.exists(SEARCH_RECORD_FILE)? {
        return Err(invalid("search record already exists").into());
    }
    let mut stale = Vec::new();
    for &number in &numbers {
        let rel = candidate_rel(number);
        if project.exists(&rel)? {
            let held = project.track_existing_dir(&rel)?;
            ensure_restartable(&held)?;
            stale.push(held);
        }
    }

    let train_jsonl = trainer_jsonl(
        train_rows(&records, &split).map(|r| (r.input.as_str(), r.label_id.as_str())),
    )
    .map_err(|e| stage_file_error_report(e, "cannot build training data"))?;
    let label_order = label_order_from_definition(&definition)
        .map_err(|e| e.to_error_report())?
        .into_vec();
    let label_refs: Vec<&str> = label_order.iter().map(String::as_str).collect();
    // validation は分割記録の validation のみ（凍結した最終 test・評価データは使わない。REQ-27）。
    // 並びは `build_train_request` と同じ（`select`・`package` の照合が通るように）。
    let validation: Vec<&ValidRecord> = records
        .iter()
        .filter(|r| split.by_record.get(&r.id) == Some(&Split::Validation))
        .collect();
    let gold: Vec<&str> = validation.iter().map(|r| r.label_id.as_str()).collect();
    let ids: Vec<&str> = validation.iter().map(|r| r.id.as_str()).collect();
    let inputs: Vec<&[u8]> = validation.iter().map(|r| r.input.as_bytes()).collect();
    let roots: Vec<String> = candidates.iter().map(|c| c.params.root.clone()).collect();
    let job = make_job()?;
    for held in &stale {
        project.remove_tracked_dir_if_unchanged(held)?;
    }

    let mut runner = CandidateDirRunner {
        project: &project,
        parent: None,
        train_jsonl: &train_jsonl,
        train_seed_override: args.train_seed,
        created: std::iter::repeat_with(|| None).take(roots.len()).collect(),
        outcomes: vec![None; roots.len()],
        roots,
        numbers: numbers.clone(),
        job,
    };
    let searched = run_search(
        &mut runner,
        clock,
        SearchInput {
            label_order: &label_refs,
            validation_gold: &gold,
            validation_record_ids: &ids,
            validation_inputs: &inputs,
            validation_split_record: &split_record,
            candidates,
            budget,
            policy: PerCandidatePolicy::EvenSplit,
        },
    );
    let record = match searched {
        Ok(record) => record,
        Err(error) => {
            // 探索を中断した候補のプロセス失敗・キャンセルは、片付けの前にジョブ記録を読み、中断として
            // 報告する（片付けの規則は不変。#486）。
            let interrupted = match &error {
                SearchError::Candidate {
                    index,
                    source:
                        CandidateTimeError::Runner(
                            AllRunError::Process(_, Some(restart))
                            | AllRunError::Cancelled(Some(restart)),
                        ),
                } => {
                    let number = number_at(&numbers, *index)?;
                    Some((number, *restart, candidate_job_status(&project, number)))
                }
                _ => None,
            };
            let report = runner.clean_up(search_error_report(error));
            return Err(match interrupted {
                Some((index, restart, job)) => interrupted_error(report, index, job, restart),
                None => report.into(),
            });
        }
    };
    if let Err(report) = runner.publish(&record) {
        return Err(runner.clean_up(report).into());
    }
    all_outcome(&record, &runner.outcomes, &numbers).map_err(Into::into)
}

/// 探索結果から `train --all` の終了コードと stdout を決める（モジュール doc「`--all`」）。
fn all_outcome(
    record: &SearchRecord,
    outcomes: &[Option<TrainOutcome>],
    numbers: &[usize],
) -> Result<TrainAllReport, ErrorReport> {
    let is_evaluated =
        |r: &CandidateSearchResult| matches!(r, CandidateSearchResult::Evaluated { .. });
    if !record.candidates.iter().any(|e| is_evaluated(&e.result)) {
        if record.budget_reached {
            return Err(fail(
                ExitCode::LimitExceeded,
                "search budget reached before any candidate was evaluated",
            ));
        }
        // 宣言順で最初の失敗候補。ワーカーの失敗は単発の `train` と同じ写像、採点の失敗は 70。
        let first_failure = record.candidates.iter().enumerate().find(|(_, e)| {
            matches!(
                e.result,
                CandidateSearchResult::TrainingNotCompleted | CandidateSearchResult::ScoringFailed
            )
        });
        return Err(first_failure
            .and_then(|(index, _)| outcomes.get(index).and_then(Option::as_ref))
            .and_then(train_outcome_error_report)
            .unwrap_or_else(|| runtime("no candidate was evaluated")));
    }
    let candidates = record
        .candidates
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            Ok(TrainAllCandidate {
                candidate: number_at(numbers, index)?,
                kind: entry.candidate_id.clone(),
                result: (&entry.result).into(),
                budget_reached: entry.budget_reached().map(Into::into),
            })
        })
        .collect::<Result<Vec<_>, ErrorReport>>()?;
    Ok(TrainAllReport::new(
        record.budget_seconds,
        record.budget_reached,
        record.total_elapsed_ms,
        candidates,
    ))
}

/// 探索自体の失敗の写像。学習リクエストの組み立て（上限超過は 20 等）・候補の準備・学習ジョブの起動の
/// 失敗は単発の `train` と同じ写像、それ以外は `runtime_error`（70。分割は探索の前に検証済みのため、
/// 探索の入力検証で止まるのは内部の不整合）。
fn search_error_report(error: SearchError<AllRunError>) -> ErrorReport {
    match error {
        SearchError::InvalidRequest { source, .. }
        | SearchError::Candidate {
            source: CandidateTimeError::Request(source),
            ..
        } => source.to_error_report(),
        SearchError::Candidate {
            source: CandidateTimeError::Runner(AllRunError::Report(report)),
            ..
        } => report,
        SearchError::Candidate {
            source: CandidateTimeError::Runner(AllRunError::Process(process, _)),
            ..
        } => process.to_error_report(),
        // キャンセルは探索全体の中断（#484）。
        SearchError::Candidate {
            source: CandidateTimeError::Runner(AllRunError::Cancelled(_)),
            ..
        } => cancelled_report(),
        _ => runtime("candidate search failed"),
    }
}

/// [`CandidateDirRunner`] の失敗（学習ジョブの子プロセスの失敗と、候補の準備・検査の失敗）。
enum AllRunError {
    /// 子プロセスの失敗と、実行結果のやり直し案内（[`guidance_for_run`]。ジョブを記録しない偽の実行は
    /// `None` で、探索を中断しても従来の 2 キーで報告する）。
    Process(TrainProcessError, Option<RestartGuidance>),
    /// `cancel.request` で学習ジョブを止めた（探索全体を中断する。#484）と、そのやり直し案内。
    Cancelled(Option<RestartGuidance>),
    Report(ErrorReport),
}

impl From<TrainProcessError> for AllRunError {
    fn from(e: TrainProcessError) -> Self {
        Self::Process(e, None)
    }
}

/// `train --all` の実行器: 候補の学習ジョブの直前に `candidates/<N>/` を作って入力を置き、学習ジョブを
/// 実行して結果を控える（[`run_search`] の [`CandidateRunner`]）。候補は `request.root()` で特定する。
struct CandidateDirRunner<'p, 'j> {
    project: &'p Project,
    /// この呼び出しで作った `candidates/`（最初の候補の学習ジョブの直前に作る。失敗時の後始末用）。
    parent: Option<CreatedDir>,
    roots: Vec<String>,
    /// 位置ごとの候補番号（`candidates/<番号>` に書く。欠番がありうる。#697）。
    numbers: Vec<usize>,
    train_jsonl: &'p [u8],
    train_seed_override: Option<u32>,
    /// 候補ごとに作ったディレクトリ（後始末用）。
    created: Vec<Option<CreatedDir>>,
    /// 候補ごとの学習結果（`result.json` と失敗コードの写像に使う）。
    outcomes: Vec<Option<TrainOutcome>>,
    job: Box<JobFn<'j>>,
}

impl CandidateRunner for CandidateDirRunner<'_, '_> {
    type Error = AllRunError;

    fn run(&mut self, request: &TrainRequest) -> Result<TrainOutcome, AllRunError> {
        let index = self
            .roots
            .iter()
            .position(|root| root == request.root())
            .ok_or_else(|| AllRunError::Report(runtime("unexpected candidate request")))?;
        let rel = candidate_rel(number_at(&self.numbers, index).map_err(AllRunError::Report)?);
        if self.parent.is_none()
            && !self
                .project
                .exists(CANDIDATES_DIR)
                .map_err(AllRunError::Report)?
        {
            let parent = self
                .project
                .create_dir_tracked(CANDIDATES_DIR)
                .map_err(AllRunError::Report)?;
            self.parent = Some(parent);
        }
        let created = self
            .project
            .create_dir_tracked(&rel)
            .map_err(AllRunError::Report)?;
        if let Some(slot) = self.created.get_mut(index) {
            *slot = Some(created);
        }
        let job_dir = prepare_candidate_dir(
            self.project,
            &rel,
            request,
            self.train_jsonl,
            self.train_seed_override,
        )
        .map_err(AllRunError::Report)?;
        let outcome = (self.job)(request, job_dir)?;
        if let TrainOutcome::Ok(success) = &outcome {
            check_empty_input_preprocessing(success.empty_input_ids(), request.max_bytes())
                .map_err(AllRunError::Report)?;
        }
        if let Some(slot) = self.outcomes.get_mut(index) {
            *slot = Some(outcome.clone());
        }
        Ok(outcome)
    }

    fn is_wall_timeout(error: &AllRunError) -> bool {
        matches!(error, AllRunError::Process(e, _) if <WorkerCandidateRunner<'_> as CandidateRunner>::is_wall_timeout(e))
    }
}

impl CandidateDirRunner<'_, '_> {
    /// `evaluated` の候補だけ `result.json` を書き、それ以外の候補ディレクトリを片付けてから、最後に探索記録を
    /// 書く（途中で失敗しても「`evaluated` と記録したのに `result.json` が無い」状態を残さない。失敗時は
    /// 呼び出し元が [`Self::clean_up`] で候補ディレクトリをすべて片付ける）。
    fn publish(&mut self, record: &SearchRecord) -> Result<(), ErrorReport> {
        let bytes = search_record_json_vec(record)
            .map_err(|_| runtime("cannot serialize search record"))?;
        let mut cleaned = true;
        for (index, entry) in record.candidates.iter().enumerate() {
            if matches!(entry.result, CandidateSearchResult::Evaluated { .. }) {
                let outcome = self
                    .outcomes
                    .get(index)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| runtime("evaluated candidate has no train result"))?;
                let result_json = outcome_json_vec(outcome)
                    .map_err(|_| runtime("cannot serialize train result"))?;
                self.project.write_new(
                    candidate_rel(number_at(&self.numbers, index)?).join(RESULT_FILE),
                    &result_json,
                )?;
            } else if let Some(created) = self.created.get_mut(index).and_then(Option::take) {
                cleaned &= self.project.remove_created_dir(&created);
            }
        }
        if !cleaned {
            return Err(runtime("candidate directory could not be cleaned up"));
        }
        // 最後に原子的に公開する（途中終了で部分的な記録が残り再実行を塞がない。REQ-34・REQ-39）。
        self.project.publish_new_file(SEARCH_RECORD_FILE, &bytes)
    }

    /// 作った候補ディレクトリ（と、この呼び出しで作った `candidates/`）をすべて片付け、`report` を返す
    /// （片付けられなければ固定文言を付記する）。
    fn clean_up(&mut self, mut report: ErrorReport) -> ErrorReport {
        let mut cleaned = true;
        for created in self.created.iter_mut().filter_map(Option::take) {
            cleaned &= self.project.remove_created_dir(&created);
        }
        if let Some(parent) = self.parent.take() {
            cleaned &= self.project.remove_created_dir(&parent);
        }
        if !cleaned {
            report
                .message
                .push_str("; candidate directory could not be cleaned up");
        }
        report
    }
}

/// 学習ワーカー（Python）が報告した空入力のトークン列を、推論ランタイム（Rust）の前処理
/// （`encode_bytes(normalize_input(""), max_bytes)`）と照合する（REQ-23 境界値・TASK-23.2・#476）。
///
/// CLI 内の評価経路と推論経路は同じ Rust の pipeline なので食い違わない。食い違いうるのは学習時の
/// 前処理（`trainer/`）と推論ランタイムの間だけで、その検知をここで行う。食い違いは利用者入力が原因では
/// ないため `runtime_error`（70）・固定 message で止める（`max_bytes` は学習リクエストの値で、成果物の
/// `max_bytes` と一致することは `TrainOutcome::from_worker_stdout` が保証済み）。
fn check_empty_input_preprocessing(trainer_ids: &[i64], max_bytes: u32) -> Result<(), ErrorReport> {
    let runtime_ids = fandhe_edge_runtime::preprocess::encode_bytes(
        &fandhe_edge_runtime::preprocess::normalize_input(""),
        max_bytes as usize,
    );
    match compare_empty_input_encodings(&runtime_ids, trainer_ids) {
        Ok(EmptyInputConsistency::Consistent(_)) => Ok(()),
        Ok(EmptyInputConsistency::Diverged { .. }) | Err(_) => Err(runtime(
            "empty input preprocessing diverges between trainer and runtime",
        )),
    }
}

/// `split.json`（`inspect` の記録）を読み、取り込んだデータから分割を再現して照合する
/// （不一致は `invalid_input`。REQ-17・REQ-27）。`train`・`select` が同じ検証を通す。
///
/// 戻り値の seed は記録された値（`train` が学習リクエストの seed に使う）。
///
/// # Errors
/// 記録が読めない・不正・データと一致しない場合は `invalid_input`（64）等。
pub fn verified_split(
    project: &Project,
    records: &[ValidRecord],
) -> Result<(SplitResult, u32), ErrorReport> {
    let rows = split_rows(records)?;
    let split_record = read_split_record(project)?;
    let seed =
        u32::try_from(split_record.seed()).map_err(|_| invalid("split record is invalid"))?;
    let result = split_record
        .verify_against(&rows)
        .map_err(|_| invalid("split record does not match the data"))?;
    Ok((result, seed))
}

/// 候補 `index` の学習 seed を返す。`train --train-seed` で上書きされた候補は `train_seed.txt` の値、
/// それ以外は `split_seed`（`split.json` の seed）。`evaluate`・`select`・`package` が期待する
/// 学習リクエストを組み立てるときに使う（REQ-17・REQ-41）。
///
/// # Errors
/// 記録が読めない・`u32` として不正な場合は `invalid_input`（64）。
pub fn effective_train_seed(
    project: &Project,
    index: usize,
    split_seed: u32,
) -> Result<u32, ErrorReport> {
    let Some(bytes) = project.read_optional(candidate_rel(index).join(TRAIN_SEED_FILE), 16)? else {
        return Ok(split_seed);
    };
    // 正準形（`u32::to_string` と完全一致。`+7`・`007`・末尾改行は不可）だけを受理する。
    std::str::from_utf8(&bytes)
        .ok()
        .and_then(|t| t.parse::<u32>().ok().filter(|v| v.to_string() == t))
        .ok_or_else(|| invalid("train seed record is invalid"))
}

/// 候補 `index` の学習時の実行デバイスを `train_device.txt` から返す。記録が無い候補（cpu で学習した候補・
/// #665 以前の候補）は cpu。`evaluate`・`select`・`package` が期待する学習リクエストの device に使い、
/// `request.json` の device 単独の書き換えを [`request_matches_candidate`] で弾く（REQ-27・REQ-41・#665）。
///
/// # Errors
/// 記録が `gpu` 以外の場合は `invalid_input`（64。fail-closed）。
pub fn recorded_device(project: &Project, index: usize) -> Result<Device, ErrorReport> {
    match project
        .read_optional(candidate_rel(index).join(TRAIN_DEVICE_FILE), 8)?
        .as_deref()
    {
        None => Ok(Device::Cpu),
        Some(b"gpu") => Ok(Device::Gpu),
        Some(_) => Err(invalid("train device record is invalid")),
    }
}

/// 候補 `index` の `--batch-size` の記録（`train_batch_size.txt`）を返す。記録が無い候補（指定しなかった候補・
/// #689 以前の候補）は `None`（既定どおり）。`select`・`evaluate`・`package` が [`apply_batch_size`] で期待値へ
/// 反映し、`request.json` の `config.batch_size` 単独の書き換えを [`request_matches_candidate`] で弾く
/// （REQ-27・REQ-41・REQ-39・#689）。
///
/// # Errors
/// 記録が正準形の `1..=MAX_QWEN2_LORA_BATCH_SIZE`（`u32::to_string` と完全一致。`+2`・`02`・末尾改行・空は不可）
/// でなければ `invalid_input`（64。fail-closed）。読み込み前にサイズ上限（8 バイト）を確認する。
pub fn recorded_batch_size(project: &Project, index: usize) -> Result<Option<u32>, ErrorReport> {
    let Some(bytes) = project.read_optional(candidate_rel(index).join(TRAIN_BATCH_SIZE_FILE), 8)?
    else {
        return Ok(None);
    };
    std::str::from_utf8(&bytes)
        .ok()
        .and_then(|t| {
            t.parse::<u32>()
                .ok()
                .filter(|v| v.to_string() == t && (1..=MAX_QWEN2_LORA_BATCH_SIZE).contains(v))
        })
        .map(Some)
        .ok_or_else(|| invalid("train batch size record is invalid"))
}

/// `split.json` を読んで解析する（検証はしない。`package` が記録済みの seed を取り出すのにも使う）。
///
/// # Errors
/// 記録が読めない・不正な場合は `invalid_input`（64）等。
pub fn read_split_record(project: &Project) -> Result<SplitRecord, ErrorReport> {
    let split_bytes = project.read(SPLIT_FILE, crate::project::MAX_PROJECT_FILE_BYTES)?;
    let split_text =
        std::str::from_utf8(&split_bytes).map_err(|_| invalid("split record is invalid"))?;
    SplitRecord::from_json_str(split_text).map_err(|_| invalid("split record is invalid"))
}

/// `train --all` 済みのプロジェクトで、探索記録が候補 `index`（ID `candidate_id`）へ配分した持ち時間（秒）を
/// 返す（[`request_matches_candidate`] の期待値。REQ-18・REQ-27・#482）。`search_record.json` が無い（単発の
/// `train` だけの）プロジェクトは `None` で、時間制限は既定値と厳密に照合される。
///
/// 記録は保持 fd 起点・[`MAX_SEARCH_RECORD_BYTES`] の上限で読む（REQ-39）。
///
/// # Errors
/// 記録が壊れている・候補が記録に無い・ID が違う・`evaluated` でない場合は `invalid_input`（64。fail-closed）。
/// 読み込みの失敗は [`Project::read_optional`] と同じ写像（上限超過は 20、I/O 失敗は 70）。
pub fn allotted_time_limit(
    project: &Project,
    explicit_kinds: &[String],
    index: usize,
    candidate_id: &str,
) -> Result<Option<u32>, ErrorReport> {
    let Some(bytes) = project.read_optional(SEARCH_RECORD_FILE, MAX_SEARCH_RECORD_BYTES as u64)?
    else {
        return Ok(None);
    };
    // 探索記録は位置順。候補番号（欠番あり）を位置へ直して引く（#697）。
    let position = position_of(explicit_kinds, index)?;
    allotted_time_limit_seconds(&bytes, position, candidate_id)
        .map(Some)
        .map_err(|_| invalid("search record is invalid"))
}

/// 学習済みの候補 `index` の学習リクエストと結果を読み戻す（学習済みでなければ `None`）。
///
/// 結果は保存されたファイルをそのまま信用せず、学習ワーカーの標準出力と同じ再検証
/// （[`TrainOutcome::from_worker_stdout`]。`artifact_dir` の閉じ込め・`kind`・`label_order` 等の
/// リクエストとの一致）を通す（REQ-39）。
///
/// # Errors
/// 保存ファイルが読めない・再検証に失敗した場合。
pub fn load_trained(
    project: &Project,
    index: usize,
) -> Result<Option<(TrainRequest, TrainOutcome)>, ErrorReport> {
    let rel = candidate_rel(index);
    let Some(result_bytes) = project.read_optional(
        rel.join(RESULT_FILE),
        MAX_RESULT_BYTES_WITH_VALIDATION as u64,
    )?
    else {
        return Ok(None);
    };
    let request_bytes = project.read(rel.join(REQUEST_FILE), MAX_REQUEST_BYTES as u64)?;
    let request = TrainRequest::from_json_slice(&request_bytes).map_err(|e| e.to_error_report())?;
    // 保存済みの結果の再検証失敗（`artifact_dir` が期待する場所と違う等）は、ワーカーの実行時エラー
    // ではなくプロジェクト内の記録の不整合・改ざんなので `invalid_input`（固定語彙。REQ-39）。
    let outcome = TrainOutcome::from_worker_stdout(&result_bytes, &request)
        .map_err(|_| invalid("stored train result is invalid"))?;
    Ok(Some((request, outcome)))
}

/// 候補の学習リクエストを組み立てる（`train` が学習ワーカーへ渡すものと、`select`・`package` が
/// 期待値として組み立てるものの、唯一の作り方。REQ-27・REQ-39）。
///
/// `params`（[`resolve_candidates`] の結果）に、分割記録の validation 入力（`id` と `input` のみ。
/// 正解ラベルは渡さない）を付ける。`train_path`・`device`・制限値・`root`・`out_dir` などは
/// すべて `params` から決まる。
///
/// # Errors
/// リクエストの検証失敗（`TrainRequestError` の写像）。
pub fn build_train_request(
    params: TrainRequestParams,
    records: &[ValidRecord],
    split: &SplitResult,
) -> Result<TrainRequest, ErrorReport> {
    let validation: Vec<ValidationInput> = records
        .iter()
        .filter(|r| split.by_record.get(&r.id) == Some(&Split::Validation))
        .map(|r| ValidationInput::new(r.id.clone(), r.input.clone()))
        .collect();
    TrainRequest::new(params)
        .and_then(|r| r.with_validation_inputs(validation))
        .map_err(|e| e.to_error_report())
}

/// 保存済みの学習リクエストが、期待する学習リクエストと（`epochs` と、`qwen2_lora` の `base_model_dir` を除いて）完全に一致するかを返す
/// （`select`・`package` が、別の構成・別の場所の学習結果を候補 N として扱わないための照合。
/// REQ-27・REQ-39）。
///
/// 期待値は、`train` と同じ [`build_train_request`] に、`train` と同じ [`resolve_candidates`] で作った
/// 候補 N の `params` と、プロジェクトのデータ・`split.json`（`records`・`split`）を渡して丸ごと
/// 組み立て、保存済みのリクエストと構造全体で比べる。項目を列挙しないので、`TrainRequest` に項目が
/// 増えても自動で照合対象になる（`train_path`・`device`・時間と RSS の制限・validation 入力・
/// `root`・`out_dir` を含む）。`root` は絶対パスで記録されるので、プロジェクトのディレクトリを
/// 移動すると一致せず拒否される（fail-closed として許容する）。
///
/// `device` は例外にせず厳密に比べる: 呼び出し元が `params` の device に [`recorded_device`]（`train` が
/// request とは別に書く `train_device.txt`）を渡す。request.json か記録のどちらか片方だけの書き換えは
/// 不一致で拒否される（両方を書き換えれば通る。他の記録の束縛と同水準。#665）。
///
/// **例外は `epochs` と `base_model_dir` の 2 か所だけ**: `epochs` は `train --smoke` が 1 へ上書きする項目のため、
/// 期待値の `epochs` を保存済みリクエストの値に揃えてから比べる（smoke かどうかは別に
/// [`request_is_smoke_trained`] で判定する）。`base_model_dir`（`qwen2_lora` の候補に限る。文字列でない値は写さず不一致になる。#628）は
/// ベースモデルの場所で、同一性ではない（同一性の `base_model_sha256`・`base_model_name` 等は定義から
/// 組んで厳密に比べる）。例外に加えてよいのは同一性に関わらない項目だけ。
/// `time_limit_seconds` は除外しない: `allotted_time_limit` が `Some`（`train --all` の候補。
/// [`allotted_time_limit`] で探索記録から読んだ配分値）ならその値、`None`（単発の `train`）なら既定値を
/// 期待値にして厳密に比べる（保存後に時間制限だけを書き換えた request を通さない。REQ-18・REQ-27・#482）。
/// 実行時の環境でしか決まらない値（学習ワーカーの実行ファイルのパス等）はリクエストに含まれないため、
/// 除外した項目は他にない。
#[must_use]
pub fn request_matches_candidate(
    request: &TrainRequest,
    params: &TrainRequestParams,
    allotted_time_limit: Option<u32>,
    records: &[ValidRecord],
    split: &SplitResult,
) -> bool {
    let mut expected_params = params.clone();
    if allotted_time_limit.is_some() {
        expected_params.time_limit_seconds = allotted_time_limit;
    }
    match request.config().get("epochs") {
        Some(epochs) => {
            expected_params
                .config
                .insert("epochs".to_string(), epochs.clone());
        }
        None => {
            expected_params.config.remove("epochs");
        }
    }
    // ベースモデルの場所（#628）は同一性ではない（同一性は `base_model_sha256` 等が定義から束縛され、
    // `train` が起動前に実ファイルと照合済み）ため、ベースモデルを使う種類に限って保存値を期待値へ写す。
    // 文字列でない値は写さない（期待値に無い項目として不一致になる）。
    if params.kind == BASE_MODEL_KIND
        && let Some(dir) = request
            .config()
            .get(BASE_MODEL_DIR_KEY)
            .filter(|v| v.is_string())
    {
        expected_params
            .config
            .insert(BASE_MODEL_DIR_KEY.to_string(), dir.clone());
    }
    build_train_request(expected_params, records, split).is_ok_and(|expected| &expected == request)
}

/// 保存済みの学習リクエストが `train --smoke`（`epochs` を 1 へ上書きした短縮学習）のものか
/// （既定候補 `params` の `epochs` と異なるか）を返す。`request_matches_candidate` が `epochs` を
/// 比較から外す理由と同じ項目を見る判定で、smoke かどうかの判定はここに 1 つだけ置く。
/// `select` は smoke の結果も採点・選定できるが、`package` は既定で拒否する（REQ-27）。
#[must_use]
pub fn request_is_smoke_trained(request: &TrainRequest, params: &TrainRequestParams) -> bool {
    request.config().get("epochs") != params.config.get("epochs")
}

/// 学習用データの生成失敗を [`ErrorReport`] にする。上限超過は `limit_exceeded`（20。REQ-39）で、
/// 学習ワーカーの起動より前に止まる。それ以外は `runtime_error`（`message` は固定語彙）。
fn stage_file_error_report(error: StageFileError, message: &str) -> ErrorReport {
    match error {
        StageFileError::LimitExceeded => {
            fail(ExitCode::LimitExceeded, "training data exceeds size limit")
        }
        _ => runtime(message),
    }
}

/// 分割つきの合成レコード（`train_rows`・`package` の p95 計測入力のテストが共有する）。
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use std::collections::BTreeMap;

    /// `(id, split)` の並びから、入力が `input-<id>`・ラベルが `yes` のレコードと分割結果を作る。
    pub(crate) fn records_and_split(rows: &[(&str, Split)]) -> (Vec<ValidRecord>, SplitResult) {
        let labeled: Vec<(&str, Split, &str)> = rows
            .iter()
            .map(|(id, split)| (*id, *split, "yes"))
            .collect();
        records_and_split_labeled(&labeled)
    }

    /// `(id, split, label_id)` の並びから、入力が `input-<id>` のレコードと分割結果を作る。
    pub(crate) fn records_and_split_labeled(
        rows: &[(&str, Split, &str)],
    ) -> (Vec<ValidRecord>, SplitResult) {
        let records = rows
            .iter()
            .enumerate()
            .map(|(i, (id, _, label))| ValidRecord {
                line: i + 1,
                id: (*id).to_string(),
                input: format!("input-{id}"),
                label_id: (*label).to_string(),
                output_key: String::new(),
                output_original: String::new(),
                tags: None,
                group_id: None,
            })
            .collect();
        let by_record: BTreeMap<String, Split> = rows
            .iter()
            .map(|(id, split, _)| ((*id).to_string(), *split))
            .collect();
        let split = SplitResult {
            by_record,
            by_group: BTreeMap::new(),
            per_label: Vec::new(),
            rule_id: "test",
        };
        (records, split)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::records_and_split;
    use super::*;

    /// REQ-27・#338: `train_rows` は Train の行だけを入力順に返し、Validation・Test を除く。
    #[test]
    fn req27_issue338_train_rows_returns_only_train_in_order() {
        let (records, split) = records_and_split(&[
            ("a", Split::Train),
            ("b", Split::Validation),
            ("c", Split::Test),
            ("d", Split::Train),
        ]);
        let ids: Vec<&str> = train_rows(&records, &split)
            .map(|r| r.id.as_str())
            .collect();
        assert_eq!(ids, vec!["a", "d"]);
    }

    /// REQ-39: 学習用データの上限超過は `limit_exceeded`（20）、それ以外の失敗は `runtime_error`（70）。
    #[test]
    fn req39_stage_file_limit_maps_to_limit_exceeded() {
        let report = stage_file_error_report(StageFileError::LimitExceeded, "x");
        assert_eq!(report.code, ExitCode::LimitExceeded);
        assert_eq!(report.message, "training data exceeds size limit");
        let report =
            stage_file_error_report(StageFileError::Serialize, "cannot build training data");
        assert_eq!(report.code, ExitCode::RuntimeError);
        assert_eq!(report.message, "cannot build training data");
    }
}
/// `train --all` の探索予算の配線（REQ-18・REQ-34・REQ-39・TASK-18.1・TASK-18.2・#482・#483）。
///
/// 証拠の種別: テストハーネス。学習ジョブは偽の実行（`JobFn`）、時計は偽の単調時計で、子プロセスも
/// MLX も使わない（GPU を使わない）。データは本モジュールが生成する合成データのみ。
#[cfg(all(test, unix))]
mod all_tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;
    use std::time::Duration;

    use fandhe_edge_core::hash::Sha256Digest;
    use fandhe_edge_train::error::TrainRequestError;
    use fandhe_edge_train::time_allotment::TimeAllotmentError;

    use crate::args::{InspectArgs, RegisterArgs, SelectArgs, TrainOp, TrainTarget};

    const LABELS: [&str; 3] = ["alpha", "beta", "gamma"];
    /// `c1` の既定設定（`fixtures/train_contract/kind_defaults.json` と同じ具体値。結果の `config` は
    /// 既定値と完全一致する必要がある）。
    const C1_CONFIG: &str = r#"{"ngram_min":1,"ngram_max":4,"min_df":2,"max_features":200000,"C":1.0,"epochs":30,"batch_size":64,"lr":0.5}"#;

    /// 呼ばれるたびに 300 ms 進む偽の単調時計（候補の学習ジョブの外の処理時間の模擬。学習ジョブの
    /// 所要時間は `JobFn` が `now` を進めて表す）。
    struct FakeClock {
        now_ms: Rc<Cell<u64>>,
    }

    impl Clock for FakeClock {
        fn monotonic(&self) -> Duration {
            let now = self.now_ms.get() + 300;
            self.now_ms.set(now);
            Duration::from_millis(now)
        }
        fn unix_millis(&self) -> Result<u64, TimeAllotmentError> {
            Ok(1_790_000_000_000)
        }
    }

    /// `register`・`inspect` 済みのプロジェクト `proj` を持つ作業ディレクトリ（cwd）。
    fn inspected_workdir(case: &str) -> PathBuf {
        let dir = std::fs::canonicalize(std::env::temp_dir())
            .expect("temp dir")
            .join(format!("fandhe-train-all-{case}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("def")).expect("mkdir");
        let options: Vec<String> = LABELS
            .iter()
            .map(|l| format!(r#"{{"id":"{l}","display_name":"{l}","description":"dummy"}}"#))
            .collect();
        std::fs::write(
            dir.join("def/definition.json"),
            format!(
                r#"{{"schema":"fandhe-edge-model-definition/v1","name":"train_all","version":1,"judgment_type":"single_select","options":[{}],"io":{{"input":"bytes"}},"base_model":{}}}"#,
                options.join(","),
                write_base_model(&dir.join(BASE_MODEL_DIR))
            ),
        )
        .expect("definition");
        let mut data = String::new();
        for i in 0..30 {
            for l in LABELS {
                data.push_str(&format!(
                    "{{\"id\":\"{l}-{i}\",\"input\":\"{l} sample {i}\",\"output\":{{\"intent\":\"{l}\"}},\"group_id\":\"g-{l}-{i}\"}}\n"
                ));
            }
        }
        std::fs::write(dir.join("def/train.jsonl"), data).expect("train");
        super::super::register::run(
            &RegisterArgs {
                definition: "def/definition.json".into(),
                project_dir: "proj".into(),
                previous_project_dir: None,
            },
            &dir,
        )
        .expect("register");
        super::super::inspect::run(
            &InspectArgs {
                project_dir: "proj".into(),
                seed: 42,
            },
            &dir,
        )
        .expect("inspect");
        dir
    }

    /// 合成のベースモデルを置く cwd 配下のディレクトリ（`--kind qwen2_lora` の候補が要する。#628）。
    const BASE_MODEL_DIR: &str = "bm";

    /// `dir` に最小のベースモデル 3 ファイルを置き、定義の `base_model` の JSON を返す（#628）。
    fn write_base_model(dir: &Path) -> String {
        std::fs::create_dir_all(dir).expect("base model dir");
        let header = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend_from_slice(header.as_bytes());
        weights.extend_from_slice(&[0; 4]);
        let files: [(&str, Vec<u8>); 3] = [
            ("config.json", br#"{"model_type":"qwen2"}"#.to_vec()),
            ("model.safetensors", weights),
            (
                "tokenizer.json",
                br#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]}}"#.to_vec(),
            ),
        ];
        let sha: Vec<String> = files
            .iter()
            .map(|(name, bytes)| {
                std::fs::write(dir.join(name), bytes).expect("base model file");
                format!(r#""{name}":"{}""#, Sha256Digest::of_bytes(bytes).to_hex())
            })
            .collect();
        format!(r#"{{"name":"tiny","sha256":{{{}}}}}"#, sha.join(","))
    }

    /// `--kind qwen2_lora --base-model-dir bm` の `train --all`（#628）。
    fn qwen2_all_args() -> TrainArgs {
        TrainArgs {
            kinds: vec!["qwen2_lora".to_string()],
            base_model_dir: Some(BASE_MODEL_DIR.into()),
            batch_size: None,
            device: Device::Cpu,
            ..all_args()
        }
    }

    fn all_args() -> TrainArgs {
        TrainArgs {
            kinds: Vec::new(),
            base_model_dir: None,
            batch_size: None,
            device: Device::Cpu,
            project_dir: "proj".into(),
            op: TrainOp::Run(TrainTarget::All {
                budget: SearchBudget::default(),
            }),
            smoke: false,
            train_seed: None,
        }
    }

    /// 偽の `c1` 学習: 成果物（共有 fixture の ONNX と `artifact.json`）を置き、validation を常に `alpha` と
    /// 予測した成功結果を返す。
    fn fake_c1_success(request: &TrainRequest) -> TrainOutcome {
        fake_c1_outcome(request, "[0]")
    }

    /// [`fake_c1_success`] の空入力のトークン列を指定できる版（`[0]` が推論ランタイムと一致する値）。
    fn fake_c1_outcome(request: &TrainRequest, empty_input_ids: &str) -> TrainOutcome {
        assert_eq!(request.kind(), "c1", "only c1 is expected to run");
        let out_dir = format!("{}/{}", request.root(), request.out_dir());
        std::fs::create_dir(&out_dir).expect("out dir");
        let onnx = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/onnx_parity/c1.onnx"
        ))
        .expect("fixture onnx");
        std::fs::write(format!("{out_dir}/model.onnx"), &onnx).expect("onnx");
        let sha = Sha256Digest::of_bytes(&onnx).to_hex();
        let labels = r#""alpha","beta","gamma""#;
        let (version, max_bytes) = (request.kind_version(), request.max_bytes());
        std::fs::write(
            format!("{out_dir}/artifact.json"),
            format!(
                r#"{{"kind":"c1","kind_version":{version},"max_bytes":{max_bytes},"label_order":[{labels}],"onnx_file":"model.onnx","onnx_sha256":"{sha}"}}"#
            ),
        )
        .expect("artifact.json");
        let predictions: Vec<String> = request
            .validation_inputs()
            .unwrap_or_default()
            .iter()
            .map(|v| {
                format!(
                    r#"{{"id":"{}","status":"ok","predicted_label":"alpha"}}"#,
                    v.id()
                )
            })
            .collect();
        let stdout = format!(
            r#"{{"status":"ok","artifact_dir":"{out_dir}","artifact":{{"kind":"c1","kind_version":{version},"selector_version":"0.1","config":{C1_CONFIG},"label_order":[{labels}],"output_type":"choice","max_bytes":{max_bytes},"onnx_file":"model.onnx","onnx_sha256":"{sha}","created_utc":"2026-09-30T00:00:00Z","candidate_label":"c1"}},"empty_input_ids":{empty_input_ids},"validation_predictions":[{}]}}"#,
            predictions.join(",")
        );
        TrainOutcome::from_worker_stdout(stdout.as_bytes(), request).expect("fake outcome")
    }

    /// REQ-18・TASK-18.1・TASK-18.2・#482・#483: 予算 3 秒（開始時の残り 2 秒台を均等割りし、1 候補目の
    /// 持ち時間は 1 秒）で 1 候補目が持ち時間内（900 ms）に完了し、候補の外の処理と合わせて 2.4 秒を
    /// 使うと、残り予算が 1 秒未満になり 2 候補目は未着手（`not_started`・
    /// `search_budget`）。評価済みが 1 件あるので exit 0・`budget_reached:true`。`result.json` は
    /// 1 候補目だけ、2 候補目の候補ディレクトリは作られず、`search_record.json` が残り、`select` は
    /// 1 候補目を選ぶ（保存済み `request.json` の `time_limit_seconds:1` が照合を通る）。
    #[test]
    fn req18_issue482_small_budget_evaluates_first_and_leaves_second_not_started() {
        let cwd = inspected_workdir("small");
        let now_ms = Rc::new(Cell::new(0));
        let clock = FakeClock {
            now_ms: Rc::clone(&now_ms),
        };
        let job_now = Rc::clone(&now_ms);
        let make_job = move || -> Result<Box<JobFn<'static>>, ErrorReport> {
            Ok(Box::new(
                move |request: &TrainRequest, _job: ConfinedPackage| {
                    job_now.set(job_now.get() + 600);
                    Ok(fake_c1_success(request))
                },
            ))
        };
        let budget = SearchBudget::new(3).expect("budget");
        let report =
            run_all_with(&all_args(), budget, &cwd, make_job, &clock).expect("train --all");
        assert_eq!(
            report.to_json_line().expect("json"),
            "{\"step\":\"train\",\"status\":\"ok\",\"budget_seconds\":3,\"budget_reached\":true,\"total_elapsed_ms\":2700,\"candidates\":[{\"candidate\":0,\"kind\":\"c1\",\"result\":\"evaluated\",\"budget_reached\":null},{\"candidate\":1,\"kind\":\"c3\",\"result\":\"not_started\",\"budget_reached\":\"search_budget\"}]}"
        );
        let proj = cwd.join("proj");
        assert!(proj.join("candidates/0/result.json").is_file());
        assert!(!proj.join("candidates/1").exists());
        let request =
            std::fs::read_to_string(proj.join("candidates/0/request.json")).expect("request.json");
        assert!(request.contains("\"time_limit_seconds\":1,"), "{request}");
        let record = std::fs::read_to_string(proj.join(SEARCH_RECORD_FILE)).expect("record");
        assert!(
            record.starts_with("{\"budget_seconds\":3,\"per_candidate_policy\":\"even_split\",")
        );
        assert!(record.ends_with("\"budget_reached\":true}\n"), "{record}");
        assert!(!record.contains("predicted"), "{record}");

        let selected = super::super::select::run(
            &SelectArgs {
                kinds: Vec::new(),
                project_dir: "proj".into(),
            },
            &cwd,
        )
        .expect("select")
        .to_json_line()
        .expect("json");
        assert!(
            selected.starts_with(
                "{\"step\":\"select\",\"status\":\"ok\",\"candidate\":0,\"kind\":\"c1\""
            ),
            "{selected}"
        );
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-18・REQ-34・#482: 全候補の学習ワーカーが失敗（予算到達なし）すると、宣言順で最初の失敗候補の
    /// 失敗コードの写像（`training_diverged` は 12）で終わる。候補ディレクトリはすべて片付けられ、
    /// `search_record.json` は残る。再実行は既存の探索記録で `invalid_input`（やり直しは新規。REQ-34）。
    #[test]
    fn req18_issue482_all_failed_maps_first_worker_failure_and_keeps_record() {
        let cwd = inspected_workdir("failed");
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        let make_job = || -> Result<Box<JobFn<'static>>, ErrorReport> {
            Ok(Box::new(|request: &TrainRequest, _job: ConfinedPackage| {
                let stdout = br#"{"status":"error","code":"training_diverged","message":"x"}"#;
                Ok(TrainOutcome::from_worker_stdout(stdout, request).expect("failure"))
            }))
        };
        let error = run_all_with(&all_args(), SearchBudget::default(), &cwd, make_job, &clock)
            .expect_err("no candidate evaluated");
        // 探索が続く候補のワーカー失敗は従来どおりの 2 キー（中断の形にしない。#486）。
        assert_eq!(
            train_error_pair(&error),
            (ExitCode::Pending, "train worker failed: training_diverged")
        );
        let proj = cwd.join("proj");
        assert!(!proj.join("candidates/0").exists());
        assert!(!proj.join("candidates/1").exists());
        let record = std::fs::read_to_string(proj.join(SEARCH_RECORD_FILE)).expect("record");
        assert!(
            record.contains("\"result\":\"training_not_completed\""),
            "{record}"
        );
        assert!(record.ends_with("\"budget_reached\":false}\n"), "{record}");

        let again = run_all_with(
            &all_args(),
            SearchBudget::default(),
            &cwd,
            || -> Result<Box<JobFn<'static>>, ErrorReport> { panic!("must not start jobs") },
            &clock,
        )
        .expect_err("existing record");
        assert_eq!(
            train_error_pair(&again),
            (ExitCode::InvalidInput, "search record already exists")
        );
        // `train --all` 済みのプロジェクトへの単発の `train --candidate` も同じく拒否する（予算内と予算外で
        // 学習した候補を混ぜない。REQ-18）。学習ワーカーの発見より前に止まり、候補ディレクトリを作らない。
        let single = TrainArgs {
            op: TrainOp::Run(TrainTarget::Candidate(0)),
            ..all_args()
        };
        let rejected = run(&single, 0, &cwd).expect_err("existing record");
        assert_eq!(
            train_error_pair(&rejected),
            (ExitCode::InvalidInput, "search record already exists")
        );
        assert!(!proj.join("candidates/0").exists());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-41・TASK-41.10-1: `--kind` が無ければ `train --all` の候補は既定候補の 2 件のまま、
    /// `--kind qwen2_lora` ありなら 3 件目（候補 2）に明示指定専用の種類が載る（偽の実行器。
    /// 証拠種別: テストハーネス）。
    #[test]
    fn req41_train_all_adds_explicit_kind_only_when_named() {
        let run_with = |case: &str, kinds: Vec<String>| {
            let cwd = inspected_workdir(case);
            let clock = FakeClock {
                now_ms: Rc::new(Cell::new(0)),
            };
            let make_job = || -> Result<Box<JobFn<'static>>, ErrorReport> {
                Ok(Box::new(|request: &TrainRequest, _job: ConfinedPackage| {
                    if request.kind() == "c1" {
                        return Ok(fake_c1_success(request));
                    }
                    let stdout = br#"{"status":"error","code":"training_diverged","message":"x"}"#;
                    Ok(TrainOutcome::from_worker_stdout(stdout, request).expect("failure"))
                }))
            };
            let args = TrainArgs {
                base_model_dir: (!kinds.is_empty()).then(|| BASE_MODEL_DIR.into()),
                batch_size: None,
                device: Device::Cpu,
                kinds,
                ..all_args()
            };
            let line = run_all_with(&args, SearchBudget::default(), &cwd, make_job, &clock)
                .expect("train --all")
                .to_json_line()
                .expect("json");
            let _ = std::fs::remove_dir_all(&cwd);
            line
        };
        let plain = run_with("kind-none", Vec::new());
        assert!(!plain.contains("qwen2_lora"), "{plain}");
        assert!(!plain.contains("\"candidate\":2"), "{plain}");
        let named = run_with("kind-named", vec!["qwen2_lora".to_string()]);
        assert!(
            named.contains("{\"candidate\":2,\"kind\":\"qwen2_lora\","),
            "{named}"
        );
    }

    /// REQ-41・TASK-41.10-1: `select --kind` は選定記録に `explicit_kinds` を残し、`--kind` が無ければ
    /// 欄を出さない（従来の記録と同じ）。一覧に無い種類は `invalid_input`。
    #[test]
    fn req41_select_records_explicit_kinds_only_when_named() {
        let cwd = inspected_workdir("kind-select");
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        let make_job = || -> Result<Box<JobFn<'static>>, ErrorReport> {
            Ok(Box::new(|request: &TrainRequest, _job: ConfinedPackage| {
                if request.kind() == "c1" {
                    return Ok(fake_c1_success(request));
                }
                let stdout = br#"{"status":"error","code":"training_diverged","message":"x"}"#;
                Ok(TrainOutcome::from_worker_stdout(stdout, request).expect("failure"))
            }))
        };
        run_all_with(&all_args(), SearchBudget::default(), &cwd, make_job, &clock)
            .expect("train --all");
        let select = |kinds: Vec<String>| {
            super::super::select::run(
                &SelectArgs {
                    project_dir: "proj".into(),
                    kinds,
                },
                &cwd,
            )
        };
        let bad = select(vec!["c1".to_string()]).expect_err("c1 is not an explicit-only kind");
        assert_eq!(bad.code, ExitCode::InvalidInput);
        let sel_path = cwd.join("proj/selection_record.json");
        assert!(!sel_path.exists());
        // 探索記録は 2 候補なので、明示指定専用の種類を足した族は記録と一致せず拒否する。
        let grown = select(vec!["qwen2_lora".to_string()]).expect_err("family would grow");
        assert_eq!(grown.code, ExitCode::InvalidInput);
        assert!(!sel_path.exists());
        select(Vec::new()).expect("select");
        let record = std::fs::read_to_string(&sel_path).expect("record");
        assert!(!record.contains("explicit_kinds"), "{record}");
        // 探索時の候補ディレクトリ 3 件目が在るのに `--kind` を省くと、候補集合が小さくなるので拒否する。
        std::fs::remove_file(&sel_path).expect("remove");
        std::fs::create_dir_all(cwd.join("proj/candidates/2")).expect("mkdir");
        let err = select(Vec::new()).expect_err("family would shrink");
        assert_eq!(err.code, ExitCode::InvalidInput);
        assert!(!sel_path.exists());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-25・REQ-41・TASK-41.10-1: `train --all --kind qwen2_lora` で 3 件目が失敗して候補ディレクトリが
    /// 片付けられても、探索記録（3 候補）と再構成した候補集合（`--kind` 省略で 2 候補）の不一致を
    /// `select` が拒否する（Holm の family_size の縮小を防ぐ。証拠種別: テストハーネス）。
    #[test]
    fn req25_select_rejects_family_shrink_after_failed_explicit_candidate_cleanup() {
        let cwd = inspected_workdir("kind-shrink");
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        let make_job = || -> Result<Box<JobFn<'static>>, ErrorReport> {
            Ok(Box::new(|request: &TrainRequest, _job: ConfinedPackage| {
                if request.kind() == "c1" {
                    return Ok(fake_c1_success(request));
                }
                let stdout = br#"{"status":"error","code":"training_diverged","message":"x"}"#;
                Ok(TrainOutcome::from_worker_stdout(stdout, request).expect("failure"))
            }))
        };
        let args = qwen2_all_args();
        run_all_with(&args, SearchBudget::default(), &cwd, make_job, &clock).expect("train --all");
        assert!(!cwd.join("proj/candidates/2").exists());
        let select = |kinds: Vec<String>| {
            super::super::select::run(
                &SelectArgs {
                    project_dir: "proj".into(),
                    kinds,
                },
                &cwd,
            )
        };
        let err = select(Vec::new()).expect_err("family would shrink");
        assert_eq!(err.code, ExitCode::InvalidInput);
        assert!(!cwd.join("proj/selection_record.json").exists());
        select(vec!["qwen2_lora".to_string()]).expect("same --kind passes");
        let record =
            std::fs::read_to_string(cwd.join("proj/selection_record.json")).expect("record");
        assert!(
            record.contains("\"explicit_kinds\":[\"qwen2_lora\"]"),
            "{record}"
        );
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-41・TASK-41.10-1: `--kind` が無ければ候補 2 は範囲外、明示指定専用の種類と `--smoke` の併用は
    /// 学習ワーカーを起動する前に `invalid_input`。
    #[test]
    fn req41_train_single_explicit_kind_index_and_smoke_are_guarded() {
        let cwd = inspected_workdir("kind-single");
        let single = TrainArgs {
            op: TrainOp::Run(TrainTarget::Candidate(2)),
            ..all_args()
        };
        let e = run(&single, 2, &cwd).expect_err("out of range");
        assert_eq!(
            train_error_pair(&e),
            (ExitCode::InvalidInput, "candidate index is out of range")
        );
        let smoke = TrainArgs {
            kinds: vec!["qwen2_lora".to_string()],
            base_model_dir: None,
            batch_size: None,
            device: Device::Cpu,
            smoke: true,
            ..single
        };
        let e = run(&smoke, 2, &cwd).expect_err("smoke is rejected");
        assert_eq!(
            train_error_pair(&e),
            (
                ExitCode::InvalidInput,
                "smoke training is not supported for explicit-only kinds"
            )
        );
        let ar_smoke = TrainArgs {
            kinds: vec!["autoregressive".to_string()],
            op: TrainOp::Run(TrainTarget::Candidate(3)),
            ..smoke
        };
        let e = run(&ar_smoke, 3, &cwd).expect_err("autoregressive smoke is rejected");
        assert_eq!(
            train_error_pair(&e),
            (
                ExitCode::InvalidInput,
                "smoke training is not supported for explicit-only kinds"
            )
        );
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-18・REQ-39・#482: 学習ジョブが壁時計の締め切りで止められた（`WallTimeout`）候補は、探索全体の
    /// 失敗ではなく候補の時間切れ（`training_timed_out`・`candidate_time_limit`）として扱われ、候補
    /// ディレクトリは片付けられる。評価済みの候補（c1）は `result.json` とともに残り、exit 0。
    #[test]
    fn req18_issue482_wall_timeout_is_candidate_time_limit_and_keeps_evaluated() {
        let cwd = inspected_workdir("walltimeout");
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        let make_job = || -> Result<Box<JobFn<'static>>, ErrorReport> {
            Ok(Box::new(|request: &TrainRequest, _job: ConfinedPackage| {
                if request.kind() == "c3" {
                    return Err(TrainProcessError::WallTimeout {
                        limit_ms: 1000,
                        child_reaped: true,
                    }
                    .into());
                }
                Ok(fake_c1_success(request))
            }))
        };
        let report = run_all_with(&all_args(), SearchBudget::default(), &cwd, make_job, &clock)
            .expect("train --all");
        let line = report.to_json_line().expect("json");
        assert!(
            line.starts_with("{\"step\":\"train\",\"status\":\"ok\",\"budget_seconds\":3600,\"budget_reached\":true,"),
            "{line}"
        );
        assert!(
            line.ends_with("\"candidates\":[{\"candidate\":0,\"kind\":\"c1\",\"result\":\"evaluated\",\"budget_reached\":null},{\"candidate\":1,\"kind\":\"c3\",\"result\":\"training_timed_out\",\"budget_reached\":\"candidate_time_limit\"}]}"),
            "{line}"
        );
        let proj = cwd.join("proj");
        assert!(proj.join("candidates/0/result.json").is_file());
        assert!(!proj.join("candidates/1").exists());
        assert!(proj.join(SEARCH_RECORD_FILE).is_file());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・REQ-39・#482: 時間切れ以外の学習ジョブの失敗（起動失敗）は探索全体を止め、単発の `train` と
    /// 同じ写像（`runtime_error`・70）で返す。それまでに作った候補ディレクトリと、この呼び出しで作った
    /// `candidates/` はすべて片付けられ、探索記録は書かない（探索が完了していないため）。
    #[test]
    fn req34_issue482_process_failure_cleans_every_candidate_dir() {
        let cwd = inspected_workdir("spawnfail");
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        let make_job = || -> Result<Box<JobFn<'static>>, ErrorReport> {
            Ok(Box::new(|request: &TrainRequest, _job: ConfinedPackage| {
                if request.kind() == "c3" {
                    return Err(TrainProcessError::Spawn {
                        kind: std::io::ErrorKind::NotFound,
                    }
                    .into());
                }
                Ok(fake_c1_success(request))
            }))
        };
        let error = run_all_with(&all_args(), SearchBudget::default(), &cwd, make_job, &clock)
            .expect_err("spawn failure");
        assert_eq!(
            train_error_pair(&error),
            (
                ExitCode::RuntimeError,
                "failed to spawn worker process: NotFound"
            )
        );
        let proj = cwd.join("proj");
        assert!(!proj.join("candidates").exists());
        assert!(!proj.join(SEARCH_RECORD_FILE).exists());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-23・TASK-23.2・#482: 学習ワーカーの空入力の前処理が推論ランタイムと食い違うと、単発の `train` と
    /// 同じ `runtime_error`（70）・固定 message で止まり、候補ディレクトリ・`candidates/` を残さない。
    #[test]
    fn req23_issue482_empty_input_divergence_cleans_every_candidate_dir() {
        let cwd = inspected_workdir("diverge");
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        let make_job = || -> Result<Box<JobFn<'static>>, ErrorReport> {
            Ok(Box::new(|request: &TrainRequest, _job: ConfinedPackage| {
                Ok(fake_c1_outcome(request, "[0,0]"))
            }))
        };
        let error = run_all_with(&all_args(), SearchBudget::default(), &cwd, make_job, &clock)
            .expect_err("divergence");
        assert_eq!(
            train_error_pair(&error),
            (
                ExitCode::RuntimeError,
                "empty input preprocessing diverges between trainer and runtime"
            )
        );
        let proj = cwd.join("proj");
        assert!(!proj.join("candidates").exists());
        assert!(!proj.join(SEARCH_RECORD_FILE).exists());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-21・REQ-39・#482: 探索自体の失敗の写像。学習リクエストの組み立ての失敗（`Request`・
    /// `InvalidRequest`）は単発の `train` と同じ写像（設定の上限超過は `limit_exceeded`・20）、学習ジョブの
    /// 起動失敗は `TrainProcessError` の写像、それ以外は `runtime_error`（70）・固定 message。
    #[test]
    fn req21_issue482_search_error_maps_like_single_train() {
        let too_large = || TrainRequestError::ConfigTooLarge { limit: 1 };
        let request_error = SearchError::<AllRunError>::Candidate {
            index: 0,
            source: CandidateTimeError::Request(too_large()),
        };
        assert_eq!(
            error_pair(&search_error_report(request_error)),
            (
                ExitCode::LimitExceeded,
                "train request config exceeds 1 bytes limit"
            )
        );
        let invalid_request = SearchError::<AllRunError>::InvalidRequest {
            index: 1,
            source: too_large(),
        };
        assert_eq!(
            search_error_report(invalid_request).code,
            ExitCode::LimitExceeded
        );
        let wall = SearchError::Candidate {
            index: 0,
            source: CandidateTimeError::Runner(AllRunError::Process(
                TrainProcessError::WallTimeout {
                    limit_ms: 5,
                    child_reaped: true,
                },
                None,
            )),
        };
        assert_eq!(search_error_report(wall).code, ExitCode::LimitExceeded);
        let prepared = SearchError::Candidate {
            index: 0,
            source: CandidateTimeError::Runner(AllRunError::Report(invalid("x"))),
        };
        assert_eq!(
            error_pair(&search_error_report(prepared)),
            (ExitCode::InvalidInput, "x")
        );
        assert_eq!(
            error_pair(&search_error_report(SearchError::EmptyCandidates)),
            (ExitCode::RuntimeError, "candidate search failed")
        );
        assert_eq!(
            error_pair(&search_error_report(
                SearchError::ValidationSplitHashMismatch
            )),
            (ExitCode::RuntimeError, "candidate search failed")
        );
    }

    /// `proj/candidates/<index>/job/` に `state` の終端記録を作り、目印のファイルを候補ディレクトリへ置く。
    fn leftover_candidate(cwd: &Path, index: usize, state: JobState) {
        use fandhe_edge_train::job_record::{JobFailure, JobRecorder};
        let job = cwd.join(format!("proj/candidates/{index}/job"));
        std::fs::create_dir_all(&job).expect("job dir");
        let failure = (state == JobState::Failed).then_some(JobFailure::Error {
            code: ExitCode::RuntimeError,
        });
        JobRecorder::begin(&job, 100)
            .expect("begin")
            .finish(state, failure, 110)
            .expect("finish");
        std::fs::write(cwd.join(format!("proj/candidates/{index}/stale.bin")), b"x").expect("mark");
    }

    /// REQ-34・#485: `train --all` の開始時も単発の `train` と同じやり直し規則を使う。`failed`・`cancelled`
    /// で `result.json` の無い候補ディレクトリは消して新規に学習する（残骸の目印は消える）。
    #[test]
    fn req34_train_all_restarts_failed_and_cancelled_candidates() {
        let cwd = inspected_workdir("allrestart");
        leftover_candidate(&cwd, 0, JobState::Failed);
        leftover_candidate(&cwd, 1, JobState::Cancelled);
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        let make_job = || -> Result<Box<JobFn<'static>>, ErrorReport> {
            Ok(Box::new(|request: &TrainRequest, _job: ConfinedPackage| {
                if request.kind() == "c3" {
                    let stdout = br#"{"status":"error","code":"training_diverged","message":"x"}"#;
                    return Ok(TrainOutcome::from_worker_stdout(stdout, request).expect("failure"));
                }
                Ok(fake_c1_success(request))
            }))
        };
        run_all_with(&all_args(), SearchBudget::default(), &cwd, make_job, &clock)
            .expect("train --all");
        let proj = cwd.join("proj");
        assert!(proj.join("candidates/0/result.json").is_file());
        assert!(!proj.join("candidates/0/stale.bin").exists());
        // c3 は今回も失敗したため、`--all` の規則どおり片付けられる。
        assert!(!proj.join("candidates/1").exists());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・#485: `train --all` の開始時、1 件でもやり直せない候補（実行中・成功済み・`result.json` あり・
    /// 記録なし）があれば 64 で止まり、やり直せる候補も含めて何も消さない（学習ジョブも始めない）。
    #[test]
    fn req34_train_all_refuses_unrestartable_candidates_without_deleting() {
        use fandhe_edge_train::job_record::JobRecorder;
        let never =
            || -> Result<Box<JobFn<'static>>, ErrorReport> { panic!("must not start jobs") };
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        let cwd = inspected_workdir("allrefuse");
        let proj = cwd.join("proj");
        leftover_candidate(&cwd, 0, JobState::Failed);

        // 記録なし。
        std::fs::create_dir_all(proj.join("candidates/1")).expect("no record");
        let e = run_all_with(&all_args(), SearchBudget::default(), &cwd, never, &clock)
            .expect_err("no record");
        assert_eq!(
            train_error_pair(&e),
            (ExitCode::InvalidInput, "candidate directory already exists")
        );
        assert!(proj.join("candidates/0/stale.bin").is_file());
        std::fs::remove_dir(proj.join("candidates/1")).expect("rm");

        // 実行中（所有者が lock を保持）。
        std::fs::create_dir_all(proj.join("candidates/1/job")).expect("job");
        let owner = JobRecorder::begin(&proj.join("candidates/1/job"), 100).expect("begin");
        let e = run_all_with(&all_args(), SearchBudget::default(), &cwd, never, &clock)
            .expect_err("running");
        assert_eq!(
            train_error_pair(&e),
            (ExitCode::InvalidInput, "job is running")
        );
        assert!(proj.join("candidates/0/stale.bin").is_file());
        owner
            .finish(JobState::Succeeded, None, 110)
            .expect("finish");

        // 成功済み。
        let e = run_all_with(&all_args(), SearchBudget::default(), &cwd, never, &clock)
            .expect_err("succeeded");
        assert_eq!(
            train_error_pair(&e),
            (ExitCode::InvalidInput, "candidate directory already exists")
        );
        std::fs::remove_dir_all(proj.join("candidates/1")).expect("rm");

        // `failed` でも `result.json` あり。
        std::fs::write(proj.join("candidates/0/result.json"), b"{}").expect("result");
        let e = run_all_with(&all_args(), SearchBudget::default(), &cwd, never, &clock)
            .expect_err("result.json");
        assert_eq!(
            train_error_pair(&e),
            (ExitCode::InvalidInput, "candidate directory already exists")
        );
        assert!(proj.join("candidates/0/stale.bin").is_file());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    fn error_pair(report: &ErrorReport) -> (ExitCode, &str) {
        (report.code, report.message.as_str())
    }

    /// 従来の 2 キーの失敗であることを確かめて `(code, message)` を返す。
    /// REQ-34・REQ-39・TASK-34.1・#484: `--all` で実行中にキャンセル要求を検出した候補は、学習ジョブが壁時計超過
    /// （`WallTimeout`。本来は候補の時間切れで探索が次へ進む）で終わっても探索全体の中断として扱う。c3 は
    /// 起動せず、候補ディレクトリ・`candidates/` を片付け、`search_record.json` を書かず、70・`training cancelled`
    /// の中断報告（ジョブ記録は `failed`＋`limit_exceeded`）を返す。要求を検出していなければ従来どおり時間切れ。
    #[test]
    fn req34_issue484_cancel_beats_wall_timeout_and_aborts_search() {
        use fandhe_edge_train::job_record::{JobRecorder, classify_run_end};
        let wall = || TrainProcessError::WallTimeout {
            limit_ms: 1000,
            child_reaped: true,
        };
        // 要求を検出していなければ壁時計超過のまま（`is_wall_timeout` で探索が続く側）。
        let not_cancelled = all_job_result(
            Err(RecordedJobError::Run(
                wall(),
                guidance_for_run(&Err(wall())),
            )),
            false,
        );
        assert!(
            matches!(&not_cancelled, Err(e) if <CandidateDirRunner<'_, '_> as CandidateRunner>::is_wall_timeout(e)),
            "wall timeout must stay a candidate time limit without a cancel request"
        );

        let cwd = inspected_workdir("cancelwall");
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        let started = Rc::new(Cell::new(0_u32));
        let job_started = Rc::clone(&started);
        let make_job = move || -> Result<Box<JobFn<'static>>, ErrorReport> {
            Ok(Box::new(
                move |_request: &TrainRequest, job: ConfinedPackage| {
                    job_started.set(job_started.get() + 1);
                    // 本番と同じく記録を残す（壁時計超過の終端記録）。
                    let run: Result<TrainRunEnd, TrainProcessError> = Err(wall());
                    let (state, failure) = classify_run_end(&run, 130);
                    JobRecorder::begin_in(Box::new(ConfinedJobDir(Arc::new(job))), 100)
                        .expect("begin")
                        .finish(state, failure, 130)
                        .expect("finish");
                    all_job_result(
                        Err(RecordedJobError::Run(wall(), guidance_for_run(&run))),
                        true,
                    )
                },
            ))
        };
        let error = run_all_with(&all_args(), SearchBudget::default(), &cwd, make_job, &clock)
            .expect_err("cancelled");
        let TrainError::Interrupted(report) = error else {
            panic!("expected interrupted report: {error:?}");
        };
        assert_eq!(report.exit_code(), ExitCode::RuntimeError);
        assert_eq!(
            report.to_json_line().expect("json"),
            "{\"code\":\"runtime_error\",\"message\":\"training cancelled\",\"step\":\"train\",\"candidate\":0,\"job\":{\"state\":\"failed\",\"crash_detected\":false,\"failure\":{\"kind\":\"error\",\"code\":\"limit_exceeded\"},\"record_updated\":false},\"restart\":{\"resumable\":false,\"action\":\"restart_from_scratch\",\"reason_code\":\"resume_not_supported\",\"out_dir_action\":\"not_inspected\",\"message\":\"Resume is not supported. Restart the job from scratch; the state of out_dir was not inspected, so check it before reuse.\"}}"
        );
        assert_eq!(started.get(), 1, "the search must not continue to c3");
        let proj = cwd.join("proj");
        assert!(!proj.join("candidates").exists());
        assert!(!proj.join(SEARCH_RECORD_FILE).exists());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// 学習ジョブを 1 度も呼ばれてはならない偽の実行器（照合で止まることの確認用。#628）。
    fn job_must_not_run() -> Result<Box<JobFn<'static>>, ErrorReport> {
        Ok(Box::new(|_: &TrainRequest, _: ConfinedPackage| {
            panic!("the training job must not start")
        }))
    }

    /// REQ-41・REQ-39・#628: `--base-model-dir` の組み合わせ違反・経路違反（`../`・cwd 外の絶対パス・cwd 外を指す
    /// symlink）・sha256 不一致は、候補ディレクトリを
    /// 作る前・学習ワーカーを起動する前に 64 で止まる（証拠種別: テストハーネス）。
    #[test]
    fn req41_issue628_base_model_dir_is_checked_before_any_side_effect() {
        let cwd = inspected_workdir("bm-guard");
        let outside = std::fs::canonicalize(std::env::temp_dir()).expect("tmp");
        std::os::unix::fs::symlink(&outside, cwd.join("bm-link")).expect("link");
        let cases: Vec<(TrainArgs, &str)> = vec![
            (
                TrainArgs {
                    kinds: vec!["qwen2_lora".to_string()],
                    ..all_args()
                },
                "base model directory is required for qwen2_lora",
            ),
            (
                TrainArgs {
                    base_model_dir: Some(BASE_MODEL_DIR.into()),
                    batch_size: None,
                    device: Device::Cpu,
                    ..all_args()
                },
                "option --base-model-dir requires --kind qwen2_lora",
            ),
            (
                TrainArgs {
                    base_model_dir: Some("../bm".into()),
                    batch_size: None,
                    device: Device::Cpu,
                    ..qwen2_all_args()
                },
                "path rejected: path_escapes_root",
            ),
            (
                TrainArgs {
                    base_model_dir: Some(outside.clone()),
                    batch_size: None,
                    device: Device::Cpu,
                    ..qwen2_all_args()
                },
                "path rejected: path_escapes_root",
            ),
            (
                TrainArgs {
                    base_model_dir: Some("bm-link".into()),
                    batch_size: None,
                    device: Device::Cpu,
                    ..qwen2_all_args()
                },
                "path rejected: path_escapes_root",
            ),
        ];
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        for (args, message) in cases {
            let e = run_all_with(
                &args,
                SearchBudget::default(),
                &cwd,
                job_must_not_run,
                &clock,
            )
            .expect_err("rejected");
            let (code, got) = train_error_pair(&e);
            assert_eq!(code, ExitCode::InvalidInput, "{message}");
            assert!(
                got.starts_with(message.split(':').next().unwrap_or("")),
                "{got}"
            );
            assert!(!cwd.join("proj/candidates").exists(), "{message}");
        }
        // 1 バイトの改変は sha256 不一致（ファイル名・パスを message に出さない）。
        let weights = cwd.join(BASE_MODEL_DIR).join("model.safetensors");
        let mut bytes = std::fs::read(&weights).expect("read");
        if let Some(last) = bytes.last_mut() {
            *last = 1;
        }
        std::fs::write(&weights, bytes).expect("write");
        let e = run_all_with(
            &qwen2_all_args(),
            SearchBudget::default(),
            &cwd,
            job_must_not_run,
            &clock,
        )
        .expect_err("sha256 mismatch");
        assert_eq!(
            train_error_pair(&e),
            (ExitCode::InvalidInput, "base model file sha256 mismatch")
        );
        assert!(!cwd.join("proj/candidates").exists());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-41・REQ-40・#628: `qwen2_lora` の学習リクエストの `config` に、定義の `base_model` と照合済みの場所
    /// （正準化した絶対パス）が入り、`request_matches_candidate` は場所だけを例外にする（証拠種別: テストハーネス）。
    #[test]
    fn req41_issue628_request_carries_base_model_and_matches_only_by_identity() {
        let cwd = inspected_workdir("bm-request");
        let seen: Rc<std::cell::RefCell<Vec<TrainRequest>>> = Rc::default();
        let captured = Rc::clone(&seen);
        let make_job = move || -> Result<Box<JobFn<'static>>, ErrorReport> {
            Ok(Box::new(
                move |request: &TrainRequest, _: ConfinedPackage| {
                    captured.borrow_mut().push(request.clone());
                    if request.kind() == "c1" {
                        return Ok(fake_c1_success(request));
                    }
                    let stdout = br#"{"status":"error","code":"training_diverged","message":"x"}"#;
                    Ok(TrainOutcome::from_worker_stdout(stdout, request).expect("failure"))
                },
            ))
        };
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        run_all_with(
            &qwen2_all_args(),
            SearchBudget::default(),
            &cwd,
            make_job,
            &clock,
        )
        .expect("train --all");
        let requests = seen.borrow();
        let qwen = requests
            .iter()
            .find(|r| r.kind() == "qwen2_lora")
            .expect("qwen2_lora ran");
        let dir = std::fs::canonicalize(cwd.join(BASE_MODEL_DIR)).expect("canonical");
        let config = qwen.config();
        assert_eq!(
            config.get("base_model_dir").and_then(|v| v.as_str()),
            dir.to_str()
        );
        assert_eq!(
            config.get("base_model_name").and_then(|v| v.as_str()),
            Some("tiny")
        );
        assert_eq!(
            config
                .get("base_model_sha256")
                .and_then(|v| v.as_object())
                .map(|m| m.keys().cloned().collect::<Vec<_>>()),
            Some(vec![
                "config.json".to_string(),
                "model.safetensors".to_string(),
                "tokenizer.json".to_string()
            ])
        );
        assert!(config.get("base_model_license").is_none());
        // c1・c3 には何も足さない。
        for r in requests.iter().filter(|r| r.kind() != "qwen2_lora") {
            assert!(
                r.config().keys().all(|k| !k.starts_with("base_model")),
                "{}",
                r.kind()
            );
        }

        // 期待値（後工程と同じ組み方）に対し、場所だけ違う request は一致、同一性が違う request は不一致。
        let project = Project::open(&cwd, Path::new("proj")).expect("project");
        let definition = project.load_definition().expect("definition");
        let records = project.load_records(&definition).expect("records");
        let (split, seed) = verified_split(&project, &records).expect("split");
        let params = resolve_candidates(
            &project,
            &definition,
            2,
            seed,
            &qwen2_all_args().kinds,
            Device::Cpu,
        )
        .expect("candidates")
        .swap_remove(2)
        .params;
        let mut moved = params.clone();
        moved
            .config
            .insert("base_model_dir".to_string(), "/elsewhere/bm".into());
        let moved = build_train_request(moved, &records, &split).expect("request");
        assert!(request_matches_candidate(
            &moved, &params, None, &records, &split
        ));
        let mut tampered = params.clone();
        tampered
            .config
            .insert("base_model_name".to_string(), "other".into());
        let tampered = build_train_request(tampered, &records, &split).expect("request");
        assert!(!request_matches_candidate(
            &tampered, &params, None, &records, &split
        ));
        // 場所の例外は qwen2_lora に限る（c1 の request に base_model_dir が混ざれば不一致）。
        let c1 = resolve_candidates(&project, &definition, 0, seed, &[], Device::Cpu)
            .expect("candidates")
            .swap_remove(0)
            .params;
        let mut c1_with_dir = c1.clone();
        c1_with_dir
            .config
            .insert("base_model_dir".to_string(), "/x".into());
        let c1_with_dir = build_train_request(c1_with_dir, &records, &split).expect("request");
        assert!(!request_matches_candidate(
            &c1_with_dir,
            &c1,
            None,
            &records,
            &split
        ));
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// 実行時に見えた `(request, train_batch_size.txt の内容)` の列。
    type SeenRequests = Vec<(TrainRequest, Option<String>)>;

    /// `--batch-size` 付き（なし）の `train --all --kind qwen2_lora` を偽の実行器で走らせ、qwen2_lora の実行時に
    /// 見えた `(request, 実行中の train_batch_size.txt)` を返す（c1 は成功、qwen2_lora は失敗扱い）。
    fn run_qwen2_with_batch(case: &str, batch_size: Option<u32>) -> (PathBuf, SeenRequests) {
        let cwd = inspected_workdir(case);
        let seen: Rc<std::cell::RefCell<SeenRequests>> = Rc::default();
        let captured = Rc::clone(&seen);
        let candidates_dir = cwd.join("proj/candidates");
        let make_job = move || -> Result<Box<JobFn<'static>>, ErrorReport> {
            Ok(Box::new(
                move |request: &TrainRequest, _: ConfinedPackage| {
                    let n = if request.kind() == "qwen2_lora" { 2 } else { 0 };
                    let record = std::fs::read_to_string(
                        candidates_dir.join(format!("{n}/train_batch_size.txt")),
                    )
                    .ok();
                    captured.borrow_mut().push((request.clone(), record));
                    if request.kind() == "c1" {
                        return Ok(fake_c1_success(request));
                    }
                    let stdout = br#"{"status":"error","code":"training_diverged","message":"x"}"#;
                    Ok(TrainOutcome::from_worker_stdout(stdout, request).expect("failure"))
                },
            ))
        };
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        let args = TrainArgs {
            batch_size,
            ..qwen2_all_args()
        };
        run_all_with(&args, SearchBudget::default(), &cwd, make_job, &clock).expect("train --all");
        let seen = seen.borrow().clone();
        (cwd, seen)
    }

    /// REQ-41・REQ-39・REQ-27・#689: `--batch-size 2` は qwen2_lora の request の `config.batch_size` と
    /// `train_batch_size.txt` に入り（c1・c3 には入らない）、後工程と同じ期待値の組み方で一致する。記録を
    /// 書き換えた（別の値・記録なし）期待値は不一致になる（証拠種別: テストハーネス）。
    #[test]
    fn req41_issue689_batch_size_is_recorded_and_checked() {
        let (cwd, seen) = run_qwen2_with_batch("bs-2", Some(2));
        let qwen = seen
            .iter()
            .find(|(r, _)| r.kind() == "qwen2_lora")
            .expect("qwen2_lora ran");
        assert_eq!(qwen.0.config().get("batch_size"), Some(&2.into()));
        assert_eq!(qwen.1.as_deref(), Some("2"));
        let c1 = seen.iter().find(|(r, _)| r.kind() == "c1").expect("c1 ran");
        assert_eq!(c1.1, None);

        let project = Project::open(&cwd, Path::new("proj")).expect("project");
        let definition = project.load_definition().expect("definition");
        let records = project.load_records(&definition).expect("records");
        let (split, seed) = verified_split(&project, &records).expect("split");
        let params_with = |batch: Option<u32>| {
            let mut c = resolve_candidates(
                &project,
                &definition,
                2,
                seed,
                &qwen2_all_args().kinds,
                Device::Cpu,
            )
            .expect("candidates")
            .swap_remove(2);
            apply_batch_size(&mut c, batch);
            c.params
        };
        let matches = |batch: Option<u32>| {
            request_matches_candidate(
                &qwen.0,
                &params_with(batch),
                Some(qwen.0.time_limit_seconds()),
                &records,
                &split,
            )
        };
        assert!(matches(Some(2)));
        assert!(!matches(Some(4)));
        assert!(!matches(None));
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-41・REQ-33・#689: `--batch-size` なしでは qwen2_lora の request に `batch_size` が入らず
    /// （学習ワーカーの既定 4 に任せる）、`train_batch_size.txt` も作らない。記録が無い候補は期待値も
    /// 既定のまま一致する（#689 以前の候補との互換）。
    #[test]
    fn req41_issue689_without_batch_size_request_and_record_are_unchanged() {
        let (cwd, seen) = run_qwen2_with_batch("bs-none", None);
        let qwen = seen
            .iter()
            .find(|(r, _)| r.kind() == "qwen2_lora")
            .expect("qwen2_lora ran");
        assert_eq!(qwen.0.config().get("batch_size"), None);
        assert_eq!(qwen.1, None);
        let project = Project::open(&cwd, Path::new("proj")).expect("project");
        assert_eq!(recorded_batch_size(&project, 2), Ok(None));
        let definition = project.load_definition().expect("definition");
        let records = project.load_records(&definition).expect("records");
        let (split, seed) = verified_split(&project, &records).expect("split");
        let mut c = resolve_candidates(
            &project,
            &definition,
            2,
            seed,
            &qwen2_all_args().kinds,
            Device::Cpu,
        )
        .expect("candidates")
        .swap_remove(2);
        apply_batch_size(&mut c, recorded_batch_size(&project, 2).expect("record"));
        assert!(request_matches_candidate(
            &qwen.0,
            &c.params,
            Some(qwen.0.time_limit_seconds()),
            &records,
            &split
        ));
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-41・REQ-39・#689: qwen2_lora 以外の候補への `--batch-size`（単発の c1、`--kind qwen2_lora` の無い
    /// `--all`）は学習ワーカーの起動と候補ディレクトリの作成より前に `invalid_input`（64）で止まる。
    #[test]
    fn req41_issue689_batch_size_requires_qwen2_lora() {
        let cwd = inspected_workdir("bs-reject");
        let clock = FakeClock {
            now_ms: Rc::new(Cell::new(0)),
        };
        let single = TrainArgs {
            op: TrainOp::Run(TrainTarget::Candidate(0)),
            batch_size: Some(2),
            ..all_args()
        };
        let e = run(&single, 0, &cwd).expect_err("c1 with --batch-size");
        assert_eq!(
            train_error_pair(&e),
            (
                ExitCode::InvalidInput,
                "option --batch-size requires --kind qwen2_lora"
            )
        );
        let all = TrainArgs {
            batch_size: Some(2),
            ..all_args()
        };
        let e = run_all_with(
            &all,
            SearchBudget::default(),
            &cwd,
            || -> Result<Box<JobFn<'static>>, ErrorReport> { panic!("must not start jobs") },
            &clock,
        )
        .expect_err("--all without qwen2_lora");
        assert_eq!(
            train_error_pair(&e),
            (
                ExitCode::InvalidInput,
                "option --batch-size requires --kind qwen2_lora"
            )
        );
        assert!(!cwd.join("proj/candidates").exists());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-39・REQ-41・#689: `train_batch_size.txt` は正準形の `1..=64` だけ受理し、それ以外（先頭 0・符号・
    /// 改行・範囲外・空・サイズ超過）は `invalid_input`（64）で止まる。
    #[test]
    fn req39_issue689_recorded_batch_size_is_strict() {
        let cwd = inspected_workdir("bs-record");
        let project = Project::open(&cwd, Path::new("proj")).expect("project");
        let dir = cwd.join("proj/candidates/0");
        std::fs::create_dir_all(&dir).expect("mkdir");
        let file = dir.join("train_batch_size.txt");
        assert_eq!(recorded_batch_size(&project, 0), Ok(None));
        for (text, want) in [("1", 1), ("2", 2), ("64", 64)] {
            std::fs::write(&file, text).expect("write");
            assert_eq!(recorded_batch_size(&project, 0), Ok(Some(want)));
        }
        for bad in ["", "0", "65", "02", "+2", "2\n", "-1", "two"] {
            std::fs::write(&file, bad).expect("write");
            let e = recorded_batch_size(&project, 0).expect_err(bad);
            assert_eq!(e.code, ExitCode::InvalidInput, "{bad:?}");
        }
        // 8 バイトを超える記録は読み込み前の上限で 20（`train_device.txt` と同じ扱い）。
        std::fs::write(&file, "123456789").expect("write");
        let e = recorded_batch_size(&project, 0).expect_err("too large");
        assert_eq!(e.code, ExitCode::LimitExceeded);
        let _ = std::fs::remove_dir_all(&cwd);
    }

    fn train_error_pair(error: &TrainError) -> (ExitCode, &str) {
        match error {
            TrainError::Report(report) => error_pair(report),
            TrainError::Interrupted(report) => panic!("unexpected interrupted report: {report:?}"),
        }
    }
}

/// `train --status` とジョブ記録の配線（REQ-34・TASK-34.2・TASK-34.3・REQ-21・#485）。
///
/// 証拠の種別: テストハーネス。記録は学習ワーカー層の `JobRecorder` で直接作り、学習ワーカーは
/// 起動しない（GPU を使わない）。
#[cfg(all(test, unix))]
mod status_tests {
    use super::*;
    use fandhe_edge_train::job_record::{JobFailure, JobRecorder};
    use fandhe_edge_train::stage_files::train_status_json_line;

    use crate::args::TrainOp;

    /// `proj/` だけを持つ作業ディレクトリ（cwd。正準化済み）。
    fn workdir(case: &str) -> PathBuf {
        let dir = std::fs::canonicalize(std::env::temp_dir())
            .expect("temp dir")
            .join(format!("fandhe-train-status-{case}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("proj")).expect("mkdir");
        dir
    }

    /// `candidates/<index>/job/` を作って絶対パスを返す。
    fn job_dir(cwd: &Path, index: usize) -> PathBuf {
        let dir = cwd.join(format!("proj/candidates/{index}/job"));
        std::fs::create_dir_all(&dir).expect("job dir");
        dir
    }

    fn status_line(cwd: &Path, candidate: Option<usize>) -> Result<String, ErrorReport> {
        let args = TrainArgs {
            kinds: Vec::new(),
            base_model_dir: None,
            batch_size: None,
            device: Device::Cpu,
            project_dir: "proj".into(),
            op: TrainOp::Status(candidate),
            smoke: false,
            train_seed: None,
        };
        status(&args, candidate, cwd).map(|jobs| train_status_json_line(&jobs).expect("json"))
    }

    const NOT_INSPECTED: &str = r#"{"resumable":false,"action":"restart_from_scratch","reason_code":"resume_not_supported","out_dir_action":"not_inspected","message":"Resume is not supported. Restart the job from scratch; the state of out_dir was not inspected, so check it before reuse."}"#;

    /// REQ-34・REQ-21・TASK-34.3・#486: 壁時計の締め切りで止めたジョブ（`WallTimeout`。記録は `failed`＋
    /// `limit_exceeded`）は、終了コード 20・従来の message のまま、ジョブ状態とやり直し案内（`--status` と
    /// 同じ語彙）を添えて報告する。ジョブ記録を読めなければ従来の 2 キーへ倒す（終了コードは変えない）。
    #[test]
    fn req34_issue486_wall_timeout_is_reported_as_interrupted() {
        use fandhe_edge_train::job_record::classify_run_end;
        let cwd = workdir("walltimeout");
        let wall = || TrainProcessError::WallTimeout {
            limit_ms: 5,
            child_reaped: true,
        };
        let run: Result<TrainRunEnd, TrainProcessError> = Err(wall());
        let (state, failure) = classify_run_end(&run, 130);
        JobRecorder::begin(&job_dir(&cwd, 1), 100)
            .expect("begin")
            .finish(state, failure, 130)
            .expect("finish");
        let restart = guidance_for_run(&run).expect("guidance");
        let report = wall().to_error_report();
        let project = Project::open(&cwd, Path::new("proj")).expect("project");

        let TrainError::Interrupted(interrupted) = interrupted_error(
            report.clone(),
            1,
            candidate_job_status(&project, 1),
            restart,
        ) else {
            panic!("expected interrupted report");
        };
        assert_eq!(interrupted.exit_code(), ExitCode::LimitExceeded);
        assert_eq!(
            interrupted.to_json_line().expect("json"),
            format!(
                r#"{{"code":"limit_exceeded","message":"worker process exceeded wall timeout of 5 ms (child_reaped=true)","step":"train","candidate":1,"job":{{"state":"failed","crash_detected":false,"failure":{{"kind":"error","code":"limit_exceeded"}},"record_updated":false}},"restart":{NOT_INSPECTED}}}"#
            )
        );

        let TrainError::Report(plain) = interrupted_error(
            report.clone(),
            0,
            candidate_job_status(&project, 0),
            restart,
        ) else {
            panic!("expected plain report");
        };
        assert_eq!(plain, report);
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・#485 (a): 終端記録（`succeeded`・`failed`）をそのまま写し、記録のある候補だけを添字順に
    /// 並べる（記録の無い候補・添字の正準形でない名前は出さない）。`failed` にだけやり直し案内が付く。
    /// プロジェクトは定義・凍結記録を持たない（`--status` は凍結の検査をしない）。
    #[test]
    fn req34_status_reports_terminal_records_exactly() {
        let cwd = workdir("terminal");
        JobRecorder::begin(&job_dir(&cwd, 10), 100)
            .expect("begin")
            .finish(JobState::Succeeded, None, 120)
            .expect("finish");
        JobRecorder::begin(&job_dir(&cwd, 2), 100)
            .expect("begin")
            .finish(
                JobState::Failed,
                Some(JobFailure::Error {
                    code: ExitCode::Pending,
                }),
                130,
            )
            .expect("finish");
        job_dir(&cwd, 3);
        std::fs::create_dir_all(cwd.join("proj/candidates/07/job")).expect("non-canonical");
        assert_eq!(
            status_line(&cwd, None).expect("status"),
            format!(
                r#"{{"step":"train","status":"ok","jobs":[{{"candidate":2,"job":{{"state":"failed","crash_detected":false,"failure":{{"kind":"error","code":"pending"}},"record_updated":false}},"restart":{NOT_INSPECTED}}},{{"candidate":10,"job":{{"state":"succeeded","crash_detected":false,"failure":null,"record_updated":false}},"restart":null}}]}}"#
            )
        );
        assert_eq!(
            status_line(&cwd, Some(10)).expect("status"),
            r#"{"step":"train","status":"ok","jobs":[{"candidate":10,"job":{"state":"succeeded","crash_detected":false,"failure":null,"record_updated":false},"restart":null}]}"#
        );
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・#485 (b): 別スレッドが `JobRecorder::begin` で lock を保持している間は `running`
    /// （クラッシュと誤報しない）。保持者が `finish` すれば終端記録を返す。
    #[test]
    fn req34_status_reports_running_while_lock_is_held() {
        let cwd = workdir("running");
        let dir = job_dir(&cwd, 0);
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let owner = std::thread::spawn(move || {
            let recorder = JobRecorder::begin(&dir, 100).expect("begin");
            held_tx.send(()).expect("send");
            done_rx.recv().expect("recv");
            recorder
                .finish(JobState::Succeeded, None, 110)
                .expect("finish");
        });
        held_rx.recv().expect("held");
        assert_eq!(
            status_line(&cwd, Some(0)).expect("status"),
            r#"{"step":"train","status":"ok","jobs":[{"candidate":0,"job":{"state":"running","crash_detected":false,"failure":null,"record_updated":false},"restart":null}]}"#
        );
        done_tx.send(()).expect("done");
        owner.join().expect("owner");
        assert!(
            status_line(&cwd, Some(0))
                .expect("status")
                .contains(r#""state":"succeeded""#)
        );
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・#485 (c): `running` の記録が残り lock の保持者がいない（所有プロセスが落ちた）と、
    /// `failed`＋`owner_lost` を書き戻して `record_updated:true`、2 回目は同じ記録を `false` で返す。
    #[test]
    fn req34_status_detects_owner_lost_once() {
        let cwd = workdir("ownerlost");
        // `finish` せずに drop すると lock だけが解放され、記録は `running` のまま残る。
        drop(JobRecorder::begin(&job_dir(&cwd, 1), 100).expect("begin"));
        let crashed = |updated: bool| {
            let line = status_line(&cwd, None).expect("status");
            let (head, tail) = line
                .split_once(r#""detected_at_unix":"#)
                .expect("detected_at_unix");
            assert_eq!(
                head,
                r#"{"step":"train","status":"ok","jobs":[{"candidate":1,"job":{"state":"failed","crash_detected":true,"failure":{"kind":"crashed","cause":"owner_lost","signal":null,"#
            );
            let (time, rest) = tail.split_once('}').expect("time");
            assert!(time.parse::<u64>().is_ok_and(|t| t >= 100), "{time}");
            assert_eq!(
                rest,
                format!(r#","record_updated":{updated}}},"restart":{NOT_INSPECTED}}}]}}"#)
            );
        };
        crashed(true);
        crashed(false);
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・REQ-21・#485 (d): `--candidate N` に記録が無ければ `invalid_input`・`job record not found`
    /// （候補ディレクトリが無い・`job/` に記録が無いのどちらも）。省略時に記録が無ければ `jobs:[]`。
    #[test]
    fn req34_status_without_record_is_invalid_input() {
        let cwd = workdir("missing");
        assert_eq!(
            status_line(&cwd, None).expect("status"),
            r#"{"step":"train","status":"ok","jobs":[]}"#
        );
        let missing = status_line(&cwd, Some(0)).expect_err("no candidate dir");
        assert_eq!(
            (missing.code, missing.message.as_str()),
            (ExitCode::InvalidInput, "job record not found")
        );
        job_dir(&cwd, 0);
        let empty = status_line(&cwd, Some(0)).expect_err("no record");
        assert_eq!(
            (empty.code, empty.message.as_str()),
            (ExitCode::InvalidInput, "job record not found")
        );
        assert_eq!(
            status_line(&cwd, None).expect("status"),
            r#"{"step":"train","status":"ok","jobs":[]}"#
        );
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・REQ-39・#485: 壊れた記録は `invalid_input`・固定 message、`job/` が symlink なら経路の
    /// 拒否（`invalid_input`）でリンク先を読まない。
    #[test]
    fn req34_status_rejects_malformed_record_and_symlinked_job_dir() {
        let cwd = workdir("malformed");
        let dir = job_dir(&cwd, 0);
        std::fs::write(dir.join("job.json"), b"{").expect("job.json");
        let malformed = status_line(&cwd, Some(0)).expect_err("malformed");
        assert_eq!(
            (malformed.code, malformed.message.as_str()),
            (ExitCode::InvalidInput, "job record is malformed")
        );
        std::fs::create_dir_all(cwd.join("proj/candidates/1")).expect("mkdir");
        std::os::unix::fs::symlink(&dir, cwd.join("proj/candidates/1/job")).expect("symlink");
        let escaped = status_line(&cwd, Some(1)).expect_err("symlink");
        assert_eq!(escaped.code, ExitCode::InvalidInput, "{}", escaped.message);
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// 候補 `index` に `state`（`failed` は `runtime_error`）の終端記録を作る。
    fn finished(cwd: &Path, index: usize, state: JobState) {
        let failure = (state == JobState::Failed).then_some(JobFailure::Error {
            code: ExitCode::RuntimeError,
        });
        JobRecorder::begin(&job_dir(cwd, index), 100)
            .expect("begin")
            .finish(state, failure, 110)
            .expect("finish");
    }

    fn discard(cwd: &Path, index: usize) -> Result<(), ErrorReport> {
        let project = Project::open(cwd, Path::new("proj")).expect("project");
        discard_failed_candidate(&project, index)
    }

    fn pair(report: &ErrorReport) -> (ExitCode, &str) {
        (report.code, report.message.as_str())
    }

    /// REQ-34・#485: `failed` の記録でも `result.json` があれば消さず 64、記録の無い既存ディレクトリも
    /// 64（何が残っているか分からないため消さない）。どちらも中身に触れない。
    #[test]
    fn req34_restart_refuses_result_or_missing_record() {
        let cwd = workdir("refuse");
        finished(&cwd, 0, JobState::Failed);
        std::fs::write(cwd.join("proj/candidates/0/result.json"), b"{}").expect("result");
        assert_eq!(
            pair(&discard(&cwd, 0).expect_err("result.json")),
            (ExitCode::InvalidInput, "candidate directory already exists")
        );
        assert!(cwd.join("proj/candidates/0/job/job.json").is_file());

        std::fs::create_dir_all(cwd.join("proj/candidates/1/model-c3")).expect("no record");
        assert_eq!(
            pair(&discard(&cwd, 1).expect_err("no record")),
            (ExitCode::InvalidInput, "candidate directory already exists")
        );
        assert!(cwd.join("proj/candidates/1/model-c3").is_dir());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・#485: `cancelled` で終わった候補はやり直しで丸ごと消える（`failed` と同じ）。
    #[test]
    fn req34_restart_discards_cancelled_candidate() {
        let cwd = workdir("cancelled");
        finished(&cwd, 0, JobState::Cancelled);
        assert!(
            status_line(&cwd, Some(0))
                .expect("status")
                .contains(r#""state":"cancelled""#)
        );
        discard(&cwd, 0).expect("discard");
        assert!(!cwd.join("proj/candidates/0").exists());
        assert!(cwd.join("proj/candidates").is_dir());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・REQ-39・#485: やり直しの削除は候補内の symlink（プロジェクトの外を指す）を辿らず、リンク
    /// 自身だけを消す。
    #[test]
    fn req39_restart_does_not_follow_symlink_out_of_project() {
        let cwd = workdir("symlinkout");
        let outside = cwd.join("outside");
        std::fs::create_dir_all(&outside).expect("outside");
        std::fs::write(outside.join("keep.txt"), b"keep").expect("keep");
        finished(&cwd, 0, JobState::Failed);
        std::os::unix::fs::symlink(&outside, cwd.join("proj/candidates/0/link")).expect("link");
        discard(&cwd, 0).expect("discard");
        assert!(!cwd.join("proj/candidates/0").exists());
        assert_eq!(
            std::fs::read(outside.join("keep.txt")).expect("kept"),
            b"keep"
        );
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-39・#485: 保持した候補ディレクトリの名前が別の実体へ差し替えられていれば、何も消さず
    /// `runtime_error`（70）。
    #[test]
    fn req39_restart_removal_checks_identity_before_clearing() {
        let cwd = workdir("identity");
        finished(&cwd, 0, JobState::Failed);
        let project = Project::open(&cwd, Path::new("proj")).expect("project");
        let held = project.track_existing_dir(candidate_rel(0)).expect("track");
        let proj = cwd.join("proj/candidates");
        std::fs::rename(proj.join("0"), proj.join("0.old")).expect("rename");
        std::fs::create_dir(proj.join("0")).expect("replacement");
        std::fs::write(proj.join("0/other.txt"), b"other").expect("other");
        assert_eq!(
            pair(
                &project
                    .remove_tracked_dir_if_unchanged(&held)
                    .expect_err("replaced")
            ),
            (
                ExitCode::RuntimeError,
                "candidate directory could not be cleaned up"
            )
        );
        assert!(proj.join("0/other.txt").is_file());
        assert!(proj.join("0.old/job/job.json").is_file());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・REQ-39・#485: `candidates/<N>` が symlink・通常ファイルなら一覧から除外し（リンク先の記録を
    /// 読まない）、`--candidate N` で指定すると経路の拒否（`invalid_input`）。
    #[test]
    fn req39_status_excludes_symlinked_and_file_candidates() {
        let cwd = workdir("candlink");
        finished(&cwd, 2, JobState::Succeeded);
        let candidates = cwd.join("proj/candidates");
        std::os::unix::fs::symlink(candidates.join("2"), candidates.join("5")).expect("symlink");
        std::fs::write(candidates.join("6"), b"file").expect("file");
        let line = status_line(&cwd, None).expect("status");
        assert!(line.contains(r#""candidate":2,"#), "{line}");
        assert!(!line.contains(r#""candidate":5,"#), "{line}");
        assert!(!line.contains(r#""candidate":6,"#), "{line}");
        for index in [5, 6] {
            let rejected = status_line(&cwd, Some(index)).expect_err("rejected");
            assert_eq!(
                rejected.code,
                ExitCode::InvalidInput,
                "{}",
                rejected.message
            );
        }
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-39・#485: `candidates/` 直下が列挙上限（1024 件）を超えると `limit_exceeded`（20）。
    #[test]
    fn req39_status_listing_limit_is_limit_exceeded() {
        let cwd = workdir("listlimit");
        let candidates = cwd.join("proj/candidates");
        std::fs::create_dir_all(&candidates).expect("candidates");
        for i in 0..=MAX_STATUS_CANDIDATES {
            std::fs::write(candidates.join(format!("x{i}")), b"").expect("entry");
        }
        assert_eq!(
            pair(&status_line(&cwd, None).expect_err("too many")),
            (ExitCode::LimitExceeded, "too many candidate directories")
        );
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・REQ-21・#485: 非終端の記録なのに `job.lock` が無い（生存を否定できない）と `runtime_error`
    /// （70）。一覧でもその候補を除外せず全体を失敗させる（保守側）。
    #[test]
    fn req34_status_lock_missing_is_runtime_error() {
        let cwd = workdir("lockmissing");
        finished(&cwd, 0, JobState::Succeeded);
        let dir = job_dir(&cwd, 1);
        drop(JobRecorder::begin(&dir, 100).expect("begin"));
        std::fs::remove_file(dir.join("job.lock")).expect("remove lock");
        let expected = (
            ExitCode::RuntimeError,
            "job lock file is missing for a non-terminal job record",
        );
        assert_eq!(
            pair(&status_line(&cwd, Some(1)).expect_err("single")),
            expected
        );
        assert_eq!(pair(&status_line(&cwd, None).expect_err("list")), expected);
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// プロジェクトの外に、候補ディレクトリと同じ形（`job/job.json`・`job/job.lock`。`running` で所有者なし）
    /// を作り、`job.json` のバイト列を返す。差し替え先として使う。
    fn outside_candidate(cwd: &Path) -> (PathBuf, Vec<u8>) {
        let outside = cwd.join("outside");
        let job = outside.join("job");
        std::fs::create_dir_all(&job).expect("outside job");
        drop(JobRecorder::begin(&job, 100).expect("begin outside"));
        let bytes = std::fs::read(job.join("job.json")).expect("outside job.json");
        (outside, bytes)
    }

    /// ルート外の `job/` が読み書きされていない（`job.json` が不変・`job.check.lock`・一時ファイルが無い）。
    fn assert_outside_untouched(outside: &Path, bytes: &[u8]) {
        let job = outside.join("job");
        assert_eq!(
            std::fs::read(job.join("job.json")).expect("job.json"),
            bytes
        );
        assert!(!job.join("job.check.lock").exists());
        assert!(!job.join("job.json.tmp").exists());
        let mut names: Vec<String> = std::fs::read_dir(&job)
            .expect("list")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, vec!["job.json", "job.lock"]);
    }

    /// `proj/candidates/0` を `0.moved` へ移し、ルート外を指す symlink に差し替える。
    fn swap_candidate_to(cwd: &Path, outside: &Path) {
        let candidates = cwd.join("proj/candidates");
        std::fs::rename(candidates.join("0"), candidates.join("0.moved")).expect("move");
        std::os::unix::fs::symlink(outside, candidates.join("0")).expect("symlink");
    }

    /// 保持 fd で開いた `candidates/0/job` の [`ConfinedJobDir`]。
    fn held_job_dir(cwd: &Path) -> ConfinedJobDir {
        let project = Project::open(cwd, Path::new("proj")).expect("project");
        ConfinedJobDir(Arc::new(
            project
                .open_subdir(candidate_rel(0).join(JOB_DIR))
                .expect("job dir"),
        ))
    }

    /// REQ-39・REQ-34・#510: `--status` の状態確認は、検証（`job/` を保持 fd で開く）後に親の
    /// `candidates/<N>` をルート外への symlink に差し替えられても、ルート外の `job.json` を読まず・書き戻さず・
    /// `job.check.lock` を作らない（差し替えを検出して拒否する）。
    #[test]
    fn req39_status_after_swap_does_not_touch_outside() {
        let cwd = workdir("swapstatus");
        drop(JobRecorder::begin(&job_dir(&cwd, 0), 100).expect("begin"));
        let (outside, bytes) = outside_candidate(&cwd);
        let held = held_job_dir(&cwd);
        swap_candidate_to(&cwd, &outside);
        let error = read_job_status_in(&held, unix_now()).expect_err("swapped");
        assert_eq!(error, JobRecordError::InvalidJobDir);
        assert_outside_untouched(&outside, &bytes);
        // パスから辿り直す `--status` も、symlink の候補は除外・拒否する。
        assert_eq!(
            status_line(&cwd, None).expect("status"),
            r#"{"step":"train","status":"ok","jobs":[]}"#
        );
        assert_eq!(
            status_line(&cwd, Some(0)).expect_err("symlink").code,
            ExitCode::InvalidInput
        );
        assert_outside_untouched(&outside, &bytes);
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-39・REQ-34・#510: やり直し判定は、候補ディレクトリを保持した後に名前をルート外への symlink に
    /// 差し替えられても、ルート外を読まず・書かず・消さない（判定・削除とも拒否する）。
    #[test]
    fn req39_restart_after_swap_does_not_touch_outside() {
        let cwd = workdir("swaprestart");
        finished(&cwd, 0, JobState::Failed);
        let (outside, bytes) = outside_candidate(&cwd);
        let project = Project::open(&cwd, Path::new("proj")).expect("project");
        let held = project.track_existing_dir(candidate_rel(0)).expect("track");
        swap_candidate_to(&cwd, &outside);
        assert!(ensure_restartable(&held).is_err());
        assert_eq!(
            pair(
                &project
                    .remove_tracked_dir_if_unchanged(&held)
                    .expect_err("swapped")
            ),
            (
                ExitCode::RuntimeError,
                "candidate directory could not be cleaned up"
            )
        );
        assert_outside_untouched(&outside, &bytes);
        assert!(cwd.join("proj/candidates/0.moved/job/job.json").is_file());
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-39・REQ-34・#510: 学習時の記録（`begin`・`finish`）は、`job/` を保持 fd で開いた後に親を
    /// ルート外への symlink に差し替えられても、ルート外に `job.json`・`job.lock` 等を作らない。差し替えの
    /// 前に始めたジョブの `finish` も、ルート外へは書かない。
    #[test]
    fn req39_begin_and_finish_after_swap_do_not_touch_outside() {
        let cwd = workdir("swapbegin");
        job_dir(&cwd, 0);
        let outside = cwd.join("outside");
        std::fs::create_dir_all(outside.join("job")).expect("outside job");
        let held = held_job_dir(&cwd);
        swap_candidate_to(&cwd, &outside);
        assert_eq!(
            JobRecorder::begin_in(Box::new(held), 100).expect_err("swapped"),
            JobRecordError::InvalidJobDir
        );
        let entries = |dir: &Path| std::fs::read_dir(dir).expect("list").count();
        assert_eq!(entries(&outside.join("job")), 0);

        // 差し替えの前に始めたジョブ。
        let cwd2 = workdir("swapfinish");
        job_dir(&cwd2, 0);
        let outside2 = cwd2.join("outside");
        std::fs::create_dir_all(outside2.join("job")).expect("outside job");
        let recorder = JobRecorder::begin_in(Box::new(held_job_dir(&cwd2)), 100).expect("begin");
        swap_candidate_to(&cwd2, &outside2);
        assert_eq!(
            recorder
                .finish(JobState::Succeeded, None, 110)
                .expect_err("swapped"),
            JobRecordError::InvalidJobDir
        );
        assert_eq!(entries(&outside2.join("job")), 0);
        let moved = std::fs::read_to_string(cwd2.join("proj/candidates/0.moved/job/job.json"))
            .expect("job.json");
        assert!(moved.contains(r#""state":"running""#), "{moved}");
        let _ = std::fs::remove_dir_all(&cwd);
        let _ = std::fs::remove_dir_all(&cwd2);
    }

    /// 保持 fd で開いた `candidates/0/job`（監視スレッドに渡すもの）。
    fn held_package(cwd: &Path) -> ConfinedPackage {
        Project::open(cwd, Path::new("proj"))
            .expect("project")
            .open_subdir(candidate_rel(0).join(JOB_DIR))
            .expect("job dir")
    }

    /// `watch_cancel_request` を、停止の送り手を `stop_now` なら drop した状態で 1 回走らせ、戻り値と
    /// ジョブの状態を返す（停止させない場合は要求が無いと戻らない）。
    fn watch_once(cwd: &Path, stop_now: bool) -> (bool, JobState) {
        let job = TrainJob::new();
        let handle = job.handle();
        let (stop, stopped) = std::sync::mpsc::channel::<()>();
        let _keep = (!stop_now).then_some(stop);
        let detected = watch_cancel_request(&held_package(cwd), &handle, &stopped);
        (detected, handle.state())
    }

    /// REQ-34・#484: 要求が無ければ、停止（送り手の drop）で要求を待たずに `false` で戻り、キャンセルしない。
    #[test]
    fn req34_issue484_watcher_returns_on_stop_without_cancelling() {
        let cwd = workdir("watchstop");
        job_dir(&cwd, 0);
        assert_eq!(watch_once(&cwd, true), (false, JobState::Queued));
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・#484: 監視が待っている間（ジョブの終了直前）に置かれた要求も、停止時の最終確認で `true` を返す
    /// （`--all` の探索中断の判定へ渡す）。
    #[test]
    fn req34_issue484_watcher_reports_request_placed_before_stop() {
        let cwd = workdir("watchlate");
        let dir = job_dir(&cwd, 0);
        let job = TrainJob::new();
        let handle = job.handle();
        let (stop, stopped) = std::sync::mpsc::channel::<()>();
        let package = held_package(&cwd);
        let detected = std::thread::scope(|scope| {
            let watcher = scope.spawn(move || watch_cancel_request(&package, &handle, &stopped));
            // 最初の確認（要求なし）の後、待っている間に要求を置いてから停止する。
            std::thread::sleep(CANCEL_POLL_INTERVAL / 5);
            std::fs::write(dir.join(CANCEL_REQUEST_FILE), b"").expect("request");
            drop(stop);
            watcher.join().expect("join")
        });
        assert!(detected);
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-34・REQ-39・#484: 要求（空の通常ファイル）があればキャンセルを立てて `true`。symlink（宛先なし）と、
    /// 開けない要求（`EACCES`。`NotFound` 以外の失敗）もキャンセル側へ倒す（fail-closed）。
    #[test]
    fn req34_issue484_watcher_cancels_on_request_symlink_and_eacces() {
        use std::os::unix::fs::PermissionsExt;
        let cwd = workdir("watchcancel");
        let dir = job_dir(&cwd, 0);
        let request = dir.join(CANCEL_REQUEST_FILE);

        std::fs::write(&request, b"").expect("request");
        assert_eq!(watch_once(&cwd, false), (true, JobState::Cancelled));
        std::fs::remove_file(&request).expect("rm");

        std::os::unix::fs::symlink(cwd.join("nowhere"), &request).expect("symlink");
        assert_eq!(watch_once(&cwd, false), (true, JobState::Cancelled));
        std::fs::remove_file(&request).expect("rm");

        std::fs::write(&request, b"").expect("request");
        std::fs::set_permissions(&request, std::fs::Permissions::from_mode(0o000)).expect("chmod");
        assert_eq!(watch_once(&cwd, false), (true, JobState::Cancelled));
        let _ = std::fs::remove_dir_all(&cwd);
    }

    fn cancel_line(cwd: &Path, candidate: Option<usize>) -> Result<String, ErrorReport> {
        let args = TrainArgs {
            kinds: Vec::new(),
            base_model_dir: None,
            batch_size: None,
            device: Device::Cpu,
            project_dir: "proj".into(),
            op: TrainOp::Cancel(candidate),
            smoke: false,
            train_seed: None,
        };
        cancel(&args, candidate, cwd).map(|entries| {
            fandhe_edge_train::stage_files::train_cancel_json_line(&entries).expect("json")
        })
    }

    /// REQ-34・REQ-39・#484: 一覧の `--cancel` は先に全候補の状態を読む。途中の候補（1）の記録が壊れていれば、
    /// 実行中の候補（0）にも要求を置かずにエラーを返す（置いた要求を報告から落とさない。fail-closed）。
    #[test]
    fn req34_issue484_cancel_list_is_fail_closed() {
        let cwd = workdir("cancelfailclosed");
        let recorder = JobRecorder::begin(&job_dir(&cwd, 0), 100).expect("begin");
        std::fs::write(job_dir(&cwd, 1).join("job.json"), b"not json").expect("broken");
        let error = cancel_line(&cwd, None).expect_err("broken record");
        assert_eq!(error.code, ExitCode::InvalidInput);
        assert!(
            !cwd.join("proj/candidates/0/job")
                .join(CANCEL_REQUEST_FILE)
                .exists()
        );
        // 壊れた記録を除けば、実行中の候補にだけ要求を置く。
        std::fs::remove_dir_all(cwd.join("proj/candidates/1")).expect("rm");
        assert_eq!(
            cancel_line(&cwd, None).expect("cancel"),
            r#"{"step":"train","status":"ok","cancellations":[{"candidate":0,"cancel":"requested"}]}"#
        );
        drop(recorder);
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// REQ-39・REQ-34・#484: `cancel.request` が symlink なら辿らず（宛先を作らない）`already_cancelling`。
    #[test]
    fn req39_issue484_cancel_request_symlink_is_already_cancelling() {
        let cwd = workdir("cancelsymlink");
        let dir = job_dir(&cwd, 0);
        let recorder = JobRecorder::begin(&dir, 100).expect("begin");
        let target = cwd.join("outside-target");
        std::os::unix::fs::symlink(&target, dir.join(CANCEL_REQUEST_FILE)).expect("symlink");
        assert_eq!(
            cancel_line(&cwd, None).expect("cancel"),
            r#"{"step":"train","status":"ok","cancellations":[{"candidate":0,"cancel":"already_cancelling"}]}"#
        );
        assert!(
            std::fs::symlink_metadata(&target).is_err(),
            "target must not be created"
        );
        drop(recorder);
        let _ = std::fs::remove_dir_all(&cwd);
    }
}
