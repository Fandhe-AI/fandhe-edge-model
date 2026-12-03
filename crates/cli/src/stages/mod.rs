//! 7 工程（`register → inspect → train → evaluate → select → package → infer`）から下位層
//! （core・data・train・eval・runtime・guard）への接続（REQ-33・TASK-33.1-2・#136）。
//!
//! # 呼び出し文脈
//!
//! `main.rs` が引数解析（[`crate::args::parse`]）に成功した後、[`run`] を 1 回呼ぶ。各工程は
//! 業務ロジックを持たず、下位層の関数を呼んで結果を JSON 1 つ（`infer --input-file` のみ
//! 1 行 1 JSON。REQ-33）へ写す薄い配線に留める。工程間の受け渡しは `--project-dir` 配下の
//! ファイルで行う（規約は [`crate::project`]）。
//!
//! # 完走の範囲（実装済みを装わない）
//!
//! - `register`・`inspect`・`train`・`select`・`package`・`infer` は下位層へ接続済み。`train --all` は
//!   探索予算内で既定候補の全件を学習し、`search_record.json` を残す（#482・#483。[`train`] 参照）。
//!   学習ジョブは `candidates/<N>/job/` に記録し、`train --status` がクラッシュを検出して報告する（#485）。
//!   ジョブの開始後に終わった `train` の失敗は、ジョブ状態とやり直し案内つきの JSON で返す（#486）。
//!   `train --cancel` は実行中のジョブへキャンセル要求を置いて即座に戻る（#484）
//! - `evaluate` は評価データ未定義なら `skipped`（exit 0）。評価データありなら評価器へ接続し、
//!   凍結データへ 1 回だけ適用して正解率・Macro-F1 を返し、評価完了の記録を残す（#314）。
//!   `package` はその記録を確認する。定義に `baseline_comparison` があれば majority との McNemar 比較を記録へ残す（#339）。診断（REQ-29）は `evaluate` の `diagnostics` で接続済み（#492）
//!   （[`evaluate`] 参照。Wilson 区間は `package` の合否照合で使う）
//! - `package` は容量（REQ-30）を計測して `limits.max_package_bytes` が設定されているときだけ照合し（無ければ照合しない。目安 40MB の超過は警告のみ。#406）、
//!   `limits.max_infer_p95_us` があれば `train` 分割の入力で推論待ち時間 p95 を計測して照合する
//!   （REQ-31。超過は公開せず exit 20。#338）。定義ファイルの省略可能な合否基準
//!   `acceptance.min_accuracy_bp` を評価記録の正解率と Wilson 95% 区間で照合して
//!   pass（exit 0）・fail（exit 10）・undeterminable（exit 12）を返す（#328）。基準が無ければ
//!   `judgment:null`・`acceptance_defined:false`（`pass` を出さない）。容量内訳・p95 値は stdout の JSON 末尾へ載せる（#340）
//! - `infer --out` は結果行をファイルへ書き、stdout に要約 JSON を出す（#459。契約は [`infer`] 参照）
//!
//! # 未検証の項目（「検証済み」ではない）
//!
//! 外部台帳による sha256 完全性（#168・TASK-39.3-2）は未検証（未実装）、読み込み上限の正式値（#172・TASK-39.5-3）は暫定値のまま。
//! 版管理台帳による前版への復帰（#174・TASK-39.6-1）は実装済みで、`infer` の `--version-ledger` 指定時だけ照合する。

use std::io::{self, Write};
use std::path::Path;

use fandhe_edge_core::exitcode::{ErrorReport, ExitCode};
use fandhe_edge_core::stage_report::{
    InspectStageReport, RegisterReport, SelectReport, TrainAllReport, TrainReport,
};

use fandhe_edge_train::stage_files::{
    TrainCancelEntry, TrainStatusEntry, train_cancel_json_line, train_status_json_line,
};

use crate::args::{Command, TrainOp, TrainTarget};
use crate::error_report::emit_error_report;
use crate::output::write_stage_line;
use crate::stage_output::{emit_evaluate_skipped, emit_package_outcome};
use train::TrainError;

pub(crate) mod baseline;
pub mod candidate_artifact;
mod diagnostics;
pub mod evaluate;
pub mod infer;
pub mod inspect;
mod ledger;
pub mod package;
mod previous_comparison;
pub mod register;
mod reproducibility;
pub mod select;
pub mod train;

/// `infer` 以外の工程が成功したときの結果（stdout の JSON 1 つへ写す）。
enum Done {
    Register(RegisterReport),
    Inspect(InspectStageReport),
    Train(TrainReport),
    TrainAll(TrainAllReport),
    TrainStatus(Vec<TrainStatusEntry>),
    TrainCancel(Vec<TrainCancelEntry>),
    Evaluate(evaluate::EvaluateOutcome),
    Select(SelectReport),
    Package(package::PackageRunResult),
}

/// `command` を実行し、結果（または `ErrorReport`）を `out` へ書いて終了コードを返す。
///
/// `cwd` は経路の閉じ込めの基準ディレクトリ（`--definition`・`--project-dir`・`--package`・
/// `--input-file` は cwd 配下に限る。REQ-39）。
///
/// # Errors
/// `out` への書き込み失敗（呼び出し側は exit 70 に写し、追加の出力をしない）。
pub fn run<W: Write>(out: &mut W, command: &Command, cwd: &Path) -> io::Result<ExitCode> {
    let result: Result<Done, ErrorReport> = match command {
        Command::Register(args) => register::run(args, cwd).map(Done::Register),
        Command::Inspect(args) => inspect::run(args, cwd).map(Done::Inspect),
        Command::Train(args) => {
            let trained = match args.op {
                TrainOp::Run(TrainTarget::Candidate(index)) => {
                    train::run(args, index, cwd).map(Done::Train)
                }
                TrainOp::Run(TrainTarget::All { budget }) => {
                    train::run_all(args, budget, cwd).map(Done::TrainAll)
                }
                TrainOp::Status(candidate) => train::status(args, candidate, cwd)
                    .map(Done::TrainStatus)
                    .map_err(TrainError::Report),
                TrainOp::Cancel(candidate) => train::cancel(args, candidate, cwd)
                    .map(Done::TrainCancel)
                    .map_err(TrainError::Report),
            };
            match trained {
                Ok(done) => Ok(done),
                Err(TrainError::Report(report)) => Err(report),
                // 中断の報告は終了コードを従来の写像のまま返す（#486）。
                Err(TrainError::Interrupted(report)) => {
                    return write_stage_line(out, report.to_json_line())
                        .map(|_| report.exit_code());
                }
            }
        }
        Command::Evaluate(args) => evaluate::run(args, cwd).map(Done::Evaluate),
        Command::Select(args) => select::run(args, cwd).map(Done::Select),
        Command::Package(args) => package::run(args, cwd).map(Done::Package),
        Command::Infer(args) => return infer::run(out, args, cwd),
    };
    match result {
        Ok(Done::Register(r)) => write_stage_line(out, r.to_json_line()),
        Ok(Done::Inspect(r)) => write_stage_line(out, r.to_json_line()),
        Ok(Done::Train(r)) => write_stage_line(out, r.to_json_line()),
        Ok(Done::TrainAll(r)) => write_stage_line(out, r.to_json_line()),
        Ok(Done::TrainStatus(jobs)) => write_stage_line(out, train_status_json_line(&jobs)),
        Ok(Done::TrainCancel(entries)) => write_stage_line(out, train_cancel_json_line(&entries)),
        Ok(Done::Select(r)) => write_stage_line(out, r.to_json_line()),
        Ok(Done::Evaluate(evaluate::EvaluateOutcome::Skipped(r))) => emit_evaluate_skipped(out, &r),
        Ok(Done::Evaluate(evaluate::EvaluateOutcome::Completed(r))) => {
            write_stage_line(out, r.to_json_line())
        }
        Ok(Done::Package(r)) => {
            emit_package_outcome(out, &r.outcome, &r.metrics, r.version.as_ref())
        }
        Err(report) => emit_error_report(out, &report),
    }
}
