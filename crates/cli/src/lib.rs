//! 操作アダプター層の CLI（`fandhe-edge-cli`）ライブラリターゲット。
//!
//! PoC-16（`core-cli-vertical-slice`）と同様に lib/bin を分離し、業務ロジックを持たない薄いアダプター関数（出力配線等）をここに置いて
//! テストハーネスから直接呼べるようにする（`main.rs` の `[[bin]]` は `CARGO_BIN_EXE_fandhe-edge` としてしか結合テストから叩けないため）。
//!
//! - [`output`]: `JudgmentResult` / `ErrorReport` を JSON 1 行として書く（TASK-21.1-2・TASK-21.2）。容量内訳の
//!   `output::package_capacity_json`・`write_package_capacity`・`capacity_error_report` も含む（TASK-30.1-2）。
//! - [`args`]: 7 工程サブコマンドの引数定義・パーサ・help 生成（TASK-33.1-1）。
//! - [`stages`]: 各工程の下位層への接続（TASK-33.1-2）。`main.rs` は解析成功後に [`stages::run`] を呼ぶ。プロジェクトディレクトリの規約は [`project`]。
//! - [`stage_output`]: `package` の結果を stdout の JSON 1 つへ写す（TASK-33.2-2）。stderr のテキストログは [`log`]。stdout（結果 JSON）と
//!   stderr（ログ）は別の書き込み先として扱う。評価データ未定義の `evaluate` は `status:"skipped"`・exit 0（`stage_output::emit_evaluate_skipped`。TASK-33.3）。
//! - [`infer_batch`]: `infer --input-file` の一括推論と 1 行 1 JSON 出力（REQ-33 の唯一の例外。TASK-33.4）。他のコマンドは 1 呼び出し 1 JSON
//!   （[`infer_batch::output_mode`] で型として固定）。
//! - [`infer_guard`]: `infer` の `--package` と `artifact.json` の `onnx_file`・`kind` をガード層の経路検証へ通す（TASK-39.4-2・TASK-39.2-4）。
//!   拒否は `invalid_input`（64）の JSON 1 行。
//! - [`infer_supervisor`]: `infer` の時間・RSS の安全上限を子プロセス境界で強制する（TASK-39.5-3）。バイナリ経由のみで、`stages::run` の
//!   in-process 経路は変えない。

pub mod args;
pub mod error_report;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub mod frozen_dir;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub mod held_ledger_dir;
pub mod infer_batch;
pub mod infer_guard;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) mod infer_history;
pub mod infer_supervisor;
pub mod log;
pub mod output;
pub mod project;
pub mod score_predictions;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub mod serve;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub mod serve_client;
pub mod serve_layout;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub mod serve_stop;
pub mod stage_output;
pub mod stages;
