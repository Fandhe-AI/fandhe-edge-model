//! 学習ワーカー層（Rust 側呼び出し元）の JSON 境界契約（`fandhe-edge-train`）。
//!
//! Rust 側 CLI／ジョブ管理（REQ-34）が学習ワーカー（`trainer/`・Python）を子プロセスで起動して JSON で学習を依頼する経路のうち、
//! 本 crate は「学習リクエスト」と「学習結果」（成功時の成果物記録・失敗時のエラー）を検証付きの型で表す（REQ-18・REQ-19・REQ-34）。
//! [`process`] が壁時計タイムアウト・出力読み取り上限を掛けてワーカーを起動し、終了コードと結果 JSON を REQ-21 の 7 種の終了コードへ写す（REQ-34・REQ-39）。
//!
//! - スキーマの正: Rust 側の定義を正とし、Python 側で独自フィールドを増やさない（`coding-python.md`）。実装は Python の `contract.py`・`limits.py`・`artifact.py` から書き起こしたため、
//!   共有 fixture（`fixtures/train_contract/`）で `tests/train_contract_fixture.rs` と `trainer/tests/test_train_contract_fixture.py` が機械照合する。
//! - 層の境界: 共通コア（`fandhe-edge-core`）と評価器（`fandhe-edge-eval`）に依存する（評価器は 1 つに集約し再実装しない。REQ-18・TASK-18.3-1・`coding-rust.md`）。操作アダプター（CLI・TUI・MCP）・推論ランタイムは依存しない（REQ-32）。
//! - 探索: [`time_allotment`]（TASK-18.1-1）が候補 1 件の持ち時間を算出し、[`search`]（TASK-18.1-2）が validation 正解率で選ぶ。[`kind_resolution`] が `kind` 省略時の既定候補を解決する（REQ-19・TASK-19.2）。
//! - validation の採点は学習ジョブの中で行う: ワーカーが `validation_inputs`（[`request::ValidationInput`]。正解ラベルは持たない。REQ-27）を学習直後に予測して返し、[`search`] が gold と突き合わせる。
//! - ジョブ・記録・キャンセル（TASK-34.1-1・TASK-34.1-2・TASK-34.2・TASK-34.3）は [`job`]・[`job_record`]・[`restart`]・[`process`] のモジュール doc。
//!
//! # スコープ外
//!
//! - `kind` ごとの `config` 検証（JSON オブジェクトであることだけを検査）と、定義ファイルへの `kind` 追加（ユーザー承認事項。TASK-33.1-2・TASK-33.2-2・#136）。
//! - 経路の閉じ込め（`root`・`train_path`・`out_dir` は構文検査に留める。ワーカーの `guard.py` とガード層〔TASK-39.x〕が担い、`artifact_dir` は [`result::TrainOutcome::from_worker_stdout`] が検証）。
//! - Rust 側の RSS 監視。壁時計超過時は直接の子だけを `Child::kill()` し、子孫の掃除はワーカーが supervisor の死を検知する「lifeline」方式に委ねる（[`process`] のモジュール doc。native `kill(2)` は依存追加・`unsafe` でユーザー承認事項）。
//! - `trainer_dir` の CLI 引数・設定からの解決（現行は環境変数の暫定。TASK-33.x）。
//! - 選定記録への有意性判定（McNemar・Holm。TASK-18.3-1）の統合: [`selection_significance`] が値を返し、CLI の `select` 工程が組み込む。

pub mod error;
pub mod job;
// ジョブ記録の永続化とクラッシュ検出（REQ-34・TASK-34.2・#146）。
pub mod job_record;
mod kind_defaults;
// kind 省略時の既定候補の解決（REQ-19・TASK-19.2・#77）。
pub mod kind_resolution;
pub mod limits;
pub mod process;
pub mod request;
// 中断ジョブへの再開非提供・やり直し案内（REQ-34・TASK-34.3・#147）。
pub mod restart;
pub mod result;
pub mod search;
// 選定結果への McNemar・Holm 有意性判定の付与（評価器
// `fandhe-edge-eval` を呼ぶ。REQ-18・REQ-25・TASK-18.3-1・#87）。
pub mod selection_significance;
// CLI `train`・`select`・`package` 工程が置くファイルの読み書き補助（REQ-18・TASK-33.1-2・#136）。
pub mod stage_files;
pub mod time_allotment;
