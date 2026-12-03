//! 成果物・推論 SDK 層（`fandhe-edge-runtime`。REQ-28/30〜32）。
//!
//! - 依存は共通コア（`fandhe-edge-core`）のみ。評価器・データ契約・学習ワーカーには依存しない（推論は学習に依存しない。REQ-32）
//! - 呼び出し元は CLI の `infer`・`package`・`evaluate` 工程（`stages::*`）
//! - [`pipeline`][]: 単体・バッチ推論が同一の 1 系列経路を通る継ぎ目（TASK-28.1-1）。`evaluate` 工程は評価器の `input_only`
//!   （TASK-27.2）を経由せず `final_test_once` の `predict` へ `input` の列だけを渡す。全件一致は `tests/full_match.rs`
//!   （TASK-28.1-2）、不一致時の手順は `docs/design/runtime-batch-mismatch-procedure.md`（TASK-28.2）
//! - [`preprocess`][]: バイト前処理（NFKC 正規化＋バイトエンコード。REQ-32・TASK-32.1-1）と `qwen2_lora` 用の `TokenizerPreprocessor`
//! - [`onnx`][]: C1・C3・`qwen2_lora`（REQ-41・TASK-41.6-5）・`autoregressive`（REQ-19b）を読む自作の推論バックエンド
//!   （`ScoringBackend` 実装。REQ-32・REQ-28・TASK-32.1-2。`ort`・`tract-onnx` は未承認のため使わない）。
//!   環境変数を空にした子プロセスでの推論成功は `tests/env_isolation.rs`（TASK-32.3）
//! - [`capacity`][]（REQ-30・TASK-30.1-1・TASK-30.1-2）・[`capacity_limit`][]（REQ-30・REQ-21・TASK-30.2）: 容量の計測と、利用者設定の上限との照合
//! - [`latency`][]（REQ-31・TASK-31.1-1）・[`latency_report`][]（TASK-31.1-2）・[`latency_limit`][]（REQ-21・TASK-31.2）: 待ち時間の計測・p95・上限照合
//! - [`package_outcome`][]: 上限超過を合否より優先して `limit_exceeded`（20）へ写す終了コード決定（REQ-21・TASK-21.3-1・TASK-21.3-2・TASK-21.3）。
//!   上限は利用者が定義へ設定したときだけ照合し、40MB・250ms は目安で警告のみ（REQ-31）
//! - [`export_exclusion`][]（REQ-32 異常系・TASK-32.2。`qwen2_lora` は REQ-41・TASK-41.6-4。既知制約は PoC-14 実測）・
//!   [`vocab_exclusion`][]（REQ-30・TASK-30.3。根拠は PoC-13 実機）: 候補構成の除外と記録。`package` への配線は TASK-33.x
//! - [`prediction_provenance`][]: 参考測定でバッチ予測 API を使った記録への明記ルール（REQ-28 境界値・TASK-28.3）
//! - [`tokenizer`][]: Qwen2 系 `tokenizer.json`（byte-level BPE）の読み込み・検証と id 列の生成（REQ-41・REQ-39・TASK-41.4-2）

pub mod capacity;
pub mod capacity_limit;
pub mod export_exclusion;
pub mod latency;
pub mod latency_limit;
pub mod latency_report;
pub mod onnx;
pub mod package_outcome;
pub mod pipeline;
pub mod prediction_provenance;
pub mod preprocess;
pub mod tokenizer;
pub mod vocab_exclusion;
