//! 評価器層（`fandhe-edge-eval`）。
//!
//! 評価指標の算出ロジックの唯一の実装場所（TASK-24.1）で、学習・推論・CLI は再実装しない
//! （`.claude/rules/coding-rust.md`「crate 構成と層の境界」・REQ-18・REQ-25・REQ-26・REQ-27・REQ-29 が依存する）。
//!
//! 推論経路には入らない。CLI の `evaluate`・`package` 工程（REQ-33）が検証済みの gold・推論結果を渡し、指標を JSON へ整形する。例外は
//! `infer` の保留判定で、`evaluate` と同じ規則を通すため [`abstention::decide_abstention_with_parameters`] だけを呼ぶ（REQ-22・REQ-28）。
//! core にしか依存せず、学習側の依存は入らない（REQ-32）。
//!
//! 要件との対応（モジュールの役割は各冒頭。未実装: multi-item の型不正行の分割〔#62〕・`simple_rule` 下限基準〔#65〕）:
//! - REQ-22: TASK-22.1-1・TASK-22.1-2・TASK-22.2・TASK-22.3（PoC-12）
//! - REQ-24（`acceptance` は REQ-33）: TASK-24.1-1・TASK-24.1-2・TASK-24.2・TASK-24.3
//! - REQ-25: TASK-25.1-1・TASK-25.1-2・TASK-25.2・TASK-25.3（選定は TASK-18.3）。REQ-26: TASK-26.1・TASK-26.1-1・TASK-26.1-2・TASK-26.2・
//!   TASK-26.3-1・TASK-26.3-2（作り直し判定は TASK-20.1。3 seed の自動再学習は REQ-34 側で未実装）
//! - REQ-27: TASK-27.1-1・TASK-27.1-2・TASK-27.2・TASK-27.3（PoC-9・PoC-10・PoC-25。凍結記録は data 層の REQ-17・TASK-17.3）
//! - REQ-29: TASK-29.1-1・TASK-29.1-2・TASK-29.2・TASK-29.3（PoC-11。診断専用で合否に使わない）。REQ-39: [`ledger_dir`]
//! - `null` 直列化は CLI（TASK-33.1）。配布パッケージの合成ダイジェスト・マニフェスト形式（REQ-30・TASK-30）は未実装で [`invariance`] は契約を先取りしない
//! - 参考測定のバッチ予測は CLI に無く、規則はテストで固定する（#493）
//! # 層の境界
//! - 依存: 外部 crate は持たず、core へは sha256 ダイジェスト型と `read_bounded`・`sha256_file_bounded` だけ。data は `[dev-dependencies]`
//! - 入力: 型付きスライスを参照で受け取り書き換えない（REQ-27）。予測ファイルの読み込みは data・CLI 層の責務で、
//!   モデル・評価データの上限付き読み込みだけは前後ハッシュ比較のため本 crate が行う
//! - 資源上限: 件数・ファイルサイズ（REQ-39）は呼び出し側。ラベル数は [`metrics::MAX_LABELS`]、[`significance::correctness`]・
//!   [`significance::compare_with_baseline`] の件数は確保前に [`significance::MAX_EVAL_RECORDS`] で本 crate が拒否する（TASK-25.1-2）
pub mod abstention;
pub mod acceptance;
pub mod baseline;
pub mod calibration;
pub mod coverage;
pub mod diagnostics;
pub mod eval_data_invariance;
pub mod final_test_once;
pub mod holm;
pub mod input_only;
pub mod invariance;
pub mod ledger_dir;
pub mod mcnemar;
pub mod metrics;
pub mod quadrant;
pub mod regression;
pub mod reproducibility;
pub mod sample_size;
pub mod significance;
pub mod weights_identity;
pub mod wilson;
