//! 成果物・推論 SDK 層（`fandhe-edge-runtime`。REQ-28/30〜32）。
//!
//! # 層の境界
//!
//! - 依存は共通コア（`fandhe-edge-core`）のみ。評価器・データ契約・学習ワーカーには依存しない
//!   （推論は学習に依存しない。REQ-32）
//! - 呼び出し元: CLI の `infer` 工程（`stages::infer`・`infer_batch`。#136・#141）・`package` 工程（`stages::package`）・CLI の `evaluate` 工程（`stages::evaluate` が `pipeline` を直接使う。#314。評価器の `input_only`〔TASK-27.2〕は経由せず、`final_test_once` の `predict` へ `input` の列だけを渡す）
//!
//! # 現状
//!
//! - [`pipeline`][]: 単体推論とバッチ推論が同一の 1 系列経路を通る構造の継ぎ目（TASK-28.1-1・#117）。
//!   ONNX 推論の実装は [`onnx`][]（#113）
//! - [`preprocess`][]: バイト前処理（NFKC 正規化＋バイトエンコード。REQ-32・TASK-32.1-1・#112）と、
//!   `qwen2_lora` 用のトークナイザー前処理 `TokenizerPreprocessor`（#434）。
//!   実装済み。共有ゴールデンベクタで学習ワーカーの出力と機械照合する
//! - [`onnx`][]: C1・C3 と、追加学習 `qwen2_lora` の採点グラフ（REQ-41・TASK-41.6-5・#434。
//!   `tests/qwen2_parity.rs` で学習側と全件一致）、`autoregressive`（REQ-19b・#420。`tests/onnx_parity.rs`）を読む自作の推論バックエンド（`ScoringBackend` 実装。REQ-32・REQ-28・
//!   TASK-32.1-2・#113）。std と承認済み依存のみで、書き出し器のグラフとの完全一致を照合する許可制。
//!   `ort`・`tract-onnx` は未承認のため使わない（承認事項）。`artifact.json` の読み込みと CLI 配線は
//!   `stages::infer`・`stages::package` で接続済み（#136）。共有 fixture
//!   `fixtures/onnx_parity/` との全件一致は `tests/onnx_parity.rs`（証拠種別: テストハーネス）
//! - [`capacity`][]: 容量計測コア（REQ-30・TASK-30.1-1・#122）。実装済み。配布パッケージ形式は
//!   後続 TASK（上限照合は `capacity_limit`）。エラーの終了コード・公開メッセージへの
//!   写像（TASK-30.1-2・#123）を持ち、JSON 直列化は CLI 側
//! - [`capacity_limit`][]: 利用者設定の容量上限の検証済み型と合計容量との照合（REQ-30・REQ-21・
//!   TASK-30.2・#124）。超過は `LimitBreach::Capacity` として `package_outcome` へ渡す。
//!   CLI `package` が定義の `limits.max_package_bytes` から取り込む（#338。未設定なら照合しない。#406）
//! - [`export_exclusion`][]: 書き出し不能・予測ずれの構成を配布候補から外し理由を記録する
//!   （REQ-32 異常系・TASK-32.2・#114）。追加学習の未対応演算・未対応トークナイザーの除外も扱う（REQ-41・TASK-41.6-4・#433）。既知制約は PoC-14 実測の表、実行時検出はテストハーネス。
//!   `tract-onnx`・`ort` は未承認のため実行しない。JSON 直列化は CLI 側、`package` への配線は TASK-33.x
//! - [`latency`][]: 推論のみの待ち時間の反復計測ハーネス（REQ-31・TASK-31.1-1・#127）。
//!   実モデルでの計測は #113 後
//! - [`latency_report`][]: p95 の厳密な整数算出と、250ms を参考値として明記したレポート
//!   （REQ-31・TASK-31.1-2・#128）。合否・上限照合は持たない（上限照合は `latency_limit`）
//! - [`latency_limit`][]: 利用者設定の待ち時間上限の検証済み型と p95 との照合（REQ-31・REQ-21・
//!   TASK-31.2・#129）。超過は `LimitBreach::Latency` として `package_outcome` へ渡す。
//!   CLI `package` が定義の `limits.max_infer_p95_us` から取り込んで照合する（#338）
//! - [`package_outcome`][]: 上限超過を合否判定より優先して `limit_exceeded`（20）へ写す
//!   終了コード決定（REQ-21・TASK-21.3-1・#132）。待ち時間（p95）の上限超過
//!   （`LimitBreach::Latency`・境界規則 `latency_if_exceeded`。REQ-31・TASK-21.3-2・#133）も
//!   扱う。容量の照合は `capacity_limit` 経由で CLI `package` に結線済み（上限は定義の `limits.max_package_bytes` のみで
//!   既定の強制上限は無い。40MB は目安で警告のみ。`crates/cli/src/stages/package.rs`）。待ち時間（p95）も定義の `limits.max_infer_p95_us` があるときだけ照合する（#338）。
//!   容量・待ち時間の合流点確認は `tests/limit_exceeded_boundary.rs`（TASK-21.3・#131。
//!   証拠種別はテストハーネスで、本番データでの再実演は未実施）
//! - [`prediction_provenance`][]: 参考測定でバッチ予測 API を使った記録への明記ルール
//!   （REQ-28 境界値・TASK-28.3・#120）。CLI に参考測定なし。規則は型とテストで固定（#493）
//! - [`vocab_exclusion`][]: 語彙ファイルを持つ構成が容量の目安 40MB を超える場合の既定候補からの
//!   除外と記録（REQ-30 境界値・TASK-30.3・#125。根拠 PoC-13 実機）。終了コードは変えない。
//!   `select` 工程（`stages::select`）へは接続済み。`package` への配線は未着手
//! - [`tokenizer`][]: Qwen2 系 `tokenizer.json`（byte-level BPE）の読み込みと検証（REQ-41・REQ-39・
//!   TASK-41.4-2・#410）。std のみの自作 JSON パーサーで、サイズ・件数の上限と未対応項目の拒否を行う。
//!   正規化と事前分割（#411）・BPE と chat template の id 列（#412）は実装済み。golden の全件一致（#413）は
//!   `tests/tokenizer_golden.rs`。合成 tokenizer の全件一致は既定の `make test` で確認（証拠種別: テストハーネス）。
//!   実物の `tokenizer.json` との照合は `#[ignore]` の実機前提テストで、手順は AGENTS.md（実機での実施記録はここに載せない）
//!
//! TASK-28.1-2（#118）で、650 件の入力に対する単体・バッチ・評価器経路の予測ラベル全件一致
//! テスト（`tests/full_match.rs`。証拠種別: テストハーネス）を追加した。650 件規模の実モデルでの再実行と
//! 実モデルでの待ち時間計測は未実施（#113 の実装で可能になった。`tests/onnx_parity.rs` は fixture の
//! 全件で単体・バッチ・評価器用関数の一致まで確認する）。
//!
//! 不一致を検出した場合の原因特定・記録の手順は `docs/design/runtime-batch-mismatch-procedure.md`
//! （REQ-28 異常系・TASK-28.2・#119）に従う。
//!
//! TASK-32.3（#115）で、環境変数を空にした（`env -i` 相当）子プロセスでの推論成功テスト
//! （`tests/env_isolation.rs`。証拠種別: テストハーネス）を追加した。CLI `infer` 経由の確認は
//! 工程の接続（#136）後に追加する。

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
