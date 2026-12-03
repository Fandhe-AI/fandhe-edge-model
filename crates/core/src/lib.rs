//! 共通コア層（`fandhe-edge-core`）。
//!
//! 定義ファイル（選択肢〔ラベル〕・入出力構造・モデルの種類）のスキーマ、判定型（層を跨いで共有する判定結果・状態）、
//! 正準化・ハッシュ計算（定義・データ・モデルの同一性判定の土台）を担う（REQ-15）。他のどの層にも依存しない最下層で、
//! 依存は他層からこの crate への一方向のみ（推論ランタイムからも参照されるため、学習側の依存を持ち込まない。REQ-32）。
//! PoC-16 の `edge_core`（`docs/spec/03-poc/core-cli-vertical-slice/core`）を M6・M8・M9 の骨格として移植する計画
//! （`06-roadmap.md`）だが、本 crate のコード・テストからは `docs/spec` 配下を参照しない（spec-reference のビルド独立方針）。
//!
//! モジュール:
//! - `definition`: 定義のスキーマ・パーサ・検証（TASK-15.3-1・TASK-15.3-2）。`options` 非同梱は `missing_labels`（TASK-15.4）
//! - `canonical`: 同一性判定・正準化ハッシュ（TASK-15.5）。`exitcode`: 7 種の終了コード enum と JSON エラー型（TASK-21.1-1）
//! - `judgment`: ok 終了時の判定結果型（TASK-21.1-2）。`infer_input`: 推論入力の未知形式・型不正の検出（TASK-21.2）
//! - `hash`: 生バイト列の sha256 ダイジェスト型 [`hash::Sha256Digest`]（評価データの凍結 REQ-17・TASK-17.2-1 と
//!   モデルパッケージの評価前後比較 REQ-27・TASK-27.1-1）。`fs`: サイズ上限付きの安全な通常ファイル読み込み（REQ-39）
//! - `rebuild`: 作り直し判定（REQ-20。TASK-20.1-1・TASK-20.1-2・TASK-20.2・TASK-20.3）
//! - `artifact_meta`: `artifact.json` から `onnx_file`・`kind` と入力表現の宣言（REQ-41・TASK-41.3-1）だけを取り出す暫定リーダー
//!   （TASK-39.4-2。パッケージ形式の確定は TASK-28/32）。`stage_report`: exit 0 時の工程結果 JSON の型と直列化（TASK-33.2-2）
//! - `version_ledger_record`: 版管理台帳ファイルの直列化形式（TASK-39.3・TASK-39.6。検証はガード層の `VersionLedger::from_file`）
//! - `base_model_format`: ベースモデルの safetensors・tokenizer JSON の「形の検査」（TASK-41.2-1。REQ-39・REQ-41）

pub mod artifact_meta;
pub mod base_model_format;
pub mod canonical;
pub mod definition;
pub mod evaluation_record;
pub mod exitcode;
pub mod fs;
pub mod hash;
/// 操作アダプター（cli）専用の判定履歴の型。判定・評価の契約には入らない（#711）。
pub mod infer_history;
pub mod infer_input;
pub mod judgment;
pub mod limits;
pub mod package_calibration;
pub mod rebuild;
pub mod serve_protocol;
pub mod stage_report;
pub mod version_ledger_record;
