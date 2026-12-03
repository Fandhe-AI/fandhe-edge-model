//! データ契約層（`fandhe-edge-data`）。学習・評価データ（JSONL、1 行 1 レコード）の検査（REQ-16）・group 単位分割と凍結（REQ-17）・来歴（REQ-40）。
//! - 検査（TASK-16.1）: [`inspect`]（型・必須項目・ラベル enum。TASK-16.1-1）・[`report`]（件数集計。TASK-16.1-2）・
//!   [`consistency`]/[`normalize`]（矛盾・メタデータ混入。TASK-16.2-2。既定の正規化は学習ワーカーと同じ NFKC＋空白規則）・
//!   [`leak`]（漏洩・group 跨ぎ。TASK-16.2-1。byte 完全一致のみ）
//! - 分割: [`split`]（group 単位。TASK-17.1-1）・[`split_record`]（seed・規則・各分割のハッシュの記録。TASK-17.1-2）。
//!   [`inspect::ValidRecord`] は [`split::Groupable`] を実装しないため、渡す際は呼び出し側が変換する
//! - 評価: [`eval_input`]（gold・pred の異常系。REQ-23・TASK-23.1-1・TASK-23.1-2）・[`preprocess_boundary`]（空入力の前処理食い違い。TASK-23.2）
//! - 凍結: [`eval_freeze`]（凍結記録・評価データなしの境界動作・ハッシュ不一致の停止。REQ-17・TASK-17.2-1・TASK-17.3）・
//!   [`frozen_placement`]（読み取り専用配置と書き込み拒否の確認。REQ-39・TASK-17.2-2）
//! - 来歴: [`provenance`]（レコード型 TASK-40.1-1・[`provenance::ingest`] の取り込み検証 TASK-40.1-2・生成元の制約 TASK-40.2・
//!   [`provenance::base_model`] TASK-41.2-3。REQ-40・REQ-41）と、データ検査との接続点 [`ingest`]。指示文本文からの sha256 計算
//!   （`sha2` の data 層配置は承認待ち）は未実装で、計算済みハッシュの取り込みのみ
//! - 層の境界（依存）: [`inspect`]・[`split`]・[`leak`]・[`consistency`] は独立したトレイトでレコード形状を抽象化し、共通コアの
//!   定義ファイルスキーマ（TASK-15.3）に依存しない。[`split_record`]・[`eval_freeze`] は `fandhe-edge-core` のハッシュ・終了コード型を使い、
//!   依存は data → core の一方向（dependency-policy.md 2026-09-28 承認）
//! - 出典: [`inspect`] のレコード形状は PoC-16（`docs/spec/03-poc/core-cli-vertical-slice/`）、異常種別は PoC-9、[`split`] の割付規則は PoC-9・PoC-10
//! - 前提: ファイル読み込み・サイズ上限検査（REQ-39。TASK-39.x）はせず、ガード層通過済みの本文・レコード列を受ける。CLI 側
//!   （TASK-33.x・TASK-33.3）は生の外部入力を直結しない。ビルド・テストは `docs/spec` 抜きで成立する。例外は [`frozen_placement`]
//!   （`src` を `max_bytes` まで全量読み、`dest_dir` へ新規ファイルを作る。`dest_dir` は呼び出し側が `0700`・自分所有で用意する契約で、
//!   違反は `InsecureDestDir`。`src` には書き込まない）

pub mod consistency;
pub mod eval_freeze;
pub mod eval_input;
pub mod frozen_placement;
pub mod ingest;
pub mod inspect;
mod json_keys;
pub mod leak;
pub mod normalize;
pub mod preprocess_boundary;
pub mod provenance;
pub mod report;
pub mod split;
pub mod split_record;
