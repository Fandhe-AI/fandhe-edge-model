//! ガード層（REQ-39・PoC-20）。CLI・MCP・TUI から渡される入力を、処理の手前で検査する。
//!
//! ガード層の無い CLI には防御がない（PoC-20 で実測）。CLI・MCP・TUI が同じ検査を通れるよう、操作アダプターとは別 crate に置く（REQ-33・REQ-36）。
//! 依存は共通コア（`fandhe-edge-core`）のみで、推論ランタイムからも参照できる（REQ-32）。
//!
//! # モジュール
//!
//! - [`format`][]: 許可リストによるファイル形式判定（TASK-39.2-1・#153）。ベースモデル形式（`FormatAllowlist::base_model`）は REQ-41・TASK-41.2-1・#397
//! - [`base_model`]: ベースモデルのディレクトリ受付・閉じ込め・サイズ確認・名前と内容の照合（REQ-41・TASK-41.2-2・#398）。重みは 5 GiB・他は 1 GiB。配線は TASK-41.5（#425）
//! - [`model_file`]: 拡張子（`.onnx`）と内容（ONNX）の照合による pickle 偽装・非 ONNX の拒否（TASK-39.2-2・#154）
//! - [`path`]: 経路の閉じ込め（検証と open を一体化した `open_confined`。TASK-39.4-1・#158）。`register` も接続済み
//! - [`package`]: パッケージ単位の閉じ込め（`--package` は workspace 配下、`onnx_file` 等のメンバーはパッケージ配下かつ workspace 配下。TASK-39.4-2・#159）
//! - [`kind`]: `kind` 値の許可リスト判定（TASK-39.2-3・#155）。`infer` の `artifact.json` には統合済みで、`train` への統合は未了（#136）
//! - [`version_ledger`]: 版管理台帳（TASK-39.3-1・#167）とロールバック対象のハッシュ検証（TASK-39.3-2・#168）。永続化は #491、CLI の `package` が記録し `infer` が照合する（#518）
//! - [`resource`]: 実行時間（推論 1 件あたり暫定 10 秒。TASK-39.5-1・#170）とメモリ RSS（暫定 2 GiB・模擬。TASK-39.5-2・#171）の強制、
//!   kind ごとの安全上限の表（追加学習は 60 秒・24 GiB。TASK-39.5-4・#578）。推論経路への配線は #577、CLI 等への配線は #136
//! - [`file_size`]: ファイルサイズ上限（暫定 1 GiB）の読み込み前検証（fstat。TASK-39.5-3・#172）
//! - [`split_files`]: 分割ファイル群（重みの shard。1 ファイル 2 GiB 以下）の受付・合計上限（20 GiB）・各 shard の sha256 の記録と照合（TASK-41.2-5・#580）。配線は #398・#581
//! - [`kind_version`]: `kind` ごとの `kind_version` 許可リスト判定（TASK-39.6-1・#174）。破損パッケージの拒否（TASK-39.6-2・#175）は
//!   `crates/cli/tests/infer_corrupted_package.rs`・`crates/runtime/tests/onnx_reject.rs` で確認する

pub mod base_model;
pub mod file_size;
pub mod format;
pub mod kind;
pub mod kind_version;
pub mod model_file;
pub mod package;
pub mod path;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub mod private_file;
pub mod resource;
pub mod split_files;
pub mod version_ledger;
