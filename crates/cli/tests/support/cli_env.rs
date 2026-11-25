//! cli の結合テストが起動する `fandhe-edge`（と、それを呼ぶスクリプト）に、利用者の判定の履歴・常駐の
//! 設定を引き継がせない（issue #787。REQ-33・REQ-38・REQ-39。証拠種別: テストハーネス）。各テストが
//! `#[path]` で読む。
//!
//! 利用者が `FANDHE_EDGE_HISTORY=1` を設定した環境で `cargo test` を回すと、環境を継承した `infer --text` が
//! 既定の置き場所（`$HOME/Library/Application Support/fandhe-edge/`）の `history.jsonl` へ追記し、常駐
//! （`serve`）のソケットがあれば判定もそちらへ委ねていた。履歴・常駐を確かめるテストは、[`isolate`] の後で
//! 値を上書きする（`Command` の環境は後に与えた値が勝つ）。

use std::process::Command;

/// 利用者の履歴・常駐の設定を断った `fandhe-edge` のコマンド。テストは `Command::new` で直に作らない。
// スクリプト経由だけのテスト（`bash_noninteractive.rs` 等）は `isolate` だけを使い、これを使わない。
#[allow(dead_code)]
pub fn fandhe_edge() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_fandhe-edge"));
    isolate(&mut cmd);
    cmd
}

/// `FANDHE_EDGE_HISTORY` を外し、`FANDHE_EDGE_SERVE_DIR` を空にする。空は絶対パスでないので
/// `serve::serve_dir()` が `None` を返し、履歴も常駐への委譲も置き場所を持たない（ファイルシステム上の
/// 空きパスを仮定しない）。`fandhe-edge` を起動するスクリプト（`sh` 等）のコマンドにも使う。
pub fn isolate(cmd: &mut Command) -> &mut Command {
    cmd.env_remove("FANDHE_EDGE_HISTORY")
        .env("FANDHE_EDGE_SERVE_DIR", "")
}
