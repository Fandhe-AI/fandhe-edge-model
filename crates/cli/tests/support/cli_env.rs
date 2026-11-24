//! cli の結合テストが起動する `fandhe-edge`（と、それを呼ぶスクリプト）に、利用者の判定の履歴・常駐の
//! 設定を引き継がせない（issue #787。REQ-33・REQ-38・REQ-39。証拠種別: テストハーネス）。各テストが
//! `#[path]` で読む。
//!
//! 利用者が `FANDHE_EDGE_HISTORY=1` を設定した環境で `cargo test` を回すと、環境を継承した `infer --text` が
//! 既定の置き場所（`$HOME/Library/Application Support/fandhe-edge/`）の `history.jsonl` へ追記し、常駐
//! （`serve`）のソケットがあれば判定もそちらへ委ねていた。履歴・常駐を確かめるテストは、[`isolate`] の後で
//! 値を上書きする（`Command` の環境は後に与えた値が勝つ）。

// ファイルごとに使う関数が違う（スクリプト経由のテストは `isolate` だけを使う）。
#![allow(dead_code)]

use std::path::PathBuf;
use std::process::Command;

/// 利用者の履歴・常駐の設定を断った `fandhe-edge` のコマンド。テストは `Command::new` で直に作らない。
pub fn fandhe_edge() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_fandhe-edge"));
    isolate(&mut cmd);
    cmd
}

/// `FANDHE_EDGE_HISTORY` を外し、`FANDHE_EDGE_SERVE_DIR` をこのテストプロセス専用の作られない場所へ向ける。
/// `fandhe-edge` を起動するスクリプト（`sh` 等）のコマンドにも使う。
pub fn isolate(cmd: &mut Command) -> &mut Command {
    cmd.env_remove("FANDHE_EDGE_HISTORY")
        .env("FANDHE_EDGE_SERVE_DIR", unused_serve_dir())
}

/// テストプロセスごとの、どのテストも作らない置き場所（履歴も常駐のソケットも無い）。
pub fn unused_serve_dir() -> PathBuf {
    std::env::temp_dir().join(format!("fe-test-no-serve-{}", std::process::id()))
}
