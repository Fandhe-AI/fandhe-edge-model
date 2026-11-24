# 承認済みの依存の記録

`dependency-approvals.json` の `record`・`basis` が指す承認の記録（REQ-38・TASK-38.3・#165）。
台帳の記録にある `dependency-policy.md「承認済みの依存」`・`「承認時に確認した推移的依存」`・`coding-python.md「ツール」`
（`.claude/rules/` 配下）は 2026-11-24 に本書の同名の節へ移した。`.claude/` はレビュー環境（ai-review）から読めないため、
記録の正本を本書に置く。承認の手順は [依存追加時の明示承認フロー](dependency-approval-flow.md)。

## 承認済みの依存（Rust）

実装前に承認を得た依存の版を示す補助資料。導入する PR は本表の版で `[workspace.dependencies]` に `=x.y.z` 固定し、コミット本文と PR 本文に承認の記録（[依存追加時の明示承認フロー](dependency-approval-flow.md)「手順」2 の 5 項目と承認日）を残す（本節への参照だけで済ませない。AGENTS.md「依存の追加・更新」）。表に無い依存・版の変更は改めて承認を得る。

| crate | 版 | 目的 | 配置する層 | ライセンス | 承認 |
| ----- | -- | ---- | ---------- | ---------- | ---- |
| `serde`（`derive` feature） | `=1.0.229` | 定義ファイル・JSON 入出力の型への読み込み・データ契約の記録型（凍結記録等）の直列化・学習リクエスト / 結果 JSON の型 | 共通コア（TASK-15.3〜15.5・REQ-15）・データ契約（TASK-16.1〜・REQ-16/17。dev-dependency を含む）・学習ワーカー（Rust 側の学習リクエスト / 結果の型。`crates/train`・#177・REQ-18/19） | MIT OR Apache-2.0 | 2026-09-27 オーナー承認（データ契約への配置は 2026-09-28 承認。学習ワーカー層への配置も 2026-09-28 承認） |
| `serde_json` | `=1.0.151` | JSON の読み書き（定義ファイル・CLI の JSON 出力・データ契約のレコード読み込み・学習ワーカーとの JSON 境界） | 共通コア（TASK-15.3〜15.5・REQ-15）・データ契約（TASK-16.1〜・REQ-16）・学習ワーカー（Rust 側の学習リクエスト / 結果の型。`crates/train`・#177・REQ-18/19）・推論ランタイム（dev-dependency のみ。共有ゴールデンベクタ fixture の読み込み。`crates/runtime`・#112・REQ-32） | MIT OR Apache-2.0 | 2026-09-27 オーナー承認（データ契約への配置も同日承認。学習ワーカー層への配置は 2026-09-28 承認。推論ランタイム層への配置は Issue #112 コメント 2026-09-29 に承認記録あり） |
| `sha2` | `=0.11.0` | 正準化ハッシュ（sha256）の計算。PoC-16 の `shasum` 子プロセス起動を置き換え、OS・外部コマンドに依存させない | 共通コア（TASK-15.5・REQ-15） | MIT OR Apache-2.0 | 2026-09-27 オーナー承認 |
| `unicode-normalization` | `=0.1.22` | 矛盾検出の入力を NFKC 正規化し、学習ワーカー（Python `unicodedata`）の共通正規化規則と一致させる | データ契約（TASK-16.2-2・#42・REQ-16）・推論ランタイム（バイト前処理の NFKC 正規化。`crates/runtime`・TASK-32.1-1・#112・REQ-32） | MIT OR Apache-2.0（crate の表記は旧式の `MIT/Apache-2.0`） | 2026-09-28 オーナー承認（当初 `=0.1.25` で承認し、Unicode 版を学習ワーカーと揃えるため同日 `=0.1.22` へ変更を承認）。推論ランタイム層への配置は Issue #112 コメント 2026-09-29 に承認記録あり |
| `rustix`（`default-features = false`・features `fs`・`alloc`・`std`） | `=1.1.6` | ディレクトリ fd 起点の `openat`（`O_NOFOLLOW`）・`fstat`・`F_GETPATH`。std に openat 相当が無く、`unsafe` の FFI を自前で持たずに、経路の閉じ込めの検証後の差し替え（TOCTOU）を塞ぐため | ガード層（`crates/guard`。TASK-39.4-1・#158・REQ-39。Linux・macOS 限定の target 依存） | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | 2026-09-29 オーナー承認（`std` feature は `rustix::fd` を `std::os::fd` と同一の型にして `File` へ変換するために追加）。2026-11-11 に `=1.1.5` から `=1.1.6` への更新を承認〔RUSTSEC-2026-0486 の解消〕 |
| `libc`（既定 features） | `=0.2.189` | libproc の `proc_pidinfo` と `proc_taskinfo`・`proc_bsdshortinfo` の宣言。setuid の `/bin/ps` が `sandbox-exec` 下で起動できない（#327）ため、macOS の RSS を libproc で直接読む。宣言・構造体の配置を自前の `extern "C"` で再定義しないための選択 | ガード層（`crates/guard`。TASK-39.5-2・#171・#329・REQ-39。macOS 限定の target 依存。`unsafe` は `proc_pidinfo` 呼び出しの 1 関数に限定） | MIT OR Apache-2.0 | 2026-10-01 オーナー承認（rustix の推移的依存として lock に既存の版を直接依存へ昇格。lock の版は不変） |

## 承認時に確認した推移的依存

承認時に確認した推移的依存（2026-09-27 時点の crates.io。証拠種別: 一次情報の調査）:

- `serde`（derive）: `serde_core`・`serde_derive`・`proc-macro2`・`quote`・`syn`（3.0 系）・`unicode-ident`（`(MIT OR Apache-2.0) AND Unicode-3.0`）。`syn` 3.0 系は PoC-16 の lock でも同じ
- `serde_json`: `itoa`・`memchr`（Unlicense OR MIT）・`zmij`（MIT 単独。`ryu` の後継）
- `sha2`: `cfg-if`・`cpufeatures`（Apple Silicon では `libc`）・`digest`・`block-buffer`・`const-oid`（`digest` の依存。Cargo.lock で確認）・`crypto-common`・`hybrid-array`・`typenum`
- いずれも `deny.toml` の許可ライセンスに収まり、C/C++ のネイティブビルド・プリビルドバイナリの自動ダウンロードは確認されなかった
- メンテナンス状況: 最終リリースは `serde` 2026-07-18・`serde_json` 2026-07-20・`sha2` 2026-03-25（いずれも yank なし）
- 配布サイズ・推論レイテンシへの影響: 共通コアの定義ファイル読み込みとハッシュ計算に限られ、推論の 1 件あたりの経路には入らない見込み（推定。導入 PR で実測値があれば記録する）
- `unicode-normalization`（2026-09-28 承認。証拠種別: 一次情報の調査〔crates.io・GitHub・crate のソース〕）: 推移的依存は `tinyvec`（`Zlib OR Apache-2.0 OR MIT`。`alloc` feature のみ）の 1 件。`build.rs`・C/C++ のネイティブビルド・外部ダウンロード・プリビルドバイナリなし（正規化テーブルは事前生成の静的テーブル）。0.1.22 は 2022-09-16 公開・yank なし、unicode-rs が継続保守。配布サイズへの影響は数十〜百数十 KB 程度（推定）で、推論の 1 件あたりの経路には入らない
- 版は Unicode のバージョンで選ぶ: `unicode-normalization` 0.1.22 は `UNICODE_VERSION = (15, 0, 0)`、学習ワーカーの Python 3.12（`trainer/.python-version`）の `unicodedata.unidata_version` も 15.0.0 で、NFKC の結果が文字単位で一致する（0.1.23 は 15.1.0、0.1.24 は 16.0.0、0.1.25 は 17.0.0 のため採用しない）。両側の Unicode 版が一致することはテストで固定し、Python または本 crate の版を上げる場合は両者の Unicode 版を揃えて改めて承認を得る（2026-09-28 オーナー判断）
- `rustix`（2026-09-29 承認。証拠種別: 一次情報の調査〔`Cargo.lock`・crate のソース〕）: `Cargo.lock` で確定した版は rustix 1.1.5。推移的依存は Linux が `bitflags` 2.13.2・`linux-raw-sys` 0.12.1（既定の linux_raw バックエンドで libc 不要）、macOS が `bitflags`・`libc`（既存の lock 版）・`errno` 0.3.14。Windows 向けの `windows-sys`・`windows-link` は `errno` の target 依存として lock に載るが、guard は Linux・macOS 限定の target 依存のため Windows ではビルドされない。`build.rs` は機能検出のみで、C/C++ のビルドもプリビルドバイナリもない。配布サイズへの影響は数十〜百数十 KB 程度（推定）で、推論の 1 件あたりの経路には入らない
- `rustix` 1.1.6 への更新（2026-11-11 承認。証拠種別: 一次情報の調査〔crates.io API・GitHub の compare・RustSec〕）: RUSTSEC-2026-0486（`rustix::fs` の xattr 系関数が長さ 0 のバッファで未書き込みのバイトを初期化済みと扱う unsound。対象は 1.0.0 以上 1.1.6 未満）の解消。本リポは xattr 系関数を呼んでいない。1.1.6 は 2026-10-27 公開・yank なしで、修正を含む最小の版。新しい推移的依存は無く、`bitflags` の下限が 2.9.2 に上がるだけ（lock の 2.13.2 が満たす）。`build.rs`・ライセンス・MSRV（1.65）は変わらない。`Stat.st_spare`・`Statx.__spare*` が非公開になったが、本リポは参照していない
- `libc`（2026-10-01 承認。証拠種別: 一次情報の調査〔`Cargo.lock`・crate のソース・crates.io API〕）: 0.2.189 は 2026-07-21 公開・yank なし、rust-lang が保守。推移的依存は無い（`rustc-std-workspace-core` は std 自体のビルド用の optional）。`build.rs` は cfg 検出のみで、C/C++ のビルドもプリビルドバイナリもない。既に rustix 経由でリンクされているため配布サイズの増分はほぼない（推定）。推論の 1 件あたりの経路には入らない

## 学習ワーカーの開発ツール（`coding-python.md「ツール」`）

- 整形・lint は ruff、テストは pytest、環境・lock は uv（いずれも 2026-09-27 ユーザー承認済み。pytest の推移的依存は `iniconfig`・`packaging`・`pluggy`・`pygments`〔`trainer/uv.lock` で確認〕で、親の承認に包含。版は `trainer/pyproject.toml` と Makefile の `UV_VERSION` が正）
- 学習ワーカーの直接依存と、その推移的依存の承認の記録は `trainer/pyproject.toml` の冒頭コメント
