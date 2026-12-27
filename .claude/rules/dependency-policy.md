---
paths:
  - "**/Cargo.toml"
  - "**/Cargo.lock"
  - "trainer/pyproject.toml"
  - "trainer/uv.lock"
  - "dependency-approvals.json"
  - "deny.toml"
  - "tools/**"
  - "scripts/check_dependency_approvals.py"
  - "docs/design/dependency-approval-flow.md"
---

# 依存管理規約（リポ固有）

## 原則

- **依存最小方針**: 共通コアと推論ランタイムは最小に保ち、外部依存は必要なものに限る。PoC-16 の Rust コアは `ort`・`unicode-normalization`・`serde`・`serde_json` の 4 件で成立している（`04-requirements.md` L107 付近）
- **推論は学習に依存しない**: 推論ランタイム・配布パッケージに学習側の依存（Python・MLX・学習用 crate）を持ち込まない。Python・MLX が PATH に無い `env -i` 環境でも推論が成功すること（REQ-32）
- **完全固定**: Rust は `Cargo.toml` で `=x.y.z` の完全固定（`^`・`~`・範囲指定は禁止）。workspace 共通依存は `[workspace.dependencies]` に集約する。Python は `pyproject.toml` で `==x.y.z` 固定し、lock ファイルをコミットする
- **ユーザー承認制**: 依存の追加・更新・削除は必ずユーザーの明示承認を経てから行う
- **承認記録の台帳と機械照合**: 承認記録は `dependency-approvals.json` に残し、`make check-dependency-approvals`（`make ci`・lefthook pre-commit・PR の `rust-ci-default-features (ubuntu-latest)`・main への push の python-ci の pytest）が manifest・lock と照合して、記録の無い依存変更を fail-closed で止める（REQ-38・TASK-38.3・#165。手順とチェックリストは [dependency-approval-flow](../../docs/design/dependency-approval-flow.md)）
- **通信はユーザー承認後**: 依存・モデル重み・データセットの取得など通信を伴う操作は、明示承認を経てから実行する。推論・学習・評価の実行時に本ツール起因の通信を発生させない（REQ-38）

## 承認を求める際に提示する情報

1. パッケージ名・バージョン（`=x.y.z` / `==x.y.z`）・目的（なぜ自作でなく依存か）・配置する層（推論側か学習側か）
2. ライセンス（[licensing](./licensing.md) の許可範囲に収まること）
3. メンテナンス状況（最終リリース日・リポジトリの活動状況）
4. 推移的依存の概要（大量の間接依存・ネイティブビルド（C/C++）・プリビルドバイナリの自動ダウンロードを引き込まないか）
5. 配布サイズ・推論レイテンシへの影響（容量の目安 40MB・p95 250ms 未満。REQ-30・REQ-31）

## 承認済みの依存（Rust）

実装前に承認を得た依存の版と、その承認の記録。導入する PR は本表の版で `[workspace.dependencies]` に `=x.y.z` 固定し、承認の記録（「承認を求める際に提示する情報」の 1〜5 と承認日）を本表と下の「承認時に確認した推移的依存」に残して、台帳 `dependency-approvals.json` の `record`・`basis` からそこを指す（[dependency-approval-flow](../../docs/design/dependency-approval-flow.md) の手順 5）。AGENTS.md「依存の追加・更新」は、台帳と本表・推移的依存の節が同じ PR で依存の変更と合っているかを確かめる。台帳を変える PR に `.github/CODEOWNERS` の持ち主の承認は必須でない（2026-12-08 の利用者の決定で ruleset `ledger-approval` を削除した。AGENTS.md「台帳の持ち主」・#774）。承認の記録が本物か（記録どおりの承認が実際にあり、その範囲が今回の変更に及ぶか）は、誰も確かめない（2026-12-08 利用者の決定。自動開発を優先してリスクを受容）。事前の明示承認は変わらず要る。表に無い依存・版の変更は改めて承認を得る。

| crate | 版 | 目的 | 配置する層 | ライセンス | 承認 |
| ----- | -- | ---- | ---------- | ---------- | ---- |
| `serde`（`derive` feature） | `=1.0.230` | 定義ファイル・JSON 入出力の型への読み込み・データ契約の記録型（凍結記録等）の直列化・学習リクエスト / 結果 JSON の型 | 共通コア（TASK-15.3〜15.5・REQ-15）・データ契約（TASK-16.1〜・REQ-16/17。dev-dependency を含む）・学習ワーカー（Rust 側の学習リクエスト / 結果の型。`crates/train`・#177・REQ-18/19） | MIT OR Apache-2.0 | 2026-09-27 オーナー承認（データ契約への配置は 2026-09-28 承認。学習ワーカー層への配置も 2026-09-28 承認）。2026-12-10 に `=1.0.229` から `=1.0.230` への更新を承認〔1.0.229 が crates.io で yank されたため〕 |
| `serde_json` | `=1.0.157` | JSON の読み書き（定義ファイル・CLI の JSON 出力・データ契約のレコード読み込み・学習ワーカーとの JSON 境界） | 共通コア（TASK-15.3〜15.5・REQ-15）・データ契約（TASK-16.1〜・REQ-16）・学習ワーカー（Rust 側の学習リクエスト / 結果の型。`crates/train`・#177・REQ-18/19）・推論ランタイム（直接の依存は dev-dependency のみ〔共有ゴールデンベクタ fixture の読み込み〕。通常の依存の共通コア経由で、推論の 1 件ごとの入力 JSON の解析・判定結果の直列化〔`infer`・`serve`〕にも入る〔配置は変えず経路を明記。2026-12-07・#881〕。`crates/runtime`・#112・REQ-32） | MIT OR Apache-2.0 | 2026-09-27 オーナー承認（データ契約への配置も同日承認。学習ワーカー層への配置は 2026-09-28 承認。推論ランタイム層への配置は Issue #112 コメント 2026-09-29 に承認記録あり）。2026-12-07 に `=1.0.151` から `=1.0.157` への更新を承認〔RUSTSEC-2026-0649・RUSTSEC-2026-0650 の解消〕 |
| `sha2` | `=0.11.0` | 正準化ハッシュ（sha256）の計算。PoC-16 の `shasum` 子プロセス起動を置き換え、OS・外部コマンドに依存させない | 共通コア（TASK-15.5・REQ-15） | MIT OR Apache-2.0 | 2026-09-27 オーナー承認 |
| `unicode-normalization` | `=0.1.22` | 矛盾検出の入力を NFKC 正規化し、学習ワーカー（Python `unicodedata`）の共通正規化規則と一致させる | データ契約（TASK-16.2-2・#42・REQ-16）・推論ランタイム（バイト前処理の NFKC 正規化。`crates/runtime`・TASK-32.1-1・#112・REQ-32） | MIT OR Apache-2.0（crate の表記は旧式の `MIT/Apache-2.0`） | 2026-09-28 オーナー承認（当初 `=0.1.25` で承認し、Unicode 版を学習ワーカーと揃えるため同日 `=0.1.22` へ変更を承認）。推論ランタイム層への配置は Issue #112 コメント 2026-09-29 に承認記録あり |
| `rustix`（`default-features = false`・features `fs`・`alloc`・`std`） | `=1.1.6` | ディレクトリ fd 起点の `openat`（`O_NOFOLLOW`）・`fstat`・`F_GETPATH`。std に openat 相当が無く、`unsafe` の FFI を自前で持たずに、経路の閉じ込めの検証後の差し替え（TOCTOU）を塞ぐため | ガード層（`crates/guard`。TASK-39.4-1・#158・REQ-39。Linux・macOS 限定の target 依存） | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | 2026-09-29 オーナー承認（`std` feature は `rustix::fd` を `std::os::fd` と同一の型にして `File` へ変換するために追加）。2026-11-11 に `=1.1.5` から `=1.1.6` への更新を承認〔RUSTSEC-2026-0486 の解消〕 |
| `libc`（既定 features） | `=0.2.189` | libproc の `proc_pidinfo` と `proc_taskinfo`・`proc_bsdshortinfo` の宣言。setuid の `/bin/ps` が `sandbox-exec` 下で起動できない（#327）ため、macOS の RSS を libproc で直接読む。宣言・構造体の配置を自前の `extern "C"` で再定義しないための選択 | ガード層（`crates/guard`。TASK-39.5-2・#171・#329・REQ-39。macOS 限定の target 依存。`unsafe` は `proc_pidinfo` 呼び出しの 1 関数に限定） | MIT OR Apache-2.0 | 2026-10-01 オーナー承認（rustix の推移的依存として lock に既存の版を直接依存へ昇格。lock の版は不変） |

承認時に確認した推移的依存（2026-09-27 時点の crates.io。証拠種別: 一次情報の調査）:

- `serde`（derive）: `serde_core`・`serde_derive`・`proc-macro2`・`quote`・`syn`（3.0 系）・`unicode-ident`（`(MIT OR Apache-2.0) AND Unicode-3.0`）。`syn` 3.0 系は PoC-16 の lock でも同じ
- `serde_json`: `itoa`・`memchr`（Unlicense OR MIT）・`zmij`（MIT 単独。`ryu` の後継）
- `sha2`: `cfg-if`・`cpufeatures`（Apple Silicon では `libc`）・`digest`・`block-buffer`・`const-oid`（`digest` の依存。Cargo.lock で確認）・`crypto-common`・`hybrid-array`・`typenum`
- いずれも `deny.toml` の許可ライセンスに収まり、C/C++ のネイティブビルド・プリビルドバイナリの自動ダウンロードは確認されなかった
- メンテナンス状況: 最終リリースは `serde` 2026-07-18・`serde_json` 2026-07-20・`sha2` 2026-03-25（いずれも yank なし）
- 配布サイズ・推論レイテンシへの影響: 承認時は「共通コアの定義ファイル読み込みとハッシュ計算に限られ、推論の 1 件あたりの経路には入らない見込み（推定。導入 PR で実測値があれば記録する）」としていたが、3 件とも推論の 1 件ごとの所要時間に入る経路がある（2026-12-07 訂正・#881。承認日・承認元は変えていない）。`serde`・`serde_json` は共通コアの `infer_input`（`InferInput::parse`。`serde_json::from_str` で `serde` の derive の型へ読み込む）による入力 JSON の解析と、判定結果の 1 行の直列化（`JudgmentResult::to_json_line`）に入り、`serve` では要求ごとの解析（`decode_request`）にも入る（2026-09-28 の #217・#202、2026-11-11 の #717 で追加）。`sha2` は推論のスコア計算には入らないが、`infer --input-file` に `--out` を付けると結果の 1 行ごとに sha256 を計算し（#468）、`infer --text` では起動ごとのパッケージの sha256 照合（`serve` に任せる場合の ONNX の照合を含む。#717）が 1 件の所要時間に入る。いずれも配布サイズ・推論レイテンシへの影響は実測していない
- `unicode-normalization`（2026-09-28 承認。証拠種別: 一次情報の調査〔crates.io・GitHub・crate のソース〕）: 推移的依存は `tinyvec`（`Zlib OR Apache-2.0 OR MIT`。`alloc` feature のみ）の 1 件。`build.rs`・C/C++ のネイティブビルド・外部ダウンロード・プリビルドバイナリなし（正規化テーブルは事前生成の静的テーブル）。0.1.22 は 2022-09-16 公開・yank なし、unicode-rs が継続保守。配布サイズへの影響は数十〜百数十 KB 程度（推定）。承認時は「推論の 1 件あたりの経路には入らない」としていたが、推論ランタイムが入力を 1 件ごとに正規化するため、推論の 1 件ごとの所要時間に入る。byte 表現はバイト前処理（`crates/runtime` の `preprocess::normalize_input`。TASK-32.1-1・#283）で NFKC、tokenizer 表現（`qwen2_lora` など）は `tokenizer.json` の `normalizer` が NFC のとき事前分割（`tokenizer::pretokenize::pre_tokenize`。`TokenizerPreprocessor::preprocess` から `encode` 経由）で NFC にかける（2026-12-08 訂正・#886。承認日・承認元・版の選び方は変えていない）。推論レイテンシへの影響は実測していない
- 版は Unicode のバージョンで選ぶ: `unicode-normalization` 0.1.22 は `UNICODE_VERSION = (15, 0, 0)`、学習ワーカーの Python 3.12（`trainer/.python-version`）の `unicodedata.unidata_version` も 15.0.0 で、NFKC の結果が文字単位で一致する（0.1.23 は 15.1.0、0.1.24 は 16.0.0、0.1.25 は 17.0.0 のため採用しない）。両側の Unicode 版が一致することはテストで固定し、Python または本 crate の版を上げる場合は両者の Unicode 版を揃えて改めて承認を得る（2026-09-28 オーナー判断）
- `rustix`（2026-09-29 承認。証拠種別: 一次情報の調査〔`Cargo.lock`・crate のソース〕）: `Cargo.lock` で確定した版は rustix 1.1.5。推移的依存は Linux が `bitflags` 2.13.2・`linux-raw-sys` 0.12.1（既定の linux_raw バックエンドで libc 不要）、macOS が `bitflags`・`libc`（既存の lock 版）・`errno` 0.3.14。Windows 向けの `windows-sys`・`windows-link` は `errno` の target 依存として lock に載るが、guard は Linux・macOS 限定の target 依存のため Windows ではビルドされない。`build.rs` は機能検出のみで、C/C++ のビルドもプリビルドバイナリもない。メンテナンス状況は bytecodealliance 系で継続保守・1.1.5 は yank なし（最終リリース日は未確認。承認元は PR #282 本文）。配布サイズへの影響は数十〜百数十 KB 程度（推定）で、推論の 1 件あたりの経路には入らない
- `rustix` 1.1.6 への更新（2026-11-11 承認。証拠種別: 一次情報の調査〔crates.io API・GitHub の compare・RustSec〕）: RUSTSEC-2026-0486（`rustix::fs` の xattr 系関数が長さ 0 のバッファで未書き込みのバイトを初期化済みと扱う unsound。対象は 1.0.0 以上 1.1.6 未満）の解消。本リポは xattr 系関数を呼んでいない。1.1.6 は 2026-10-27 公開・yank なしで、修正を含む最小の版。新しい推移的依存は無く、`bitflags` の下限が 2.9.2 に上がるだけ（lock の 2.13.2 が満たす）。`build.rs`・ライセンス・MSRV（1.65）は変わらない。`Stat.st_spare`・`Statx.__spare*` が非公開になったが、本リポは参照していない。保守は bytecodealliance。配布サイズ・推論レイテンシへの影響は無い見込み（推定。推論の 1 件あたりの経路に入らない）。承認元は PR #722 本文
- `libc`（2026-10-01 承認。証拠種別: 一次情報の調査〔`Cargo.lock`・crate のソース・crates.io API〕）: 0.2.189 は 2026-07-21 公開・yank なし、rust-lang が保守。推移的依存は無い（`rustc-std-workspace-core` は std 自体のビルド用の optional）。`build.rs` は cfg 検出のみで、C/C++ のビルドもプリビルドバイナリもない。既に rustix 経由でリンクされているため配布サイズの増分はほぼない（推定）。推論の 1 件あたりの経路には入らない
- `serde_json` 1.0.157 への更新（2026-12-07 承認。証拠種別: 一次情報の調査〔crates.io API・RustSec の advisory・1.0.151 と 1.0.157 の crate のソースの差分・`cargo tree`・`Cargo.lock`〕）: RUSTSEC-2026-0649（`Map` から `RawValue` を逆直列化すると JSON の検証が抜ける。対象は 1.0.131 以上 1.0.157 未満）と RUSTSEC-2026-0650（`$serde_json::private::RawValue` を含む入力で入れ子の深さ上限 128 を迂回してスタックがあふれる。対象は 1.0.29 以上 1.0.157 未満）の解消。両 advisory の修正版は 1.0.157 以上で、1.0.157 は修正を含む最小の版かつ crates.io の最新の版。承認元は PR #878 のコミット 3cec9d0 の本文
  - 推移的依存: 1.0.151 から不変。有効な依存は `itoa` 1.0.18・`memchr` 2.8.3・`serde_core` 1.0.229・`zmij` 1.0.23 の 4 件で（`cargo tree -p serde_json@1.0.157 -e normal,build`）、`Cargo.lock` の差分は `serde_json` の `version`・`checksum` だけ。上流の manifest では optional の `foldhash` 0.2 が増え、optional の `indexmap` が `default-features = false` になったが、どちらも `preserve_order` feature 専用で、本リポは既定 features（`std`）だけを使うためビルドされず、lock にも載らない。ライセンス（MIT OR Apache-2.0）・MSRV（1.71）も 1.0.151 から不変
  - ネイティブビルドの有無: `build.rs` あり。1.0.151 からの target の算術幅（`fast_arithmetic`）の cfg 検出に加え、1.0.157 から `OUT_DIR` へ版番号入りの非公開モジュールの Rust ソース 2 個（`private.rs`・`private_test.rs`）を書き出す。C/C++ のビルド・外部コマンド・外部ダウンロード・プリビルドバイナリは 1.0.151 と同じく無い
  - メンテナンス状況: 1.0.157 は 2026-12-07 公開（advisory の公開の翌日）・yank なし・公開者は dtolnay、crates.io の owners は dtolnay と GitHub チーム serde-rs:publish。1.0.151（2026-07-20）以降も 1.0.152〜1.0.154（2026-10）・1.0.155・1.0.156（2026-12-06）と公開が続いている。GitHub リポジトリの活動状況は確認していない
  - 配布サイズへの影響: 無し（根拠: 配布パッケージの容量〔40MB の目安〕は weights・vocab_or_feature_transform・label_table・calibration・metadata の 5 要素で、実行バイナリを含まない）。実行バイナリの増減は計測していない
  - 推論レイテンシへの影響: 有意な影響は無い見込み（推定。実測なし。`make real-machine-check` の C-1〔p95〕は Mac 実機で人が行う手順で、本更新では実行していない）。`serde_json` は共通コアを通じて推論の 1 件ごとの入力 JSON の解析（`infer_input`）と判定結果の直列化に入るが、1.0.151 からのソースの差分は大半が `raw_value`・`preserve_order`・`arbitrary_precision` feature 限定（本リポはいずれも無効）で、既定 features の経路の変更は値の読み飛ばし・`Value` の `Display` の書き込みのまとめ・非有限の `as_f32` などの小さな修正に限られる
- `serde` 1.0.230 への更新（2026-12-10 承認。承認の内容: オーナーが 2026-12-10 に、全リポジトリの脆弱性棚卸しの結果に基づく yank 解消の修正として承認。証拠種別: 一次情報の調査〔crates.io API・crate のソース・`cargo tree`・`cargo metadata`・`Cargo.lock` の差分・GitHub API〕。承認元は PR #908 本文）: 1.0.229 が crates.io で yank されたため、同じ系列の 1.0.230 へ上げる。yank の理由は crates.io の公開 API から取得できず、確認していない。`serde` は `serde_core` を `=` で固定するため、`serde_core`・`serde_derive` も 1.0.229 から 1.0.230 へ同時に上げた（いずれも 1.0.229 は yank 済み・1.0.230 は yank なし）。目的・配置する層・ライセンス・feature は 1.0.229 から不変
  - 推移的依存: 1.0.229 から不変。`serde` の依存は `serde_core`・`serde_derive` の 2 件（`cargo tree -p serde@1.0.230 -e normal,build`）、`serde_derive` の依存は `proc-macro2` 1.0.107・`quote` 1.0.47・`syn` 3.0.6・`unicode-ident` 1.0.26 で、3 crate の manifest の `[dependencies]` 以降は、`serde` が `serde_core` を `=` で固定する版以外に 1.0.229 から差分がない。`Cargo.lock` の差分は `serde`・`serde_core`・`serde_derive` の `version`・`checksum` だけ。ライセンスは `cargo metadata --locked` の実測で 3 crate とも `MIT OR Apache-2.0`（1.0.229 から不変）で、推移的依存のライセンスにも変更はない
  - ネイティブビルドの有無: `serde`・`serde_core` は `build.rs` あり。内容は `rustc --version` の実行による rustc の minor 版の検出（`cargo:rustc-cfg`・`check-cfg` の出力）と、`OUT_DIR` への版番号入りの非公開モジュールの Rust ソース（`private.rs`）の書き出しのみで、1.0.229 も同じ構成。1.0.229 からの `build.rs` の差分は、不要になった古い rustc 向けの cfg 出力の整理。`serde_derive` は `build = false`（proc-macro）。3 crate とも C/C++ のビルド・外部ダウンロード・プリビルドバイナリの取得は無い（`build.rs` 内の URL はコメントのみ）
  - メンテナンス状況: 1.0.230 は 2026-12-08 公開・yank なし（`serde`・`serde_core`・`serde_derive` とも）・公開者は dtolnay、crates.io の owners は dtolnay と GitHub チーム serde-rs:publish。crates.io の最新版は 1.0.230 で、1.0.229（2026-07-18 公開）の次の版。GitHub リポジトリ serde-rs/serde は archived ではなく、最終 push は 2026-12-08（公開と同日）。MSRV は `serde` 1.0.230 が 1.71（1.0.229 は 1.56）。本リポは stable の toolchain（`rust-toolchain.toml`）で、`cargo check --locked` が通ることで確かめた
  - 配布サイズへの影響: 無し（根拠: 配布パッケージの容量〔40MB の目安〕は weights・vocab_or_feature_transform・label_table・calibration・metadata の 5 要素で、実行バイナリを含まない）。実行バイナリの増減は計測していない
  - 推論レイテンシへの影響: 有意な影響は無い見込み（推定。実測なし。`make real-machine-check` の C-1〔p95〕は Mac 実機で人が行う手順で、本更新では実行していない）。`serde` は共通コアの入力 JSON の解析と判定結果の直列化に入るが、更新はパッチ版で、manifest の依存は不変

## 計測用の独立 crate（tools/）

製品の workspace の外に置く計測用の道具の依存の決まり（2026-12-10 利用者の決定）。上の「原則」の `[workspace.dependencies]` への集約と、推移的依存の `locked` への記録の例外。

- 対象: `tools/<名前>/` 配下で、独自の `[workspace]` を持ち `publish = false` の crate。配布パッケージ・推論ランタイムに入らない（REQ-32 の対象外）
- 直接依存: 自社の fandhe-ai 系 crate（`fandhe-ai`・`fandhe-ai-<名前>`）だけを crates.io から同じ版の `=x.y.z` で固定する。git・path・別レジストリ・`[patch]`・`[replace]` は使わない。名前と版は台帳 `dependency-approvals.json` の `cargo_tools` に 1 件ずつ載せ（`tool`・`name`・`version`・`approved_on`・`approved_by`・`record`・`purpose`・`transitive_basis`・`transitive_sha256`）、版の更新は都度利用者の承認を得る。`record` は承認の記録（名前・版・目的・承認日）の置き場所を指し、道具の `tools/<名前>/README.md` の節に置く
- 推移的依存: fandhe-ai 側の審査（fandhe-ai の `.claude/rules/deps-policy.md`）を経た、直接依存の版のタグの fandhe-ai の `Cargo.lock` に揃える。そこから抜いた一覧を `tools/<名前>/fandhe-ai-lock.json`（`source`: タグで固定した `https://github.com/Fandhe-AI/fandhe-ai/blob/v<版>/Cargo.lock`、`packages`: name・version・checksum の組）に置き、CI で外へ取りに行かずに照合する。台帳の `transitive_basis` は同じ URL、`transitive_sha256` は一覧の sha256 にする。一覧の変更は台帳の更新、つまり利用者の承認を要る。fandhe-ai 系の crate は fandhe-ai の lock で path 依存のため一覧に載らず、版がタグと同じことだけを見る（crates.io の公開版は版ごとに不変）
- lock と監査: `Cargo.lock` と道具専用の `deny.toml` を crate の隣にコミットし、`make deny-tools`（advisories・bans・licenses・sources）を CI（`rust-ci-default-features (ubuntu-latest)`）で省略せず回す。`deny.toml` の許可ライセンスは本リポの `deny.toml` を基にし、識別子を足すときは [licensing](./licensing.md) のとおり都度利用者の判断を仰ぐ
- 機械照合: `make check-dependency-approvals` が、独立した workspace であること・直接依存の種類と固定・台帳の記録・`Cargo.lock` の source（crates.io のみ）・推移的依存と一覧の全件一致・一覧の出典と sha256・`deny.toml` の有無を確かめる
- 前例: fandhe-ai の `scripts/bench/framework-compare`（独立 workspace・専用 `deny.toml`・CI での監査）

## 事前学習済み重み・外部データ

- 事前学習済みモデルの重み・語彙・外部データセットの取得・同梱は依存追加と同様にユーザー承認事項とする（ライセンス・配布可否・容量を併せて提示する）。承認の記録の置き場所は [licensing](./licensing.md)「モデル重み・データ」

## subagent への適用

- builder Agent は依存の追加・更新を行わず、`dependency-approvals.json` も独断で編集しない（承認の記録は承認後に main が反映する）。必要と判断した場合は「承認事項」として main へ報告し、main がユーザーに確認する
