# 依存追加時の明示承認フロー

REQ-38・TASK-38.3（#165）。依存の追加・更新・削除は通信を伴う操作（crates.io・PyPI からの取得）で、ユーザーの明示承認を経てから行う（[dependency-policy](../../.claude/rules/dependency-policy.md)）。承認を運用ルールだけに任せず、承認記録を台帳に残し、記録の無い依存変更を機械で止める。根拠は PoC-14・PoC-16 の依存追加運用（すべてユーザー承認済み）。

証拠の種別: 照合ゲートの動作はテストハーネス（合成の変異を加えた pytest）で確認している。2026-12-08 の利用者の決定で ruleset `ledger-approval` を削除したため、台帳を変える PR に `.github/CODEOWNERS` の持ち主の承認は必須でない（AGENTS.md「台帳の持ち主」・#774）。承認の記録が本物か（記録どおりの承認が実際にあり、その範囲が今回の変更に及ぶか）は、機械・自動レビュー・人の誰も確かめない（2026-12-08 利用者の決定。自動開発を優先してリスクを受容）。

## 構成要素

| 要素 | 役割 |
| ---- | ---- |
| `dependency-approvals.json`（リポジトリルート） | 承認台帳。`direct`（manifest に直接書く依存。承認日・承認者・記録の参照・目的・配置する層）と `locked`（lock にだけ現れる推移的依存。根拠）を、`cargo` と `pypi` ごとに持つ。`tools/` の計測用の独立 crate の直接依存は `cargo_tools`（省略可） |
| `scripts/check_dependency_approvals.py` | manifest・lock と台帳を照合する（標準ライブラリのみ・読み取り専用・通信なし）。終了コードは 0（全件承認済み）・10（未承認・固定違反・余分な記録）・64（形式不正）・70（予期しない例外） |
| `make check-dependency-approvals` | 上記の実行口。`make ci` の前提に含まれる。PR の CI では `ci.yml` の `rust-ci-default-features (ubuntu-latest)` が同じスクリプトを直接実行する（2026-12-08 から） |
| lefthook の pre-commit `dependency-approvals` | 依存ファイル・台帳が staged のときに照合する |
| `make deny-tools`（`scripts/deny-tools.sh`） | `tools/` の独立 crate を各自の `deny.toml` で cargo deny にかける。PR の CI では `rust-ci-default-features (ubuntu-latest)` が実行する |
| `trainer/tests/test_dependency_approvals.py` | 実リポジトリの照合と、未承認・範囲指定・git source・台帳破損などの陰性対照。python-ci（`make py-ci`）で main への push ごとに実行する（2026-12-08 から python-ci は PR で実行しない） |

## 照合する内容

- Rust: ルート `[workspace.dependencies]` は `=x.y.z` の完全固定で、`cargo.direct` に記録があること。path 依存は実在するメンバーのパスと package 名に一致すること。メンバー crate とルート manifest 自身の `[dependencies]` 等は `workspace = true` のみ。manifest の直接依存が lock に同じ版で現れること（`missing_in_lock`）。`Cargo.lock` の crates.io パッケージは台帳（direct と locked）に (name, version) があること。git・別レジストリは拒否する。内部 crate（lock に source が無い）の追加は台帳の更新が要らない
- Rust の配置層と機能: メンバー crate（`crates/<層>`）の依存は、台帳 `cargo.direct[].layers` にその層が含まれること（dev-dependencies のみの利用は `<層>(dev)` でも可。記録の無い層での利用は `unapproved_layer`）。ルートの `features`・`default-features` は台帳の `features`・`default_features` と一致すること（`feature_mismatch`）。メンバー側の features・default-features・optional による上書きは拒否する
- Python: `pyproject.toml` の依存は `name[extras]==x.y.z` のみで、extras は台帳 `pypi.direct[].extras`（PEP 685 正規化）と一致すること（`extras_mismatch`）。`pypi.direct` に記録があること。 `[build-system].requires` も同じ規則で固定と記録を照合する（uv.lock には現れないため lock 照合は対象外）`uv.lock` の PyPI パッケージは台帳に (name, version) があること
- Python の走査対象は `[project].dependencies`・`optional-dependencies`・`[dependency-groups]`（`include-group` は参照先の実在を確認）・`[tool.uv].dev-dependencies`。PEP 508 の環境マーカーは構文のみ受理する（承認照合は名前・版・extras）。未知の `[tool.uv]` キー・`dynamic` の依存・解釈できない形式は `invalid_input`（exit 64）。配置層は manifest のディレクトリ名（trainer 層）が台帳 `layers` に含まれること（dev は `trainer(dev)`・build-system は `trainer(build)` でも可。`unapproved_layer`）
- `tools/` の計測用の独立 crate: 独自の `[workspace]` と `publish = false` を持つこと（`tool_not_isolated`）。直接依存は fandhe-ai 系だけ（`tool_dependency_not_allowed`）で `=x.y.z` 固定、`cargo_tools` に (tool, name, version) の記録があること。直接依存は同じ版であること（`tool_version_mismatch`）。`Cargo.lock` は crates.io だけで直接依存を含み、隣に `deny.toml` があること（`tool_missing_deny_config`）。推移的依存は、タグの fandhe-ai の `Cargo.lock` から抜いた一覧 `fandhe-ai-lock.json`（`tool_missing_transitive_list`）と name・version・checksum が全件一致し（`unapproved_transitive`）、一覧の出典がその版のタグで（`transitive_list_source_mismatch`）、一覧の sha256 が台帳の `transitive_sha256` と一致すること（`unapproved_transitive_list`）（[dependency-policy](../../.claude/rules/dependency-policy.md)「計測用の独立 crate（tools/）」）
- 台帳にだけ残った記録（削除・版の変更の取りこぼし）も失敗とする

## 手順

1. builder は依存の追加・更新・削除の必要が生じたら、実行せずに main へ「承認事項」として報告する（builder は依存も台帳も独断で変更しない）
2. main が承認に必要な 5 項目（名前と版・目的・配置する層 / ライセンス / メンテナンス状況 / 推移的依存とネイティブビルドの有無 / 配布サイズ・レイテンシへの影響）をユーザーに示す
3. ユーザーが明示的に承認する。承認前には `cargo add`・`cargo update`・`uv add`・`uv lock`・`uv sync --upgrade` など通信を伴う操作を実行しない
4. 承認後に操作を実行する（通信は承認の範囲に限る）
5. `Cargo.toml`・`pyproject.toml`・lock の変更と同じコミットで、`dependency-approvals.json`（`direct` は承認日・`record`、推移的依存は `locked` の `basis`）と承認の記録（5 項目と承認日）を更新する。記録の中身は台帳の `record`・`basis` が指す先に置く（Rust の直接依存は dependency-policy.md の「承認済みの依存」表、推移的依存は同じ文書の「承認時に確認した推移的依存」。Python は `record`・`basis` に書いた `trainer/pyproject.toml` 冒頭コメントなど）。AGENTS.md「依存の追加・更新」は、台帳と記録が同じ PR で依存の変更と合っているかを確かめる
   - 台帳を変える PR に `.github/CODEOWNERS` の持ち主の承認は必須でない（2026-12-08 の利用者の決定で ruleset `ledger-approval` を削除した。それまでは持ち主の承認を必須にしていた）。台帳の `record`・`basis` が指す承認の記録が本物か・今回の依存・版・配置する層に及ぶかは、誰も確かめない（2026-12-08 利用者の決定。自動開発を優先してリスクを受容）。手順 3 の明示承認は変わらず要る
6. `make check-dependency-approvals` と `make ci` を通す。PR では `ci.yml` の `rust-ci-default-features (ubuntu-latest)` が同じ照合を実行する

## PR チェックリスト（依存に触れる PR の本文に貼る）

```text
- [ ] 承認を得た（名前・版・目的・配置する層・ライセンス・保守状況・推移的依存・サイズ / レイテンシ）。承認の記録は台帳の record・basis が指す先（dependency-policy.md の表・推移的依存の節など）に残した
- [ ] 承認前に通信を伴う操作（cargo update・uv lock 等）を実行していない
- [ ] dependency-approvals.json の direct / locked（tools/ の独立 crate は cargo_tools と、推移的依存の一覧 fandhe-ai-lock.json の sha256）を更新した（record・basis は実在の記録を指す）
- [ ] Cargo は =x.y.z・Python は ==x.y.z の完全固定で、lock をコミットした
- [ ] make check-dependency-approvals と make ci が通る
- [ ] 証拠の種別（テストハーネス / 実機）を記した
```

## 限界

- 通信なしの契約: 照合は `uv run --no-project --offline`（プロジェクトの同期・解決をしない。Python 本体が未導入ならダウンロードせず失敗）で実行する。`uv run --locked` は環境未構築時に同期（通信）しうるため使わない
- lefthook の pre-commit は index（staged）の内容を一時ディレクトリへ書き出して照合する。作業ツリーだけを直して通すことはできない。最終の強制は CI（PR は `rust-ci-default-features (ubuntu-latest)`、main への push は python-ci も）。Python 側も `pyproject.toml` の直接依存が `uv.lock` に同じ版で現れることを照合する

- 台帳を同じ PR で書き換えれば照合は通る。承認の記録が本物かは誰も確かめない（2026-12-08 利用者の決定。自動開発を優先してリスクを受容）。同日に ruleset `ledger-approval` も削除した（AGENTS.md「台帳の持ち主」）
- Makefile の lint ツール（markdownlint・yamllint・cargo-deny・uv 等）の固定版は照合の対象外
- `.claude/settings.json` の permissions・PreToolUse hook で `cargo add` や `uv add` を実行前に確認させる案は、権限の変更にあたるため本 Issue の範囲外（ユーザー判断）
