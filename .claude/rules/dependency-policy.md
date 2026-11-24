# 依存管理規約（リポ固有）

## 原則

- **依存最小方針**: 共通コアと推論ランタイムは最小に保ち、外部依存は必要なものに限る。PoC-16 の Rust コアは `ort`・`unicode-normalization`・`serde`・`serde_json` の 4 件で成立している（`04-requirements.md` L107 付近）
- **推論は学習に依存しない**: 推論ランタイム・配布パッケージに学習側の依存（Python・MLX・学習用 crate）を持ち込まない。Python・MLX が PATH に無い `env -i` 環境でも推論が成功すること（REQ-32）
- **完全固定**: Rust は `Cargo.toml` で `=x.y.z` の完全固定（`^`・`~`・範囲指定は禁止）。workspace 共通依存は `[workspace.dependencies]` に集約する。Python は `pyproject.toml` で `==x.y.z` 固定し、lock ファイルをコミットする
- **ユーザー承認制**: 依存の追加・更新・削除は必ずユーザーの明示承認を経てから行う
- **承認記録の台帳と機械照合**: 承認記録は `dependency-approvals.json` に残し、`make check-dependency-approvals`（`make ci`・lefthook pre-commit・python-ci の pytest）が manifest・lock と照合して、記録の無い依存変更を fail-closed で止める（REQ-38・TASK-38.3・#165。手順とチェックリストは [dependency-approval-flow](../../docs/design/dependency-approval-flow.md)）
- **通信はユーザー承認後**: 依存・モデル重み・データセットの取得など通信を伴う操作は、明示承認を経てから実行する。推論・学習・評価の実行時に本ツール起因の通信を発生させない（REQ-38）

## 承認を求める際に提示する情報

1. パッケージ名・バージョン（`=x.y.z` / `==x.y.z`）・目的（なぜ自作でなく依存か）・配置する層（推論側か学習側か）
2. ライセンス（[licensing](./licensing.md) の許可範囲に収まること）
3. メンテナンス状況（最終リリース日・リポジトリの活動状況）
4. 推移的依存の概要（大量の間接依存・ネイティブビルド（C/C++）・プリビルドバイナリの自動ダウンロードを引き込まないか）
5. 配布サイズ・推論レイテンシへの影響（容量の目安 40MB・p95 250ms 未満。REQ-30・REQ-31）

## 承認済みの依存（Rust）

承認済みの依存の表と「承認時に確認した推移的依存」の正本は [docs/design/approved-dependencies.md](../../docs/design/approved-dependencies.md)（2026-11-24 に本節から移設。レビュー環境から `.claude/` は読めないため）。表に無い依存・版の変更は改めて承認を得る。承認後、表と `dependency-approvals.json` を同じコミットで更新する

## 事前学習済み重み・外部データ

- 事前学習済みモデルの重み・語彙・外部データセットの取得・同梱は依存追加と同様にユーザー承認事項とする（ライセンス・配布可否・容量を併せて提示する）

## subagent への適用

- builder Agent は依存の追加・更新を行わず、`dependency-approvals.json` も独断で編集しない（承認の記録は承認後に main が反映する）。必要と判断した場合は「承認事項」として main へ報告し、main がユーザーに確認する
