# CLAUDE.md

## Overview

用途専用の小型ローカル判定モデルを作成・評価するツールの実装リポジトリ。利用者が用意した選択肢（ラベル）・入出力構造・学習データ・独立した評価データから、数十 MB 以下を志向する判定モデルを作り、Claude Code・Codex などから CLI＋JSON（ローカル MCP を含む）で呼び出せるようにする。

- **本リポは public**。仕様（ビヘイビア定義）の SSOT は private リポ [fandhe-edge-model-spec](https://github.com/Fandhe-AI/fandhe-edge-model-spec)（`docs/spec` submodule の `04-behavior/`。旧要件 REQ-15〜41 は `archive/04-requirements.pre-behavior.md` に保存）。spec の内容は本リポに載せてよいが、REQ-n・TASK-n を併記して SSOT へ辿れるようにする（[spec-reference](.claude/rules/spec-reference.md)）
- 実装方針の要点は README「実装方針（要点）」を参照（薄い統合ツール・推論は学習に依存しない・モデルの種類の選択口・評価契約・入力表現は kind ごとに選べる（既定 byte。REQ-41・M12）・ローカル完結・共通コアは Rust 中心）
- 評価契約（評価データの凍結とハッシュ不変・有意性判定・終了コード 7 種など）はコードが破ってはならない不変条件（[evaluation-contract](.claude/rules/evaluation-contract.md)）
- 依存は最小・完全固定・ユーザー承認制。通信を伴う操作もユーザー承認後（[dependency-policy](.claude/rules/dependency-policy.md)）。ライセンスは `MIT OR Apache-2.0`（[licensing](.claude/rules/licensing.md)）
- **実装の着手はユーザーの明示指示を経てから**行う。タスク定義は spec の `05-tasks.md`（TASK-15.1〜41.12。6 層の対応は「実装計画の詳細」節）、マイルストーンは `06-roadmap.md`（M6〜M12。初期スコープは M6〜M10、その後に M12〔REQ-41〕）。v1・v2（REQ-1〜14）は凍結済みで対象外
- 進捗・ステータスは本ファイルに逐次記録しない（Issue で管理する）

## Repository Structure

Rust の crate は `crates/<name>/` の 1 階層に置く。各ディレクトリ・ファイルの詳しい中身（実装済みの範囲と REQ-n・TASK-n・Issue）は [repo-structure](.claude/rules/repo-structure.md)（該当するファイルを読む・書くと読み込まれる）。
<!-- update-docs:tree-details .claude/rules/repo-structure.md -->

```text
fandhe-edge-model/
├── CLAUDE.md / README.md / AGENTS.md   # Claude 運用方針 / 概要・実装方針・環境構築 / PR 自動レビューの規程
├── LICENSE-MIT / LICENSE-APACHE        # MIT OR Apache-2.0
├── Cargo.toml / Cargo.lock / rust-toolchain.toml / deny.toml  # workspace・依存ロック・toolchain・cargo-deny
├── Makefile / scripts/                 # 開発タスクの薄い入口と実体（`make help`）
├── dependency-approvals.json / unsafe-allowlist.json  # 依存・unsafe の承認台帳（機械照合）
├── lefthook.yml / commitlint.config.mjs / lint 設定    # git hooks・コミット規約・lint-docs
├── crates/                             # core・data・train・eval・runtime・guard・cli（層ごとの crate）
├── trainer/                            # 学習ワーカー（Python・uv・MLX）
├── tools/                              # 計測用の独立 crate（製品の workspace 外）
├── plugin/ / .claude-plugin/           # Claude Code プラグイン（skill judge）と marketplace 定義
├── fixtures/                           # 層をまたいで共有するテストデータ
├── docs/design/ / docs/spec/           # 設計・手順書 / spec submodule（private）
├── .github/workflows/                  # ai-review・ci・python-ci・update-external・main-red-notify・release
└── .claude/ / .agents/skills/          # agents・rules・skills・workflows・hooks
```

## 委譲方針（必読）

main セッションはオーケストレーションに徹し、調査・実装・レビューは subagent へ委譲してコンテキスト消費を抑える。詳細は [delegation](.claude/rules/delegation.md)（調査）・[delegation-impl](.claude/rules/delegation-impl.md)（実装）を参照。`docs/spec` は 1 ファイルが数百 KB 規模のため main で通読せず、explorer に REQ-n / TASK-n を指定して抜粋させる。

## Sub-agents

一覧・model・役割は `.claude/agents/<category>/<name>.md` の frontmatter を参照。

## Rules

ルールの一覧と内容は `.claude/rules/`、「常時」は起動時に読み込まれ、それ以外は frontmatter の `paths:` に合うファイルを読む・書くときだけ読み込まれる（各ファイルの frontmatter を参照）。依存の追加・更新、重み・データの取得、ライセンスの判断の前には、該当ファイルを触る前でも [dependency-policy](.claude/rules/dependency-policy.md)・[licensing](.claude/rules/licensing.md) を読む。

## Current Skills

`npx skills add`（Fandhe-AI/agent-cli-skills・Fandhe-AI/agent-reference-skills）で導入済み。ロックは `skills-lock.json`。

- **ワークフロー系**: create-commit / create-pr / create-issue / create-issue-tree / create-plan / implement-issue / implement-issue-tree / implement-review / implement-review-pr / update-issue-tree / update-docs / comment-code / manage-worktrees / dev-principles
- **メンテ系**: init-claude / update-claude / contribute-skill / setup-repo-guards
- **リファレンス系**: rust / make / github-docs / commitlint / lefthook / editorconfig / anthropic-claude-code / openai-codex / fandhe-ai / fandhe-backend / fandhe-db / fandhe-frontend

## Conventions

- **ローカル検証**: `make fmt-check`・`make lint`・`make test`（学習ワーカーは `make py-ci`。まとめて `make ci`）を通してからコミットする（[ci](.claude/rules/ci.md)）。環境診断は `make doctor`。Makefile の `skip:` を検証済みと扱わない。ビルド・テストは `docs/spec` 抜きで成立させる
- **日本語**: やりとり・報告・コミット説明文・コード内コメントは日本語（プログラム出力文字列・JSON は英語）
- **Conventional Commits**: `--no-verify` 禁止
- **セキュリティレビュー**: PR 作成前に OWASP Top 10＋ガード層（REQ-39）・ローカル完結（REQ-38）を確認
- **ユーザー承認フロー**: 実装の着手 / 依存の追加・更新 / 通信を伴う操作 / 重み・データの取得 / `unsafe` の新規追加 / ライセンス判断 / 評価契約・入出力契約の変更 / GPU を長時間占有する学習 / Issue 起票 / 既存ファイル上書き / implement-issue の実装開始（計画承認後）は必ずユーザー承認を経る
- **spec 参照**: `docs/spec` の内容を引用・要約する際は REQ-n・TASK-n・M-n・PoC-n を併記する。`docs/spec` は本リポから編集しない
- **implement-issue-tree**: `.claude/workflows/implement-issue-tree.js`（相対 symlink）を named workflow として利用できる
- **[worktree](.claude/rules/worktree.md)**: worktree を作成・削除・棚卸しする前に必ず読む（`paths:` 付き。置き場は `_/worktrees/`、操作は `manage-worktrees`）
- **開発原則**: 設計・実装・レビュー・デバッグで判断に迷ったら、`dev-principles` の索引から場面に合う原則を選び、`references/<群>.md` の該当節だけを読む（本書と rules の規約が優先）

## hooks（settings.json）

SessionStart のリマインダーと PostToolUse の自動整形（rustfmt・ruff）は `.claude/settings.json` を参照。
