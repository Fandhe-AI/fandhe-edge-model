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

main セッションはオーケストレーションに徹し、調査・実装・レビューは subagent へ委譲してコンテキスト消費を抑える。詳細は [delegation](.claude/rules/delegation.md)（調査）・[delegation-impl](.claude/rules/delegation-impl.md)（実装）を参照。`docs/spec` は 1 ファイルが数百 KB 規模のため main で通読せず、explorer に REQ-n / TASK-n を指定して抜粋させる。 パス別の委譲先は delegation.md「パスベース切り替え表（調査）」・delegation-impl.md「パスベース委譲マッピング（実装）」、model の配分は delegation.md「model 配分」。

## Sub-agents

| カテゴリ | subagent_type | model | 役割 |
| -------- | ------------- | ----- | ---- |
| research | explorer | sonnet | コードベース・spec 横断調査（spec は抜粋参照） |
| research | reference-researcher | sonnet | 外部仕様・依存候補・統計手法の調査 |
| implement | core-builder | sonnet | 共通コア（定義ファイル・判定型・正準化ハッシュ） |
| implement | data-builder | sonnet | データ契約（検査・分割と凍結・来歴・読み取り専用配置） |
| implement | trainer-builder | sonnet | 学習ワーカー・選択口・ジョブ管理（Rust / Python） |
| implement | evaluator-builder | sonnet | 評価器（指標・有意性・再現性・独立性・回帰） |
| implement | runtime-builder | sonnet | 配布パッケージ・学習非依存の推論ランタイム |
| implement | adapter-builder | sonnet | CLI 7 工程・TUI・MCP / Codex・ガード層 |
| implement | infra-builder | sonnet | workspace・CI・deny・Makefile・lefthook・lint 設定・scripts |
| testing | test-runner | sonnet | テスト実行と失敗解析（評価契約・決定性・実機前提の区別） |
| quality | reviewer | sonnet | 層の境界・評価契約・入出力契約・規約準拠のレビュー |
| quality | security-auditor | sonnet | ガード層・逆シリアル化・ローカル完結・MCP・OWASP 監査 |
| quality | linter | haiku | rustfmt / clippy / cargo deny / lint-docs（ruff）の機械的確認 |
| docs | docs-writer | haiku | README・CLAUDE.md・AGENTS.md・docs/design・.claude/ 更新 |

## Rules

「常時」は起動時に読み込まれる。それ以外は frontmatter の `paths:` に合うファイルを読む・書くときだけ読み込まれる。依存の追加・更新、重み・データの取得、ライセンスの判断の前には、該当ファイルを触る前でも dependency-policy.md・licensing.md を読む。

| ファイル | 内容 | 読み込み |
| -------- | ---- | -------- |
| [delegation.md](.claude/rules/delegation.md) | 調査フェーズの委譲原則・パスベース切り替え・spec の抜粋参照 | 常時 |
| [delegation-impl.md](.claude/rules/delegation-impl.md) | 実装フェーズの委譲マッピング（6 層）・標準フロー・着手条件（明示指示・人間担当タスク・通信・GPU） | 常時 |
| [coding-rust.md](.claude/rules/coding-rust.md) | Rust 規約（層の境界・推論の学習非依存・型設計・外部入力・数値と決定性・unsafe・テスト） | `**/*.rs`・`**/Cargo.toml` |
| [coding-python.md](.claude/rules/coding-python.md) | Python 規約（学習ワーカー限定・Rust との JSON 境界・ruff / pytest / uv・安全でない読み込みの禁止） | `**/*.py`・`trainer/**` |
| [security.md](.claude/rules/security.md) | 秘密情報・ガード層（REQ-39）・ローカル完結（REQ-38）・MCP・OWASP Top 10 | 常時 |
| [japanese-style.md](.claude/rules/japanese-style.md) | 日本語出力スタイル | 常時 |
| [conventional-commits.md](.claude/rules/conventional-commits.md) | Conventional Commits 詳細規約（type / 6 層に対応する scope 一覧） | 常時 |
| [code-comment-style.md](.claude/rules/code-comment-style.md) | コメント規約（役割・契約・理由を短く。経緯は書かない） | コードのファイル（`*.rs`・`*.py`・`*.sh` など） |
| [out-of-scope-tracking.md](.claude/rules/out-of-scope-tracking.md) | スコープ外事項の Issue 追跡フロー | 常時 |
| [pr-scope.md](.claude/rules/pr-scope.md) | PR の大きさのやんわりした指針（目的・+300 行 / 1 時間の目安・同じ PR に入れる守りと後へ回せる守り・ルール変更の先行） | 常時 |
| [spec-reference.md](.claude/rules/spec-reference.md) | **リポ固有**: spec（SSOT）の参照・ID 併記・編集禁止・証拠種別の維持 | 常時 |
| [evaluation-contract.md](.claude/rules/evaluation-contract.md) | **リポ固有**: 評価契約の不変条件（凍結・ハッシュ・有意性・終了コード・推論一致・決定性） | `crates/**`・`trainer/**`・`fixtures/**` |
| [dependency-policy.md](.claude/rules/dependency-policy.md) | **リポ固有**: 依存最小・推論の学習非依存・完全固定・ユーザー承認制・通信の承認 | 依存の定義ファイル・lock・台帳・`deny.toml`・`tools/**` |
| [licensing.md](.claude/rules/licensing.md) | **リポ固有**: MIT OR Apache-2.0・コピーレフト禁止・重み / データのライセンス確認 | 依存の定義ファイル・lock・`deny.toml`・`LICENSE-*`・`fixtures/**` |
| [ci.md](.claude/rules/ci.md) | **リポ固有**: ローカルゲート・CI 構成（有効化条件）・実機前提テストの扱い | 常時 |
| [ci-pipeline.md](.claude/rules/ci-pipeline.md) | **リポ固有**: CI の各 workflow の構成・発火条件・ruleset の必須チェック・ai-review の autoMerge 宣言 | `.github/**`・`scripts/ci-docs-only.sh` |
| [git-hooks.md](.claude/rules/git-hooks.md) | **リポ固有**: lefthook の時間予算・CI と重複する検査を置かない方針・明示的な例外（承認台帳の照合等） | `lefthook.yml` |
| [makefile.md](.claude/rules/makefile.md) | **リポ固有**: Makefile は薄い入口・scripts/ 規約・ターゲット追加手順・check / fix / clean の契約 | `Makefile`・`scripts/**` |
| [github-actions.md](.claude/rules/github-actions.md) | **リポ固有**: runner 方針・必須チェック名の維持・発火条件と paths の書き方・ジョブ追加チェックリスト・キャッシュ方針（上限 10GB・キー設計・保存条件）・所要時間の実測 | `.github/workflows/**` |
| [repo-structure.md](.claude/rules/repo-structure.md) | **リポ固有**: 各ディレクトリ・ファイルの役割と実装済みの範囲（CLAUDE.md の木の詳細） | `crates/**`・`trainer/**`・`scripts/**`・`fixtures/**`・`docs/design/**` など |

## Current Skills

`npx skills add`（Fandhe-AI/agent-cli-skills・Fandhe-AI/agent-reference-skills）で導入済み。ロックは `skills-lock.json`。

- **ワークフロー系**: create-commit / create-pr / create-issue / create-issue-tree / create-plan / implement-issue / implement-issue-tree / implement-review / implement-review-pr / update-issue-tree / update-docs / comment-code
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

## hooks（settings.json）

- **SessionStart**: 日本語・委譲・Conventional Commits・`--no-verify` 禁止・spec 参照（ID 併記・抜粋参照）・評価契約・推論の学習非依存・依存 / 通信の承認制・実装着手条件・GPU 占有のリマインダーを表示
- **PostToolUse**（Edit|Write）: `*.rs` 編集後に rustfmt で自動整形（edition はルート `Cargo.toml` から取得し、未作成時は 2024）。`*.py` 編集後に `ruff format` で自動整形。jq / rustfmt / ruff 未導入時は何もしない。整形失敗で作業を止めない
