# CI・ローカル検証規約（リポ固有）

## ローカルゲート（コミット・PR 前）

```bash
make fmt-check   # cargo fmt --all --check
make lint        # cargo clippy --workspace --all-targets -- -D warnings
make test        # cargo test --workspace
make py-ci       # 学習ワーカー（trainer/）: ruff format --check・ruff check・pytest
make test-trainer-integration  # 実 trainer を Rust から起動する結合テスト（#[ignore] 分離分。issue #258）
make check-dependency-approvals  # 依存の承認台帳と manifest・lock の照合（REQ-38・TASK-38.3・#165。PR は rust-ci-default-features (ubuntu-latest) が直接実行、main への push は pytest 経由で python-ci も実行）
make check-unsafe-allowlist  # allow(unsafe_code) の出現箇所と unsafe-allowlist.json の照合（REQ-39・#335。PR は rust-ci-default-features (ubuntu-latest) が直接実行、main への push は pytest 経由で python-ci も実行）
make deny-tools  # tools/ の計測用の独立 crate を各自の deny.toml で cargo deny（対象が無ければ skip。PR は rust-ci-default-features (ubuntu-latest) が実行）
make ci          # 上記 + lint-docs + check-workspace-manifest + deny を一括実行
make doctor      # 環境診断のみ（何も導入しない）
```

- テストは変更のたびに全件実行し、失敗・警告を 1 件でも残したまま進めない（fail-closed）
- lefthook のフックは CI と重複する重い検査（clippy・test・ruff check・pytest）を実行しない（pre-push は置かない）。上記のローカルゲートはフックに頼らず手で実行する（[git-hooks](./git-hooks.md)）
- `Cargo.toml`・メンバー crate・`deny.toml` が欠けている場合、cargo 系ターゲットは Makefile 側で `skip:` を表示してスキップされる（HAS_CARGO / HAS_MEMBERS / HAS_DENY）。TASK-15.2 以降はいずれも揃っているため実行される。スキップを「検証済み」と報告しない
- 学習ワーカー（Python）の ruff / pytest は `make py-ci` として `make ci` に組み込み済み（[coding-python](./coding-python.md)）。`trainer/pyproject.toml` が無い場合は `skip:` になるが、CI（python-ci.yml。main への push で実行）は `trainer/` の欠落を失敗として扱う

## CI の構成

- `.github/workflows/ci.yml`: lint-docs（Fandhe-AI/actions）・rust-ci（fmt / clippy / test / deny を OS の matrix。PR は ubuntu-latest だけ、main への push・`workflow_dispatch` は 3 OS）・rust-ci-default-features（同じ matrix）・集約ジョブ `ci-complete`。稼働中（`workflow_dispatch`・main 向けの `pull_request`・main への `push` で発火。push には `paths` / `paths-ignore` を付けず、変更ファイルによらず全体を検査する〔Fandhe-AI/actions#227〕。`concurrency` は組織の標準形の group で、PR は新しい実行が古い実行を打ち切り、main の push は打ち切らない〔実行中の 1 本 + 最新の 1 本の待ち〕）。PR の CI は ubuntu だけで、macOS・Windows は main への push で検証する（2026-12-08 の組織の決定。macOS・Windows の待ちで PR がマージできなくなっていたため。matrix の `os` をイベントで切り替え、PR には macOS・Windows の leg を作らない。[github-actions](./github-actions.md)「発火条件」の「PR の OS」）。実行に影響しないファイル（`.claude/`・`.agents/`・`docs/` など）のみの PR は、`rust-ci`・`rust-ci-default-features` の重いステップを Fandhe-AI/actions の `changed-paths` の判定で省略し（`cargo deny` は省略しない）、ジョブ自体は成功で報告する（対象のパスは [github-actions](./github-actions.md)「発火条件」）。集約ジョブ `ci-complete` に加え、各ジョブの check も個別に必須チェックへ登録している（下の ruleset の項）
- `.github/workflows/release.yml`: crates.io 公開。`workflow_dispatch` のみで、Fandhe-AI/actions の共通ワークフロー `crates-release.yml` を 40 桁の SHA で固定して呼ぶ（入力の検証・承認 SHA の照合・検証ビルド・既公開の確認・公開・公開後の照合は共通側）。認証は org secret `CARGO_REGISTRY_TOKEN`（`auth: token`）。**全 member が `publish = false` のため公開対象は 0 件**で、`crate: all`（`workspace: true`）で実行しても package ジョブの対象の解決が `no publishable package found in the workspace` で失敗する（fail-closed）。手順: main から `mode: dry-run-only` で実行し、公開するときは承認したコミットの 40 桁 SHA（`gh api repos/Fandhe-AI/fandhe-edge-model/commits/main --jq .sha`）を `expected_sha` に入れて同じコミットの main から `mode: publish` で実行する。environment `crates-io-release`（required reviewers・deployment branch policy は main のみ）は未作成のため、公開対象を足す前にオーナーが作る
- `.github/workflows/python-ci.yml`: 稼働中（main への `push` と `workflow_dispatch` だけで発火し、PR では実行しない。2026-12-08 の組織の決定。PR で mlx・ruff・pytest・`make test-trainer-integration` が走らないことは受容済み）。学習ワーカーの `make py-ci` を macos-15（arm64。MLX の wheel と出力先の拡張 ACL 検査が macOS 前提）で実行する。あわせて Rust から実 trainer を起動する結合テスト `make test-trainer-integration`（`crates/train/tests/real_trainer.rs`。`#[ignore]` で既定の `make test` から分離し、uv venv・MLX が無い `rust-ci` では `ignored` になる。issue #258）も実行する（`ci-complete` への統合は検討中）。main への `push`（`branches: [main]`）では省略せず全ステップを実行する（Fandhe-AI/actions#227。`main-red-notify.yml` の `notify-python` が監視する。`concurrency` は打ち切らない）。`scripts/ci-docs-only.sh` の PR 向けの省略の判定は残しているが、PR で発火しないため現在は使われない
- `.github/workflows/ai-review.yml`・`update-external.yml`: 稼働中（ai-review は `Fandhe-AI/actions` の `ai-review-multi.yml` を `@latest` で呼び、codex と antigravity が provider ごとの self-hosted の専用 runner でレビューする。preflight / post_feedback / gate は、`ubuntu-latest` か、別枠の限定許可の light-public〔`gha-light-public`。承認済み 2026-12-09。wrapper の `post-feedback-runner`・`gate-runner` だけ。[github-actions](./github-actions.md)「runner 方針」〕。資格情報は各 provider の runner 内から読むため Actions 変数・secret の設定は要らない。`update-external.yml` が生成する日次同期 PR〔`chore/skills-update-*`・`chore/submodule-update-*` ブランチ〕も `skip-branch-prefixes` でスキップし、指摘は取り込み元の上流リポジトリで扱う）
- `.github/workflows/main-red-notify.yml`: 稼働中。`ci.yml`（name `CI`。job `notify`）と `python-ci.yml`（name `Python CI`。job `notify-python`）の完了を `workflow_run` で受け、main への push の最新の run が success 以外なら Issue を起票し、success なら close する（Fandhe-AI/actions の `main-red-issue`）。監視する workflow の ID は `if` と `workflow-id` に固定で書いているため、`ci.yml` の改名・作り直しで ID が変わったら書き換える。`ci.yml` の push は変更ファイルによらず必ず起動する（`paths-ignore` を付けない。Fandhe-AI/actions#227）。`python-ci.yml` の push も paths を付けずに必ず起動する。Issue は workflow ごとに 1 件。main への push の run は打ち切らず（実行中の 1 本 + 最新の 1 本の待ち）、待っている run がさらに新しい push に置き換えられると `cancelled` になるが、判定は最新の run だけで行うため、置き換えられた run では通知しない（`main-red-issue/README.md`）。`workflow_run` は main の版だけが動き、PR の HEAD に check を報告しないため、必須チェックには含めない
- ruleset `main-protection` の必須チェック（13 件）: `ai-review / ai-review-gate`・`ci-complete`・`lint-docs / *`（5 件）・`rust-ci (ubuntu-latest) / *`（5 件）・`rust-ci-default-features (ubuntu-latest)`（1 件）（すべて GitHub Actions に束縛）。macOS・Windows の check（`rust-ci (macos-latest|windows-latest) / *`・`rust-ci-default-features (macos-latest|windows-latest)`）と `python-ci` は PR に報告されないため必須に入れない（2026-12-08 に外した）。PR HEAD に報告される check をすべて必須にしているのは、implement-issue-tree の自動マージのゲート（required に含まれない check が 1 件でもあればマージを辞退する）を通すため（2026-09-27 オーナー判断）。例外は ai-review の provider ごとの check（`ai-review / codex|antigravity|local-llm / *`）だけで、必須は集約ジョブ `ai-review / ai-review-gate`（integration_id 15368）1 本とし（オーナー決定 2026-12-06・12-07）、provider 別は必須に入れない（provider の追加・削除は `Fandhe-AI/actions` 側の変更だけで起き、列挙すると追随のたびに ruleset の PUT が要るため。gate は `needs` で集約する codex・antigravity が通り、かつ local LLM が完走して P0/P1 の指摘を出していないときに成功する。local LLM の時間切れ・接続不可・失敗などは未実施として通す）。provider 別を必須に足して G0 を通す運用には戻さず、implement-issue-tree の args `coveredChecks` で宣言する（下の「ai-review の autoMerge 宣言」）。`lint-docs / *`・`rust-ci (ubuntu-latest) / *` は Fandhe-AI/actions（`@latest`）の reusable workflow 側のジョブ名に由来するため、上流でジョブ名が変わると旧名の必須チェックが報告されずマージがブロックされる。その場合は ruleset を新しい check 名へ更新する。implement-issue-tree の自動マージ（`autoMerge: true`）は PR HEAD に報告される全チェックの必須化を前提とするため、チェックを追加・改名する workflow 変更では、マージ前に ruleset を新しいチェック名へ更新する
  - ai-review の autoMerge 宣言: implement-issue-tree の autoMerge G0 は PR HEAD の全 check-run が required であることを要求するが、Fandhe-AI/agent-cli-skills#1126 で args `coveredChecks` が入ったため、provider 別の check だけを gate が代表するチェックとして宣言して除外する。`"externalChecks": []` と `"coveredChecks": [{"gate": {"app": "github-actions", "context": "ai-review / ai-review-gate"}, "covers": ["ai-review / codex / *", "ai-review / antigravity / *", "ai-review / local-llm / *"]}]`（`externalChecks` は ruleset の integration_id が 15368 以外の context を確かめて足す。2026-12-07 時点は該当なし）。これ以外のジョブを `coveredChecks` で外さない
  - 除外が効く条件: gate が required に App ID 束縛で載り、HEAD で success し、PR が `.github` を変えていないとき。どれかを満たさなければ従来どおり辞退する（fail-closed）。宣言の無い実行と、`coveredChecks` を持たない版の implement-issue-tree（スキルは `update-external.yml` の「エージェントスキルを最新に更新」PR で入る）でも止まる
  - 除外の根拠は人の判断: gate（`ai-review-multi.yml@latest` の中）は codex・antigravity を `needs` で集約し、local LLM（`ai-review / local-llm / *`）は `needs` に入れず、gate のステップが同じ run の結果を最大 30 分ポーリングで読んで、完走して P0/P1 の指摘が出たときだけ gate を落とす（時間切れ・接続不可・未完了・失敗・取り消し・skipped・`local-llm: false`・結果が読めない・codex と antigravity の終了後 30 分以内に出ない場合は未実施として通す）。gate の `needs` の中身は呼び出し先の版で変わり、G0 は検出できない。その変更は Fandhe-AI/actions 側のレビューと `multi-gate.test.mjs` で扱う

ワークフローの編集規約（runner 方針・発火条件・ジョブ追加手順）は [github-actions](./github-actions.md)、Makefile / `scripts/` は [makefile](./makefile.md) を参照する。

## 実機前提テスト

- GPU（Metal / MLX）・実機での性能測定（p95・容量）・sandbox 下の通信 0 件確認（REQ-38）・長時間学習を要するテストは、GitHub ホステッド runner で実行できないため既定のテスト集合から明示的に分離する（分離の仕組みは該当タスクで決め、`AGENTS.md` に実行コマンドと必要環境を記す）
- 分離したテストには理由（必要な環境）と REQ-n を記し、実機での実行結果を証拠の種別付きで、手順書の記録欄（`docs/design/` の記録簿など）かコミット本文に記録する（PR 本文・Issue は自動レビューに渡らない。AGENTS.md「レビューに渡るもの」。実機で未実施の間は「未実施」と書く）
- 既定のテスト集合で動くはずのテストを、CI 通過のために実機前提テストへ移さない
- 実機での測定・判定が「人間」担当のタスクは、Agent は計測スクリプトの準備までに留める
- 実機の性能測定と評価は低電力モードオフを基準にする（2026-11-03 オーナー決定。REQ-31）。比べるときはモードを揃え、数値にモードを明記する

## ワークフロー変更時の注意

- GitHub Actions のサードパーティ action はコミット SHA で固定する（`Fandhe-AI/actions` のみ `@latest` を許可。ただし `release.yml` が呼ぶ `crates-release.yml` は 40 桁の SHA で固定する。Trusted Publishing は呼ばれる側の ref を照合しないため、共通側の変更を SHA の更新 PR を経てから効かせる。actions の `docs/crates-release.md` §7.2）
- `permissions` は最小権限で明示し、ジョブには `timeout-minutes` を設定する
- secrets を `pull_request` イベントのログへ出力しない。`${{ }}` を `run` へ直接埋め込まず `env` 経由で渡す
- CI 設定の変更は infra-builder が担当し、reviewer / security-auditor のレビューを経る
