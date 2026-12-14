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

- `ci.yml`（lint-docs・rust-ci・rust-ci-default-features・集約ジョブ `ci-complete`）・`python-ci.yml`・`ai-review.yml`・`update-external.yml`・`main-red-notify.yml`・`release.yml`（手動。公開対象 0 件）が稼働する
- PR の CI は ubuntu だけ。macOS・Windows の leg と `python-ci`（`make py-ci`・`make test-trainer-integration`）は main への push で走る（2026-12-08 の組織の決定。PR で走らないことは受容済み）
- 必須チェックは ruleset `main-protection` の 13 件。チェックを足す・改名する workflow の変更は、マージ前に ruleset を新しい名前へ更新する
- 各 workflow の発火条件・ジョブの省略・必須チェックの一覧・ai-review の autoMerge 宣言（`coveredChecks`）の詳細は [ci-pipeline](./ci-pipeline.md)（`.github/**` を読む・書くと読み込まれる）

## 実機前提テスト

- GPU（Metal / MLX）・実機での性能測定（p95・容量）・sandbox 下の通信 0 件確認（REQ-38）・長時間学習を要するテストは、GitHub ホステッド runner で実行できないため既定のテスト集合から明示的に分離する（分離の仕組みは該当タスクで決め、`AGENTS.md` に実行コマンドと必要環境を記す）
- 分離したテストには理由（必要な環境）と REQ-n を記し、実機での実行結果を証拠の種別付きで、手順書の記録欄（`docs/design/` の記録簿など）かコミット本文に記録する（PR 本文・Issue は自動レビューに渡らない。AGENTS.md「レビューに渡るもの」。実機で未実施の間は「未実施」と書く）
- 既定のテスト集合で動くはずのテストを、CI 通過のために実機前提テストへ移さない
- 実機での測定・判定が「人間」担当のタスクは、Agent は計測スクリプトの準備までに留める
- 実機の性能測定と評価は低電力モードオフを基準にする（2026-11-03 オーナー決定。REQ-31）。比べるときはモードを揃え、数値にモードを明記する

## ワークフロー変更時の注意

- GitHub Actions のサードパーティ action はコミット SHA で固定する（`Fandhe-AI/actions` のみ `@latest` を許可。`release.yml` が呼ぶ `crates-release.yml` も `@latest`。SHA 固定の例外は 2026-12-11 に撤回した）
- `permissions` は最小権限で明示し、ジョブには `timeout-minutes` を設定する
- secrets を `pull_request` イベントのログへ出力しない。`${{ }}` を `run` へ直接埋め込まず `env` 経由で渡す
- CI 設定の変更は infra-builder が担当し、reviewer / security-auditor のレビューを経る
