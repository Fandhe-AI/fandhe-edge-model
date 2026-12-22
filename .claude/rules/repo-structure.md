---
paths:
  - "crates/**"
  - "trainer/**"
  - "scripts/**"
  - "fixtures/**"
  - "plugin/**"
  - ".claude-plugin/**"
  - "tools/**"
  - "docs/design/**"
  - ".github/workflows/**"
  - "Cargo.toml"
  - "Makefile"
  - "deny.toml"
  - "lefthook.yml"
  - "dependency-approvals.json"
  - "unsafe-allowlist.json"
---

# リポジトリ構造の詳細

CLAUDE.md「Repository Structure」の短い木の詳細。各ディレクトリ・ファイルの役割と、実装済みの範囲・対応する REQ-n / TASK-n / Issue を記す。

Rust の crate は `crates/<name>/` の 1 階層に置く。TASK-15.2（#28）で core・cli の 2 crate、TASK-16.1-1（#38）・TASK-17.1-1（#44）で data crate（検査ロジック・group 単位分割ロジック）、TASK-24.1-1（#59）で eval crate（正解率・ラベル別指標・Macro-F1・混同行列）、issue #177 で train crate（学習リクエスト・結果 JSON の Rust 型と共有 fixture による一致確認）を作成済みで、操作アダプター（TUI・MCP）の crate は後続 TASK で追加する。

委譲表（[delegation-impl](./delegation-impl.md)）と scope 表（[conventional-commits](./conventional-commits.md)）の層のパスが確定した経緯（両 rule から原文のまま移したもの）:

TASK-15.2（#28）で core・cli の 2 crate、TASK-16.1-1（#38）・TASK-17.1-1（#44）で data crate（検査・group 単位分割ロジック）、TASK-24.1-1（#59）で eval crate（正解率・ラベル別指標・Macro-F1・混同行列）、issue #177 で train crate（学習リクエスト・結果 JSON の型）のパスが確定した。

```text
fandhe-edge-model/
├── CLAUDE.md                      # Claude 運用方針
├── README.md                      # 概要・実装方針（要点）・開発環境構築
├── LICENSE-MIT / LICENSE-APACHE   # MIT OR Apache-2.0 デュアルライセンス
├── rust-toolchain.toml            # stable + rustfmt/clippy（単一真実源）
├── .editorconfig                  # インデント・改行・文字コード規約
├── Makefile                       # 開発タスク集約（setup・doctor・lint-docs・fmt・clippy・test・deny・deny-tools（tools/ の独立 crate の cargo deny）・py-*（ruff・pytest）・test-trainer-integration（実 trainer 結合テスト。#258）・check-dependency-approvals（依存の承認台帳の照合。#165）・check-unsafe-allowlist（`allow(unsafe_code)` の出現と許可リストの照合。#335）・check-runtime-linkage（推論の動的リンク確認。#115）・real-machine-check（Mac 実機での動作確認 A〜K の実行と記録。`make ci` には含まれない。#354）・ci・clean。`make help`）
├── commitlint.config.mjs          # commitlint 設定（type を 9 種に限定）
├── .markdownlint.jsonc / .markdownlintignore / .yamllint / .editorconfig-checker.json  # lint-docs 設定
├── skills-lock.json               # 導入スキルのロックファイル
├── deny.toml                       # cargo-deny 設定（`make deny`。ライセンス・ソース・advisory の検査）
├── lefthook.yml                    # git hooks 定義（`make hooks` で導入。未導入の間は動作しない）
├── Cargo.toml                      # workspace 定義（resolver 3・edition 2024・license `MIT OR Apache-2.0`）
├── Cargo.lock                      # 依存ロック
├── dependency-approvals.json       # 依存の承認台帳（`scripts/check_dependency_approvals.py` が manifest・lock と照合。REQ-38・TASK-38.3・#165）
├── unsafe-allowlist.json           # `allow(unsafe_code)` の許可リスト（`scripts/check_unsafe_allowlist.py` が出現箇所と照合。REQ-39・#335）
├── crates/                         # 層に対応する crate 群（TUI・MCP の crate は後続 TASK で追加）
│   ├── core/                       # `fandhe-edge-core`（lib。共通コア。作り直し判定〔`rebuild`。REQ-20・TASK-20.1〜20.3〕を含む。REQ-15）
│   ├── cli/                        # `fandhe-edge-cli`（lib＋bin `fandhe-edge`。操作アダプター - CLI。REQ-33。7 工程の外に常駐プロセス `serve`〔`serve.rs`〕と `infer --text` から委ねる側〔`serve_client.rs`〕を持つ。環境変数 `FANDHE_EDGE_SERVE_DIR`〔置き場所〕・`FANDHE_EDGE_NO_SERVE`〔委ねない〕。`serve` は親が worker 子を見張って作り直す（#709）。`serve --stop` が停止要求をソケットで送って止める〔`serve_stop.rs`。#728〕。`infer --text` の判定の履歴は環境変数 `FANDHE_EDGE_HISTORY=1` のときだけ `history.jsonl` へ保存する〔`infer_history.rs`。#711〕。REQ-21/33/38/39・#708。PoC-26 用の別 bin `fandhe-edge-score`（外部の予測ファイルを凍結 test で採点。7 工程の契約外。REQ-41・#445）。`evaluate` は候補ディレクトリに 1 件ごとの予測 `evaluation_predictions.jsonl`（#445）と、stdout と同一の結果 JSON `evaluation_report.json`（閲覧用 HTML レポート用。REQ-35）も保存する）
│   ├── data/                       # `fandhe-edge-data`（lib。データ契約 - 検査・group 単位分割・凍結記録・読み取り専用配置・ハッシュ不一致時の停止・分割記録のレコード内容ハッシュ・来歴の記録型と取り込み記録・データ検査との接続を実装済み。REQ-16/17/40。TASK-16.1-1・#38・TASK-17.1-1・#44・TASK-17.2-2・#227・TASK-17.3・#251・TASK-40.1-1・#74・TASK-40.1-2・#75・TASK-40.2・#76）
│   ├── eval/                       # `fandhe-edge-eval`（lib。評価器 - 正解率・ラベル別指標・Macro-F1・混同行列・McNemar / Holm・下限基準比較・回帰・Wilson 区間と再現性・不変性・推論関数への input のみ受け渡し・凍結 test の 1 回限り適用・校正と棄権を実装済み。対象外ラベル〔TASK-22.2〕・coverage〔TASK-22.3〕・診断レポート〔REQ-29〕も実装済みで、CLI（`evaluate`・`select`）へ接続済み（#469）。最終 test の台帳の重みの識別（ONNX の sha256。tokenizer 表現では `tokenizer.json`・shard の sha256 も含む。評価器が算出し、呼び出し側の申告を受けない。#662）も実装済み。quadrant の multi-item は未実装。REQ-24〜27。TASK-24.1-1・#59）
│   ├── guard/                      # `fandhe-edge-guard`（lib。ガード層。許可リストによるファイル形式判定〔TASK-39.2-1・#153〕・経路の閉じ込め〔`safe_join` 相当。TASK-39.4-1・#158〕・`infer` の `--package`・`onnx_file` への統合〔TASK-39.4-2・#159〕・`kind` の許可リストの `infer` の `artifact.json` への統合〔TASK-39.2-4・#156〕・`kind_version` の許可リスト〔TASK-39.6-1・#174〕・実行時間上限〔暫定 10 秒。TASK-39.5-1・#170〕・RSS 上限〔暫定 2 GiB・RSS ポーリングによる模擬。TASK-39.5-2・#171〕・ベースモデルの sha256 照合〔`train --base-model-dir`。REQ-41・#628〕・利用者だけが読み書きできるファイルを追記用に開く `PrivateDir`〔`private_file.rs`。#711〕を実装済み。REQ-39）
│   ├── runtime/                    # `fandhe-edge-runtime`（lib。成果物・推論 SDK。単体/バッチ共通の推論経路の継ぎ目〔REQ-28・#117〕と容量計測コア〔構成要素ごとの内訳集計。REQ-30。TASK-30.1-1・#122〕・容量内訳の JSON 出力接続〔TASK-30.1-2・#123。エラー写像は runtime、直列化は cli の output〕・容量上限の照合〔TASK-30.2・#124。定義の `limits.max_package_bytes` から取り込み済み（#338）〕を実装済み。単体/バッチ/評価器経路の全件一致テストを追加済み・#118。バイト前処理〔TASK-32.1-1・#112〕・C1・C3 の ONNX を読む自作推論バックエンド〔自作・std のみ。TASK-32.1-2・#113〕・書き出し不能構成の除外・理由記録〔TASK-32.2・#114〕・追加学習の未対応演算・未対応トークナイザーの除外理由〔TASK-41.6-4・#433〕・語彙ファイル超過構成の除外記録〔TASK-30.3・#125〕を実装済み。トークナイザー JSON〔Qwen2 系 byte-level BPE〕の読み込みと検証〔std のみの自作 JSON パーサー。TASK-41.4-2・#410〕と、`qwen2_lora` の採点グラフ実行器と tokenizer 前処理〔事前分割・BPE を含む。TASK-41.6-5・#434〕・autoregressive の ONNX 推論〔`qwen2_lora` と同じ実行器。REQ-19b・#420〕も実装済み）
│   └── train/                      # `fandhe-edge-train`（lib。学習ワーカー層 - 学習リクエスト・結果 JSON の型・子プロセス起動と終了コード写像〔#178〕・探索予算内の候補選定〔TASK-18.1・#83・#84〕・選定結果の有意性判定〔TASK-18.3-1・#87〕・中断ジョブへの再開非提供とやり直し案内〔TASK-34.3・#147〕・ジョブ記録の永続化とクラッシュ検出〔TASK-34.2・#146〕・kind 省略時の既定候補の解決〔TASK-19.2・#77〕を実装済み。CLI `train` 工程（`stages::train`）への接続は #136 で済み。ジョブ管理の CLI 露出（`train --all`・`--status`・`--cancel`）も済み（#469）。REQ-18/19/34/39。issue #177）
├── trainer/                       # 学習ワーカー（Python。uv プロジェクト: pyproject.toml・uv.lock・.python-version）。選択口（TASK-19.1/19.3）と既定候補 C1（バイト n-gram TF-IDF＋ロジスティック回帰。TF-IDF は ONNX グラフ内で計算）・C3（バイト CNN）・autoregressive（バイト単位の小型自己回帰 decoder。対応づけ (b) を ONNX グラフ内で計算。REQ-19b・TASK-19b.1-1・#79）と追加学習の種類 `qwen2_lora`（学習・予測・ONNX 書き出しと自己完結パッケージ〔tokenizer.json・外部データ shard・選択肢表・来歴を `artifact.json` に記録。TASK-41.6-3・#432〕を実装済み。REQ-41・TASK-41.5-1・#424）とQwen2 ベースモデル・トークナイザーの読み込み〔`qwen2_model.py`・`qwen2_tokenizer.py`。TASK-41.5-2・#425〕と対応づけ (b) の選択肢 ID 対応づけ・判定不能扱い（TASK-19b.1-2・#234、TASK-19b.2・#250）を実装済み（MLX 学習・ONNX 書き出し）。lifeline による子孫プロセスの終了（`supervisor.py`）・学習直後の validation 予測（`predict.py`）・資源上限（`budget.py`）も実装済み。選定は Rust 側 `crates/train`、作り直し判定（TASK-20.x）は `crates/core` の `rebuild` で実装済みで、`train` 工程（`stages::train`）への接続は #136 で済み。作り直し判定は `register --previous-project-dir` へ接続済み（#469）。`qwen2_onnx.py` は qwen2_lora の LoRA 統合済み重みを採点グラフの ONNX と重みの shard へ書き出す〔REQ-41・TASK-41.6-2・#431。CLI への接続は #432〕。`tools/poc26/` は PoC-26 の追加学習候補 P の使い捨てスクリプト（Qwen2 トークナイザー `qwen2_tokenizer.py`・モデルと LoRA `qwen2_model.py`・上限つきで安全に読む `safe_io.py`・学習と採点の CLI〔入口 `lora_poc.py`、実装は `cli.py`・`common.py`・`io_records.py`・`assets.py`・`score.py`・`train.py`・`predict.py`・`probe.py`・`export_onnx.py`。サブコマンドは train / predict〔`--warmup N` で先頭 N 件を採点時間の統計から除外〕/ probe / compare-probe / export-onnx / verify-onnx。容量・RSS・p95 の測定と記録は `measure.py`〔2 条件を `/usr/bin/time -l` 下で実行し record.json・record.md を出す。REQ-41・TASK-41.1-8・#393〕。export-onnx は LoRA 統合済みの ONNX 書き出しと演算集計〔TASK-41.1-7・#392〕〕・テスト用の合成データ `synthetic.py`。推論ランタイム・配布パッケージには入らない。REQ-41・TASK-41.1-5・#390）
├── tools/                         # 計測用の独立 crate（独自の `[workspace]`・`publish = false`。製品の workspace・配布パッケージの外）。`fandhe-ai-trial/`（fandhe-ai で C3 を学習し、学習時間と validation の正解数を MLX と比べる手順。#895）。依存の決まりは dependency-policy.md「計測用の独立 crate（tools/）」
├── plugin/                        # Claude Code プラグイン（skill `judge` と判定ラッパー `bin/fandhe-edge-judge`。常駐 `serve` を裏で起動して `infer` を呼ぶ。版は workspace と一致。REQ-33・#729）
├── .claude-plugin/                # プラグインの marketplace 定義（`marketplace.json`。#729）
├── fixtures/                       # 層をまたいで共有するテストデータ（`docs/spec` を参照しない）。`preprocess/byte_encoding_vectors.json`（バイトエンコードのゴールデンベクタ。将来 Rust 推論ランタイムからも参照する契約。Chore #10）・`preprocess/tokenizer_vectors.json`（tokenizer 入力表現のゴールデンベクタ。形式検査のみ。REQ-41・#404）・`exitcode/exit_codes.json`（終了コード 7 種の共有 fixture。Rust と学習ワーカーの一致照合。#179）・`train_contract/`（学習リクエスト・結果 JSON・既定候補 `default_candidates.json` の共有 fixture。`crates/train`・`trainer` の一致照合。issue #177）・`score_tolerance/score_sum_tolerance.json`（`SCORE_SUM_TOLERANCE` の共有 fixture。`crates/core`・`crates/data` が独立に持つ同名定数の一致照合。PR #202）・`sandbox_run/`（sandbox 監視チェーンの完走確認用の合成定義・学習データ。REQ-38・TASK-38.1・#161）・`sandbox_run_eval/`（評価データありの完走確認用の合成定義・学習・評価データ。REQ-38・TASK-38.1・#161・#348）・`onnx_parity/`（C1・C3 の ONNX と MLX 内推論の予測ラベル。`trainer/tools/gen_onnx_parity_fixture.py` が生成し、`crates/runtime` の全件一致テストが読む。REQ-32・#113）・`qwen2_parity/`（`qwen2_lora` の自己完結パッケージと学習側の予測ラベル・確率。`trainer/tools/gen_qwen2_parity_fixture.py` が生成し、`crates/runtime` の全件一致テストが読む。REQ-41・#434）・`qwen2_eval_contract/`（c1・c3・`qwen2_lora` の validation 予測ラベル。`trainer/tools/gen_qwen2_eval_contract_fixture.py` が生成し、`crates/train` の評価契約の結合テストが読む。REQ-41・#439）・`poc26/`（PoC-26 のトークナイザー golden `tokenizer_golden.json`。人間が実機で HF `tokenizers` から生成して置く。生成前は無く、golden 照合は skip。REQ-41・#390）
├── scripts/                       # `cli-infer-noninteractive.sh`（Bash 経由の非対話実行確認スクリプト。REQ-36・TASK-36.1-1・#149。opt-in の環境変数 `FANDHE_EDGE_RECORD_DIR` で実行記録 JSON を保存する。TASK-36.1-2・#150）・`sandbox-run.sh`（sandbox 下で 7 工程を順に実行するスクリプト。実機確認は人の担当。REQ-38・TASK-38.1-1・#162）・`check_dependency_approvals.py`（依存の承認台帳と manifest・lock の照合。標準ライブラリのみ。REQ-38・TASK-38.3・#165）・`check_unsafe_allowlist.py`（`allow(unsafe_code)` の出現と `unsafe-allowlist.json` の照合。標準ライブラリのみ。REQ-39・#335）・`sandbox-monitor.sh`（`log stream` の拒否ログ監視で包み通信拒否 0 件を自動判定するスクリプト。集計は標準ライブラリのみの `sandbox_deny_report.py`。陽性対照〔curl〕を監視窓へ組み込み済み。実機確認は人の担当。REQ-38・TASK-38.1-2・#163・TASK-38.2・#164）・`real-machine-check.sh`（Mac 実機での動作確認 A〜K を実行するスクリプト。G〜J は #469 の CLI 結線で増えた `train --all`・`--cancel`・`--status`・再現性と旧モデルとの比較・版管理台帳の確認。K は人が用意した追加学習の種類のパッケージ〔`--k-package`〕の容量・最大 RSS・E2E p95 の測定。引数で項目・回数・条件を制御。人が実行。REQ-18・REQ-21・REQ-26・REQ-28・REQ-30・REQ-31・REQ-32・REQ-33・REQ-34・REQ-39・REQ-41・#354・#441・#469）・`mcp_probe.py`（MCP の実クライアント接続確認用の最小 stdio サーバー。`infer` 1 つを `cli-infer-noninteractive.sh` 経由で公開。標準ライブラリのみ。MCP 採否の判断材料で製品には組み込まない。REQ-37・PoC-18・#353）・`real_machine_check_record.py`（実行結果の JSON 要約・伏せ処理・`record.json`・`record.md` の生成。標準ライブラリのみ）・`report_html.py`（プロジェクトの定義・候補・選定・評価・誤判定・パッケージを 1 枚の HTML にする閲覧用レポート。指標は計算せず保存済み JSON を表示するだけ。標準ライブラリのみ・7 工程の契約外。REQ-35・M11）・Makefile の各ターゲットから呼ばれる薄い入口の実体（`lib.sh`〔共有ヘルパー〕・`doctor.sh`・`help.sh`・`py.sh`・`deny.sh`・`deny-tools.sh`・`clean.sh`・`install-hooks.sh`・`lint-yaml.sh`・`lint-commits.sh`・`check-rustup.sh`・`submodule.sh`・`check-workspace-manifest.sh`・`test-trainer-integration.sh`。規約は [makefile](./makefile.md)）・`ci-docs-only.sh`（python-ci の変更検知）
├── docs/
│   ├── claude-md-details.md       # `CLAUDE.md` から原文のまま移した詳細
│   ├── design/                    # 設計・運用手順（`cli-contract.md`: CLI 契約のうち `register` のデータの取り込みと作り直し判定・`train --kind`・入力表現の宣言・`qwen2_lora` のパッケージの形式と、`evaluate`・`package`・`infer` の出力 JSON・照合・終了コードの詳細。AGENTS.md から参照し、PR 自動レビューが base の版を読む。REQ-21・REQ-33、`dependency-approval-flow.md`: 依存追加時の明示承認フローとチェックリスト。REQ-38・TASK-38.3・#165、`sandbox-offline-check-procedure.md`: sandbox 下の完走確認の実機手順と記録項目。REQ-38・TASK-38.1・#161、`runtime-batch-mismatch-procedure.md`: 推論の不一致発見時の原因特定・記録手順。REQ-28・TASK-28.2・#119、`claude-code-permission-prompt-procedure.md`: Claude Code の許可操作〔確認画面〕発生時の動作確認手順。人が実機で実行。REQ-36・TASK-36.3・#160、`plugin-install-procedure.md`: プラグインの導入手順・実機確認〔人が実行〕・版タグの切り方。REQ-33・REQ-36・REQ-38・#730、`plugin-release-checklist.md`: プラグインの公開前チェックリスト〔確かめたこと・人の操作として残ること〕。REQ-33・REQ-36・REQ-38・#760、`real-machine-check-procedure.md`: Mac 実機での動作確認〔A〜K〕の手順と記録簿。人が実行。REQ-18・REQ-21・REQ-26・REQ-28・REQ-30・REQ-31・REQ-32・REQ-33・REQ-34・REQ-39・REQ-41・#354・#441・#469、`poc26-preregistration.md`: PoC-26〔Playwright MCP のツール選択〕の事前登録。Playwright MCP の版・ラベル集合・候補・指標・有意性の判定方法を評価前に固定。確定はオーナー。REQ-41・TASK-41.1・M12・#386、`poc26-preregistration-addendum-1.md`: 事前登録の追補 1。候補 P の LoRA・採点・system プロンプト・chat template 照合の固定値と実重み確認の手順・記録欄。REQ-41・TASK-41.1-5・#390、`poc26-preregistration-addendum-3.md`: 事前登録の追補 3。P15 の軽量化条件〔4bit 化・KV の使い回し〕と容量・時間・メモリの測定条件。REQ-41・PoC-26・TASK-41.11-3・#583、`poc26-tokenizer-golden-procedure.md`: トークナイザー golden 照合の実機手順。人が実行。REQ-41・TASK-41.1-5・#390、`poc26-measure-procedure.md`: 候補 P の容量・RSS・推論のみ p95 の実機測定手順と記録欄。人が実行。REQ-41・TASK-41.1-8・#393、`poc26-result.md`: PoC-26 の結果と REQ-41 の確定案〔扱い・受け入れ基準・初期アーキテクチャ〕。確定はオーナー。REQ-41・TASK-41.1-9・#394、`qwen2-scoring-onnx-ops.md`: Qwen2 採点グラフの ONNX 演算一覧〔28 種〕・属性 / dtype / rank の範囲・範囲外の除外方針。REQ-41・TASK-41.7-1・#415）
│   └── spec/                      # fandhe-edge-model-spec submodule（private・要アクセス権）
├── .github/workflows/             # ai-review・ci・python-ci・update-external・main-red-notify（稼働）/ release（Fandhe-AI/actions の crates-release を呼ぶ手動実行。公開対象が 0 件の間は対象の解決で止まる）
├── .agents/skills/                # npx skills add の導入実体
└── .claude/
    ├── agents/                    # カテゴリ別 subagent 定義（research / implement / testing / quality / docs）
    ├── rules/                     # 運用ルール
    ├── skills/                    # 導入スキル（.agents/skills への symlink）
    ├── workflows/                 # implement-issue-tree.js（相対 symlink）
    └── settings.json              # SessionStart / PostToolUse hooks
```
