# AGENTS.md

## 本書の用途

本書は `.github/workflows/ai-review.yml`（`Fandhe-AI/actions` の `ai-review-multi.yml` を呼ぶ wrapper。必須の check 名は `ai-review / ai-review-gate`）が ai-review（codex・antigravity ほか）による PR 自動レビューの基準として読む、リポジトリ固有のレビュー観点集である。

- 本書は日本語で記述する。プログラムの出力文字列（エラーメッセージ・ログ・CLI 出力・JSON）や識別子・コマンドは原語（英語）のままでよい
- Rust の crate は `crates/<name>/` の 1 階層に置く（パッケージ名は `fandhe-edge-<name>`）。現在は `core`（共通コア）・`data`（データ契約）・`train`（学習ワーカーの Rust 側）・`eval`（評価器）・`runtime`（成果物・推論 SDK）・`cli`・`guard`（操作アダプター）の 7 つ。TUI・MCP の crate は後続 TASK で追加する。本書の層区分は spec の 6 層（共通コア・データ契約・学習ワーカー・評価器・成果物 / 推論 SDK・操作アダプター）に従う
- 本書の各観点の詳細な根拠は `.claude/rules/`（`security.md`・`evaluation-contract.md`・`coding-rust.md`・`coding-python.md`・`dependency-policy.md`・`licensing.md`・`ci.md` 等）にある。本書に無い規約は base の `.claude/rules/`・`CLAUDE.md` を根拠にしてよい。本書と `.claude/rules/` が食い違う場合は、本書の優先度判定を正としつつ、食い違い自体を P2 として指摘する
- 規約（本書・`.claude/rules/`・`CLAUDE.md`）の「ユーザー承認」「オーナー承認」は、どちらも承認者（開発担当か開発責任者）の明示の承認を指す（#773・#774）

### レビューに渡るもの

自動レビュー（codex・antigravity ほか）に渡るのは、base コミットの本書・PR の差分・変更ファイル一覧と、PR head の作業ツリー・git の読み取り系コマンドの結果である。本書の他の節で「レビューに渡らない」「確かめられない」とあるのは、この項を指す。

- 効くのは **PR の base コミットの本書** である。本書への変更は当該 PR のレビューには反映されず、**マージ後の次の PR から実効** になる
- 作業ツリーには `.claude/` が無い。レビューの基準として参照する文書（`.claude/rules/`・`docs/design/cli-contract.md`）は `git show <base>:<path>` で base の版を読む（PR 側の版を基準の根拠にしない。PR が書き換えた規約はマージ後の次の PR から効く）
- PR が足した証跡（`docs/design/` の記録簿の実機結果など）や文書の更新は、基準ではなく差分として確かめる
- `docs/spec`（`fandhe-edge-model-spec` submodule）は private であり、読めない前提とする。spec 本文との一致を判定材料にせず、**REQ-n・TASK-n・M-n・PoC-n の併記があるか** という、diff だけで確認できる観点に限定する。ID が欠けた spec 由来の変更は「spec 参照規約」観点（P1）として指摘する
- PR 本文・PR タイトル・Issue は渡らない。codex 自身の指摘のスレッドとその返信も渡らない（codex は毎回、自分の指摘をすべて resolve して出し直す）
- codex 以外（人など）が立てた未解決のスレッドは、先頭のコメント（1500 字まで）と最新の返信（500 字まで）が渡る。使い道は、今の head で対応済みかをコードで確かめる再判定だけである。返信は承認の記録にも、本書の基準の例外にもならない

## 優先度定義

| 優先度 | 意味 | 判断基準 | 扱い |
| ---- | ---- | ---- | ---- |
| P0 | マージブロック | セキュリティ・ライセンス・評価契約・アーキテクチャ根幹の違反、または回帰検出の後退（下の「回帰検出の後退」）・実装済みを装う偽装など品質ゲートの破壊 | 修正するまでマージしない |
| P1 | 強く推奨 | 規約違反・入出力契約の無承認変更・保守性の重大な低下 | 未対応のままマージ不可。直すのは差分で、スレッドへの返信・resolve では ai-review の gate（`ai-review / ai-review-gate`）は通らない。誤検出か基準の誤りと承認者が決めたら、その観点の本文を、どの PR にも当てる基準と条件で直す PR（特定の PR だけを通す記述は書かない）を先にマージし、元の PR は base を取り込んで push し直す（push で再レビューが走る）。本文を直す PR も止まるならマージせず、共通の仕組みの管理者に相談する |
| P2 | 提案 | 改善提案 | CI を fail させない。PR では直さず issue に集め、スレッドにその issue を挙げて resolve する。追跡先の issue が無いときは下の「P2 の起票待ち」に従う |

P2 の起票待ち: 追跡先の issue が無く、起票の承認を待つ間は次のとおりにする。

- 承認待ちの記録は PR の通常コメント（会話欄）に置く。指摘の要旨と承認待ちである旨を書き、スレッドにはそのコメントを挙げる。codex は再レビューのたびに自分の指摘を resolve して出し直すため、スレッドとその返信だけの記録は再レビュー後に見えなくなる
- PR を出した人が承認者に起票を聞き、結論（issue の番号か、起票しない旨）を同じ通常コメントに書き足す
- 人がスレッドを resolve するのは、通常コメントに結論を書き足した後に限る。結論の無い承認待ちが残る間はマージしない
- 指摘がスコープ外事項（差分かコミット本文で後へ回すと分かる事項）にも当たるときは、「スコープ外事項の追跡」（P1）を当てる。結論は差分かコミット本文に書き、通常コメントにはその記録先を挙げるだけにする。起票しないと決まったときも、その旨を同じ所に書く

回帰検出の後退（P0）: 次の差分は回帰検出を後退させるため P0 とする。本書の他の節はこの項を指す。

- テストの skip・ignore・アサーション弱体化・浮動小数の許容差の拡大で CI を通す差分
- 既定のテスト集合で動くはずのテストを、CI 通過のために実機前提テスト・`#[ignore]` へ移す差分
- `crates/runtime/tests/env_isolation.rs`（`env -i` 下の推論。REQ-32）を実機前提へ移す差分（理由を問わない）
- CI で実行している分離テスト（`make test-trainer-integration`。下の「実行環境（uv venv）を要するテスト」）を CI で実行されない形にする差分

## ビルド・テスト・回帰確認コマンド

`make` ターゲットを正とする（括弧内に実行される cargo コマンドを併記する）。

```bash
make fmt-check   # cargo fmt --all --check
make lint        # cargo clippy --workspace --all-targets -- -D warnings（既定 feature）
make test        # cargo test --workspace（既定 feature）
make deny        # cargo deny --locked check advisories bans licenses sources
make deny-tools  # tools/ の計測用の独立 crate を各自の deny.toml で cargo deny（対象が無ければ skip）
make py-ci       # 学習ワーカー（trainer/）: ruff format --check・ruff check・pytest（`uv --no-config run --locked`。ユーザー設定の exclude-newer と衝突させない。ミラーは環境変数で指定）
make test-trainer-integration  # 実 trainer（MLX CPU）を Rust から起動する結合テスト（#[ignore] 分離分。issue #258）
make check-runtime-linkage  # 推論ランタイムの動的リンク確認（Mac 実機前提。make ci には含まれない。#115）
make real-machine-check  # Mac 実機での動作確認 A〜K（人が実行。make ci には含まれない。#354）
make ci          # lint-docs・check-workspace-manifest・check-dependency-approvals・check-unsafe-allowlist と、上の fmt-check・lint・test・deny・deny-tools・py-ci・test-trainer-integration を一括実行（check-runtime-linkage・real-machine-check は含まない）
make doctor      # 環境診断のみ（何も導入しない）
```

- Makefile の `fmt`/`lint`/`test` は `Cargo.toml`（workspace）と `crates/*/Cargo.toml`（メンバー crate）の両方が揃っている場合に実行され、欠けると `skip:` を表示してスキップする（`deny` は加えて `deny.toml` を要する）。TASK-15.2 以降は両方が揃っているため、これらは実行される。`skip:` を「検証済み」として扱う記述・変更は P1
- workspace 作成後の PR では、これらのコマンドの実行結果の PR 本文への記載は確認しない（「レビューに渡るもの」）。CI 設定を変更する差分では、その diff が各検査の既存の担当ジョブと実行条件（`scripts/ci-docs-only.sh` による省略の範囲を含む）を後退させていないかを確認する。必須チェックを持つ workflow の `pull_request` を main 向け（`branches: [main]`）に絞ることは、必須チェックが main〔既定ブランチ〕にだけ付く間は、ここでいう後退に当たらない（ruleset が main 以外のブランチを対象にしたら見直す。「CI・ワークフロー」の「`ci.yml` の現状」）。検証の workflow（`ci.yml`・`python-ci.yml`）の `concurrency` を組織の標準形（`.claude/rules/github-actions.md`「発火条件」。PR は PR ごとで新しい実行が古い実行を打ち切り、main への push は打ち切らない〔実行中の 1 本 + 最新の 1 本の待ち〕。`workflow_dispatch`・`schedule` は打ち切らない）にすることも後退に当たらない。PR の CI を ubuntu だけにし、macOS・Windows の検査（`rust-ci`・`rust-ci-default-features` の macOS・Windows の leg と macOS 専用の `python-ci`）を main への push と `workflow_dispatch` でだけ実行する形（2026-12-08 の組織の決定。`.claude/rules/github-actions.md`「発火条件」の「PR の OS」）も後退に当たらない。検査は main への push で引き続き CI で実行され、失敗は `main-red-notify.yml` が Issue にする。main への push からも外す差分は後退に当たる。PR に限り、省略するステップ（テスト・ビルド・lint）が読まないことを確かめたパスだけの変更でジョブ内のステップを省略し、ジョブは成功で終える形（`scripts/ci-docs-only.sh` と同じ型）も後退に当たらない。条件は、省略するパスに CI が使う CI 定義・検証スクリプト（`.github/**`・`Makefile`・`scripts/**` など）・ロックファイル（ルートの `Cargo.lock`・`trainer/uv.lock` など、省略するステップが読む依存のロック）・ツールチェーン（省略するステップが使う `rust-toolchain.toml`・`trainer/.python-version` など）・チェックサム定義（省略するステップが読む検証用のハッシュ）・CI が使う検証用の台帳（`dependency-approvals.json`・`unsafe-allowlist.json`）を含めないこと、`pull_request` 以外の run（main への `push`・`workflow_dispatch`）ではステップを省略しないこと、差分を判定できないときは全部実行に倒すこと、チェックサム検証・署名・権限の判定、シンボル検査（シンボリックリンク〔`changed-paths` の `symlink-in-tree` を含む〕・公開シンボルの検査）、SHA 固定の検査、シークレット・fork 経路に関する検査を弱めないこと（判定の条件・対象を変えない）、依存の監査（`cargo deny`）・シークレットの検査・SHA 固定と `permissions` の検査のステップは `pull_request` でも省略しないこと（`.claude/rules/github-actions.md`「発火条件」・Fandhe-AI/actions#227）。省くのは PR でのステップの実行だけで、テストの中身と集合は変えない（テストの中身と集合を変えず PR でのステップの実行だけを省くこの形に限り、回帰検出の後退に当たらない。それ以外のテストの skip・ignore は従来どおり P0）。「優先度定義」の回帰検出の後退（P0）の各項（分離テスト `make test-trainer-integration` を CI で実行されない形にする差分を含む）は免除しない。本節の未達は、個別に優先度を明記した項目を除き既定で P1 とする
- clippy 警告は 0 件を維持する。理由コメントなしで `#[allow(...)]` により警告を握りつぶす差分は P1。crate・モジュール全体に及ぶ広範な `#![allow(...)]` や、`unsafe` 関連 lint・外部入力の検証を隠す lint（`clippy::unwrap_used`・`clippy::expect_used`・`clippy::indexing_slicing` 等）の外部入力経路での抑止は、理由コメントの有無を問わず P0
- テストの skip・ignore・アサーション弱体化・浮動小数の許容差の拡大で CI を通す差分は「優先度定義」の回帰検出の後退（P0）に当たる
- 学習ワーカーは `trainer/` の Python（uv プロジェクト）で実装する（オーナー判断 2026-09-27）。`trainer/` のコードは `make py-ci` と `python-ci.yml` で検証される。ruff の設定（特に `S` ルール）の緩和・`# noqa` による理由なしの抑止・`uv.lock` を更新しない依存変更は P1（`.claude/rules/coding-python.md`）

### 実機前提テスト

- GPU（Metal / MLX）・実機での性能測定（p95 レイテンシ・容量）・sandbox 下の通信 0 件確認（REQ-38）・長時間学習を要するテストは、GitHub ホステッド runner で実行できないため既定のテスト集合から明示的に分離されているか確認する。分離したテストの実行コマンドと必要環境が本書に記されているか確認する（`.claude/rules/ci.md`）
- 分離したテストに理由（必要な環境）と REQ-n が記され、実機での実行結果が **証拠の種別（テストハーネス / 模擬 / 推定 / 実機）付きで**、差分内の手順書の記録欄（`docs/design/` の記録簿など）かコミット本文（`git log <merge-base>..<head>`）に記録されているか確認する。実機で未実施の間は「未実施」と書く（PR 本文・Issue にだけある記録は数えない。「レビューに渡るもの」）。下の各手順の記録も同じ記録先に残す
- 既定のテスト集合で動くはずのテストを、CI 通過のために実機前提テストへ移す差分は「優先度定義」の回帰検出の後退（P0）に当たる
- 実機での測定・判定が「人間」担当のタスクを、計測スクリプト準備を超えて Agent が単独で完了扱いにしていないか確認する

#### 容量の実機計測（REQ-30・TASK-30.1・#121）

- Mac（Apple Silicon）で人が実行する。前提は、実データで学習した C1・C3 のプロジェクトを、評価データ（`evaluation.jsonl`）なしで `register → inspect → train → select → evaluate → package` まで完走させたもの（GPU を使う学習は人が実行する）。評価データがあるプロジェクトの `package` は、選定候補の評価完了記録（`select` の後の `evaluate`。#314）が無ければ（`--smoke` の候補・`--allow-smoke` でも）拒否する。評価データありの計測は、実データで `select → evaluate → package` を通したプロジェクトが対象になる（評価データなしのときの `evaluate` は `status:"skipped"`・exit 0）。Agent は単独で実行しない
- 実行: 先にリポジトリで `cargo build -p fandhe-edge-cli --example package_capacity` を実行する。その後、プロジェクトの `package/` 配下で `<repo>/target/debug/examples/package_capacity weights=<onnx> label_table=definition.json metadata=artifact.json` を実行する（`package/` はリポジトリ外のため cargo は workspace を見つけられず、ビルド済みバイナリを直接呼ぶ。経路はカレントディレクトリ配下に閉じ込められる。REQ-39）
- 記録: `total_bytes` と 5 要素の内訳・kind（C1 / C3）と `onnx_sha256`・機種とメモリ・実行日・証拠種別「実機」を、上の「実機前提テスト」の記録先（手順書の記録欄かコミット本文）に残す。Issue #121 へ写してもよいが、レビューはそちらを読まない
- 40MB（REQ-30 の目安。`crates/runtime` の `REFERENCE_CAPACITY_BYTES`）は実機計測の参考値。`package` は既定の強制上限を持たず、定義の `limits.max_package_bytes` が無ければ容量を照合しない（目安超過は `capacity.over_guideline` で警告として報告するだけで、終了コードに影響しない。REQ-30・TASK-41.9・#406）。利用者が `limits.max_package_bytes` を設定したときだけ照合し、超過すると `limit_exceeded`(20) を返す。計測結果の評価では目安と利用者設定の上限を区別する。C1 の 2.57MB は語彙を ONNX 外に持つ旧方式の値で、比較の参考にとどめる
- `crates/runtime/tests/capacity_generated_packages.rs` は `fixtures/onnx_parity/` の生成物で内訳を照合するテストハーネスで、既定の `make test` で実行される（実機の証拠にはならない）

#### sandbox 下の完走確認（REQ-38・TASK-38.1-1・#162）

- 実機確認は `scripts/sandbox-run.sh` を macOS 実機（Apple Silicon・`/usr/bin/sandbox-exec`）で**人が手動実行**する。sandbox の外で先に `cargo build` と `make py-sync` を済ませ、定義ファイルとデータを用意する。例: `scripts/sandbox-run.sh --definition <定義> --project-dir <未作成の dir> --out-dir <空の dir> --candidates 1 --smoke`（評価データありは `fixtures/sandbox_run_eval/` を入力に `--smoke` なしで実行する。手順書 3-B）。任意の `--extended` で #469 の追加工程（`train --all`・`--status`・`--cancel`・台帳つき `infer`）も確認できる（`sandbox-monitor.sh` へも渡せる。手順書 3-C）
- 既定の `make test` に含まれる `crates/cli/tests/sandbox_run_script.rs` は偽の launcher を使うテストハーネスで、実際の通信遮断は行わない。実機の証拠にはならない（証拠種別: テストハーネス）
- 実バイナリの 7 工程は TASK-33.1-2（#136）で接続済み。CLI 契約の詳細（`register` のデータの取り込みと作り直し判定・`train --kind` と `base_model`・`--batch-size`・入力表現の宣言・`qwen2_lora` の自己完結パッケージ・`evaluate` の出力 JSON・下限基準との比較・合否判定・`limits` と容量・対象外ラベル・校正と保留・旧版との比較・版管理台帳・定義ハッシュ・再現性・診断）は [docs/design/cli-contract.md](docs/design/cli-contract.md) に置く。本書の一部として扱い、レビューでは base の版（`git show <base>:docs/design/cli-contract.md`）を根拠に読む。`docs/design/cli-contract.md` に書いた契約（`register` のデータの取り込みと作り直し判定・`train --kind`・`select --kind` と選定記録の `explicit_kinds`・`base_model`・`--batch-size`・入力表現の宣言・`qwen2_lora` の自己完結パッケージ・`evaluate`・`package`・`infer` の JSON 出力・終了コード・照合の規則）を変える差分で同じ PR に `docs/design/cli-contract.md` の更新が無ければ、「利用者向けドキュメント」観点（P2）で指摘する
- 定義ファイルの省略可能な `instruction`（タスクの説明。1〜1024 バイト・前後の空白なし・制御文字〔改行含む〕なし、`null`・空・範囲外は `invalid_input`。`qwen2_lora` の system プロンプトの冒頭に使い、学習リクエストの `config.system_instruction` へ写す。省略時は既定の文面で、定義ハッシュも変わらない。REQ-41・#666）。
- 配布パッケージの語彙ファイル（REQ-30・REQ-39・TASK-30.3・#125）: 語彙を持つ構成の成果物は、`artifact.json`・ONNX と同じ成果物ディレクトリに `vocab.json` を置く（`package` が `package/vocab.json` へ複写する。無い構成〔現行の既定候補 c1・c3。語彙は ONNX グラフ内〕では作らない）。`artifact.json` の `vocab_sha256`（小文字 16 進 64 桁。`vocab.json` 全体の sha256）は `vocab.json` があるときだけ必須で、`select`・`package`・`infer` が保持 fd からのストリーミングで照合し、記録なし・不一致・記録だけでファイルなしは `invalid_input`。形式は「トークン文字列 → 非負整数 ID（u32）」の JSON オブジェクトのみで、空・配列・末尾の余分なデータは拒否する。上限は件数 4,194,304・トークン 1 件 4096 バイト（デコード後）・ファイル 1 GiB。容量の目安（40MB。ONNX・語彙・`definition.json`・`artifact.json` の合計）を超える語彙構成の候補は `select` の選定対象から外し、`selection_record.json` の `excluded_candidates` に理由 `vocab_package_over_guideline`・合計バイト数・目安を記録する（全候補が除外された場合は `pending` で、除外結果を内部記録 `selection_exclusions.json`〔`excluded_candidates` は `selection_record.json` と同じ要素の形。`package`・`evaluate`・`infer` は読まない〕へ保存し、選定に成功すると削除する。形式不正の語彙は除外でなく `invalid_input`〔message `vocab file is invalid`〕）
- 陽性対照（sandbox 下で curl を実行して拒否の検出を確かめる）は `sandbox-monitor.sh` が実行する（下の「陽性対照」節。TASK-38.2・#164）

#### 拒否ログの監視・集計（REQ-38・TASK-38.1-2・#163）

- 実機確認は `scripts/sandbox-monitor.sh --definition <定義> --project-dir <未作成の dir> --out-dir <空の dir> [--candidates N] [--smoke]` を macOS 実機で**人が手動実行**する（前提は `sandbox-run.sh` と同じ）。`log stream` を実行の前に開始し後に止め（`log show` では Sandbox の拒否ログが取れない。PoC-16）、`scripts/sandbox_deny_report.py`（標準ライブラリのみ。最低版は Python 3.9。macOS 標準の `/usr/bin/python3`〔Xcode CLT〕が 3.9 のことが多いため。監視スクリプトが前提確認で版を検証し、満たさなければ判定不能(70)にする。集計器は 3.9 の文法で書き、テストで `ast.parse(feature_version=(3, 9))` により文法を検査する）が操作トークン（`network*` で始まる操作）で通信拒否を機械判定する。部分文字列 `network` では判定しない（PoC-16 の誤検出の回避）
- 帰属と件数: 本ツール起因かは PID で判定し（`run.meta.json` の `process_pids` に PID が含まれる場合のみ tool。PID は `pgrep -g` で工程グループを列挙して採取し、ps の列幅に依存しない。名前は根拠にせず出力ラベルの正規化にだけ使う）、最終の終了コードは `decide()` の優先順（判定不能 70 > run の 70 > 10 > 12 > run のその他）で決める。拒否件数は 70 でもレポートに残す（`sandbox-run.sh` が工程グループの PID を 0.1 秒間隔で採取して記録する。採取できなかった短命プロセスの拒否は `pending`(12) になる）。集計器は run.meta.json の `exit_code` と実行スクリプトの実際の終了コードが食い違えば判定不能(70)にする。`log` の stdout は `ulimit -f`（RLIMIT_FSIZE）で書き込み時点の容量上限を掛け、stderr は保存しない。停止は TERM → 上限付き待機 → KILL → wait の順で、終了を確認できなければ判定不能(70)にする。通信拒否の件数は重複報告分を合算した発生回数で、レポートのレコードは 1000 件で切り詰める（`network_denials_truncated`）。ログは 1 行ずつ読む
- 判定と終了コード: 本ツール起因（PID 照合済み）の通信拒否あり `judged_fail`(10)・帰属不明の通信拒否あり `pending`(12)・監視の無効や読めない行・形式外の拒否行（`deny` を含み操作を読み取れない行）・時刻の不整合 `runtime_error`(70。`network_verdict:"undeterminable"`)・拒否 0 件は run の終了コードを伝搬（合格は run も 0 のときのみ）
- 出力先: `<out-dir>/network_report.json`（件数・通信拒否のレコード。通信先・パス等の生文字列は書かず、固定語彙と salt 付きダイジェストだけ）・`log_stream.ndjson`（生ログ。0600）・`monitor.meta.json`・`run/run.meta.json`。生ログには他アプリのイベントが含まれるため、PR・Issue へは転記せず `network_report.json` の件数を記録する
- `crates/cli/tests/sandbox_monitor_script.rs` は偽の `log`・偽の launcher と合成 fixture（`fixtures/sandbox_deny_log/`）を使うテストハーネスで、既定の `make test` で実行される。実機の証拠にはならない（証拠種別: テストハーネス）。`evidence_hint` は `requires_human_review` か `test_harness` のみで、Agent は「実機」と確定させない
- 陽性対照なし（`positive_control:"not_run"`。`sandbox_deny_report.py` を記録なしで単体実行した場合）の「0 件」は証拠にならず、終了コード 0 を返さず `pending`(12) にする。監視スクリプト経由では陽性対照が常に実行される（下の「陽性対照」節）

#### 通信監視の陽性対照（REQ-38・TASK-38.2・#164）

- 陽性対照は `scripts/sandbox-monitor.sh` に組み込み済みで、外す経路（オプション・環境変数）はない。監視の開始とゲートの確認の後、`sandbox-run.sh` の前に、同じ sandbox プロファイルの下で `/usr/bin/curl -q --noproxy '*' --silent --output /dev/null --max-time 3 --connect-timeout 2 https://example.com`（PoC-16 と同じ対象）を実行し、その PID の `network*` 拒否が `log stream` に出ることを集計器が確かめる。curl・launcher・対象・プロファイルは定数で、テスト専用の上書きは `FANDHE_EDGE_CURL_CMD`・`FANDHE_EDGE_SANDBOX_EXEC` のみ（`test_harness` 扱い）。curl が無い・10 秒以内に終わらない場合は `sandbox-run.sh` を起動せず `runtime_error`(70)
- `positive_control` の値と判定: `detected`（陽性対照の拒否を 1 件以上検出。`positive_control_network_deny_events` に計上し、tool・unattributed には混ぜない）・`not_detected`（0 件。判定不能 `runtime_error`(70)）・`not_evaluated`（記録はあるが判定前に打ち切られた）・`not_run`（記録なし。集計器の単体実行のみ。0 件でも `pending`(12)）。curl の終了コードが 0・陽性対照の PID が `process_pids` と重複・時刻の順序違反（監視開始 <= 対照開始 <= 対照終了 <= run 開始 <= run 終了 <= 監視停止）も 70。記録は `<out-dir>/positive_control.meta.json`（0600。対象 URL は書かない）
- 実機での実行は**人の担当**: macOS 実機で `scripts/sandbox-monitor.sh --definition <定義> --project-dir <未作成の dir> --out-dir <空の dir> --candidates 1 --smoke` を実行し、`network_report.json` の `positive_control:"detected"`・`positive_control_network_deny_events`・`positive_control_exit_code`（PoC-16 の実測では curl の終了コード 6）と `evidence_hint` を証拠種別（実機）付きで記録する。Agent は実機の陽性対照を実行しない
- 残るリスク・判断事項: 対象 URL が example.com のため、sandbox が効いていない故障時に限り 1 回リクエストが出る（検出のための故障ケース）。ループバック（`http://127.0.0.1:9/`）や `.invalid` ドメインへの変更は、実機で拒否行が記録されることを確かめてから判断する（PoC-16 では未測定）
- `crates/cli/tests/sandbox_monitor_script.rs` は偽の curl・偽の `log` の陽性対照行（PoC-16 実測の形を模した合成データ）を使うテストハーネスで、実機の証拠にならない

#### sandbox 監視チェーンの統合確認（REQ-38・TASK-38.1・#161）

- 手順と記録項目は [docs/design/sandbox-offline-check-procedure.md](docs/design/sandbox-offline-check-procedure.md)。実機での完走確認と拒否ログの記録は**人が実行**する
- `crates/cli/tests/sandbox_pipeline_real_trainer.rs` は実 CLI と実 trainer（CPU・合成データ `fixtures/sandbox_run/`）で `sandbox-monitor.sh` → `sandbox-run.sh` を通すテストハーネス（`#[ignore]`。`make test-trainer-integration` で実行。`python-ci`〔main への push〕と `make ci` で実際に走る）。launcher・`log` は偽物で、実機の証拠にならない。既定集合から移したテストではない
- 評価なし（`--smoke`・`fixtures/sandbox_run/`。`evaluate` は `skipped`）と評価あり（smoke なし・`fixtures/sandbox_run_eval/`。凍結した評価データへ 1 回だけ適用して `evaluate` が `ok`。#348）の 2 件をテストハーネスで通している。評価ありの実機確認は未実施（人の担当。手順書 3-B）。陽性対照は `sandbox-monitor.sh` に組み込み済み（TASK-38.2・#164。実機での実行は人の担当）

#### Claude Code の許可操作（確認画面）の確認（REQ-36・TASK-36.3・#160）

- 確認は [docs/design/claude-code-permission-prompt-procedure.md](docs/design/claude-code-permission-prompt-procedure.md) の手順で、確認画面が出る権限モードの Claude Code を使い**人が手動実行**する。Agent は手順と記録テンプレートの準備までで、実機の結果を Agent が確定させない。受け入れ条件は人の実測記録（証拠種別: 実機）が上の「実機前提テスト」の記録先に残されて初めて満たされ、M9 もそれまで完了扱いにしない
- Agent が一時ディレクトリで行う予行は確認画面を通さないテストハーネスで、実機の証拠にならない。`crates/cli/tests/bash_noninteractive.rs` の `req36_infer_real_package_exit_zero_via_sh` も同様（証拠種別: テストハーネス）

#### Mac 実機での動作確認（項目 A〜K。REQ-18・REQ-21・REQ-26・REQ-27・REQ-28・REQ-30・REQ-31・REQ-32・REQ-33・REQ-34・REQ-39・#354・#469）

- 実行コマンド: `make real-machine-check ARGS="--work-dir <dir> ..."`（`ARGS` はコマンドラインで渡す。環境変数の `ARGS` は拒否。#364）または `<repo>/scripts/real-machine-check.sh --work-dir <dir> ...`（後者は空白を含む値を渡せるため推奨）
- 引数（シェル側が `--key VALUE` / `--key=VALUE` 両方を受け付け、重複は拒否）: `--work-dir`（必須、物理パスへ正規化し、リポジトリ自身・その配下・その祖先のどれかなら拒否。symlink・非ディレクトリ・空でないディレクトリも拒否）・`--items A,B,C,D,E,F,G,H,I,J`（既定は `B,C,D,E,F,G,H,J`。カンマ区切り・大文字・重複不可。A は通信を伴い、I は学習 4 回で GPU・時間を長く占有しうる〔#103〕ため既定に入れず、明示したときだけ実行する。G は `train --all`〔REQ-18〕、H は `train --cancel`・`--status`・クラッシュ検出〔REQ-34〕、I は 3 seed の再現性と旧モデルとの比較〔REQ-26〕、J は前の版への復帰〔REQ-39。B の project を旧プロジェクトに使う〕。B は校正・保留・診断・有意性・版管理台帳・校正の束縛も照合する）・`--with-ci`（A 実行時は必須。通信を伴う）・`--repeat N`（F の実行回数・1〜1000・既定 50）・`--quiet-machine`・`--p95-limit-us N`（1〜3600000000 µs・既定 50000 µs）・`--package-limit-bytes N`（1〜999999999999999・既定 1000）・`--overall-timeout-sec N`（実行全体の上限時間・1〜86400 秒・既定 14400。超えたら子を止めて record を書き exit 10・`message` は `overall time limit exceeded`。#364）・`--g-budget-seconds N`（G の探索予算・1〜921600 秒・既定 3600）・`--i-device cpu|gpu`（I の証拠種別の申告・既定 cpu。CLI の train は現状 CPU 固定のため gpu は人の申告）・`--help`（使い方を JSON 1 行で出して exit 0）
- 必要環境: Mac（Apple Silicon）・Python 3.9 以上・`make py-sync` 済みの `trainer/.venv`・MLX CPU・`cargo fetch --locked` 済みの依存（通信を伴うため承認を得てから実行する。`make setup` は cargo の依存を取得しない。REQ-38）
- 環境変数: `FANDHE_EDGE_BIN`（`/` を含む相対・絶対パス。存在しない・実行できないなら起動前に引数エラー exit 64。未設定なら `cargo build --locked` で 1800 秒・ビルド失敗は exit 70。差し替えた CLI が cargo のビルドした CLI とバイト単位で同一でない限り D は失敗する〔代役の下では照合しない〕）・`FANDHE_EDGE_MAKE_CMD` / `FANDHE_EDGE_CARGO_CMD`（**絶対パスの実行ファイル**。テスト用。どちらか設定時は `evidence_hint:"test_harness"` に変わり、`otool` は実行されず `direct_libraries:null`）
- 通信抑止（REQ-38）: A 以外の子プロセスに `CARGO_NET_OFFLINE=true` を渡す。`cargo build --locked` / `cargo test --locked` でビルド・テスト。未構築依存の場合は失敗
- 実行フロー: A→K の順で各項目を実行。最初の `failed` 項目で以降の項目は `not_run`（`previous_item_failed`）になる。E・J は B が無ければ起動前に引数エラー（exit 64）。SIGINT・SIGTERM・SIGHUP で中断時は子を止めて `record.json`・`record.md` を書く（当時点までの結果。中断項目の `reason` は `interrupted`）。項目の開始前（入力の採取・CLI のビルド・環境の採取の途中）の中断でも書き、選んだ項目はすべて `not_run` / `interrupted`、未採取の `environment`・`inputs` は `null`（ビルド中の中断では `inputs` は値あり）。ハンドラは印を立てるだけで、子の待機ループ（20 ミリ秒ごと）と項目の境目で印を見て子のプロセスグループを止める。印が立っていれば項目がすべて完了していても最終結果は中断（exit 70）。fixture が読めない・CLI のビルド失敗は `record.json` なしで exit 70
- 出力: stdout に JSON 1 行（`{"code":"...","message":"...","record":"record.json"}`）+ `<work-dir>/record.json`・`record.md`
- 終了コード: 0（要求項目すべて `ok`）・10（1 項目以上 `failed` / `not_run`、または全体の上限時間の超過）・64（引数エラー。`--items E`・`J` で B が無い・`FANDHE_EDGE_BIN` が実行不可を含む）・70（実行環境エラー・中断・項目の想定外の例外〔`reason:"internal_error"`〕。中断時と `internal_error` 時も `record.json` あり。中断時の stdout は `{"code":"runtime_error","message":"interrupted","record":"record.json"}`）
- 作業ディレクトリ: umask 077・chmod 700（ユーザーのみ読み書き可。中に生の stdout・入力ファイルがあるため共有・転記しない）
- G〜J は実 trainer（CPU）を使い、H は子孫の確認に固定パスの `/bin/ps`・running 待ちに最大 120 秒、G は `--g-budget-seconds` + 300 秒の上限を持つ。H の子孫の確認は CLI 自身が止めたことを見るため、ラッパーの後始末（グループ KILL）を外して起動する。I の再現性の合否・回帰の多寡の解釈は人が行う（スクリプトは出力の整合まで）
- 人の担当: 実機での実行。`evidence_hint` の確認（MAKE_CMD / CARGO_CMD 無い場合は `requires_human_review`、有れば `test_harness`）。`bin_override:true` 時は「差し替えた CLI は実証拠にならない」を確認。`--quiet-machine` は人の申告で、実際に他のアプリを閉じた静かな状態のみを「実機」として扱う。E は学習データ（`train.jsonl`）のみ使用（REQ-27）
- Agent の範囲: スクリプト・手順書の準備まで。実機での実行・確定は人が行う。テストハーネス結果（MAKE_CMD / CARGO_CMD 設定時）を実機証拠と混ぜない
- 記録: `<work-dir>/record.json`・`record.md` の内容を、手順書 §9 の記録簿かコミット本文に残す（上の「実機前提テスト」の記録先。パス・ログは含めない。step の stdout・stderr は `<work-dir>/**/steps/` に保存）。記録は許可リスト方式（工程ごとに決まった欄だけを組み立て、最後の関門で許可されたキー以外の文字列を `<redacted>` に伏せる）。CLI の `message` は記録されず `message_bytes`・`message_sha256` になり、`infer` の `predicted_label` は `predicted_index` になる
- 前提・詳細・注意点: [docs/design/real-machine-check-procedure.md](docs/design/real-machine-check-procedure.md)（`reason` の語彙の一覧は §5、運用上の注意〔色を強制する環境変数・SIGKILL / SIGQUIT・出力先の変更〕は §3-5。#365）

### `env -i` 環境での推論（TASK-32.3・#115・REQ-32）

- `crates/runtime/tests/env_isolation.rs` は、環境変数を空にした子プロセスで C1・C3 の fixture 推論が exit 0 になることを確かめ、既定の `make test` で実行される（unix 限定。rust-ci の Linux・macOS runner で実行。証拠種別: テストハーネス）。実機前提へ移す差分は「優先度定義」の回帰検出の後退（P0）に当たる
- CLI `fandhe-edge infer` の `env -i` 下での起動確認は、`scripts/check-runtime-linkage.sh` が `infer --help` だけを `env -i PATH=/usr/bin:/bin` で起動して行う（help のみの smoke。失敗すれば D は `unexpected_exit_code`）。未追加なのは、配布パッケージを読んで推論そのものを `env -i` 下で実行する確認（別課題）。`env -i` 下の推論の確認は推論ランタイム層（`env_isolation`）に限る
- `make check-runtime-linkage`（`scripts/check-runtime-linkage.sh`。cargo は `--locked` で起動し、CLI の場所は cargo の報告から取って `cli_bin:` の行で出す）は Mac 実機で人間が実行し、`otool -L` で Python・MLX への動的リンクが無いことと `env -i` 実行の結果を「実機」として、上の「実機前提テスト」の記録先（手順書の記録欄かコミット本文）に記録する（`real-machine-check` の D は stdout の後ろから見て最初の `OK: tool=` の行と `cli_bin:` の行を使う）。Linux の `ldd` の結果は補助で、Mac 実機の証拠にはならない。未実施の間は「未実施」と書く

### 閲覧用 HTML レポート（REQ-35・M11）

- `python3 scripts/report_html.py --project <dir> [--out <file>] [--no-input-text]`（既定の出力は `<dir>/report.html`。stdout は出力パス 1 行）。標準ライブラリのみ・通信なし・JS なし。プロジェクトは読み取りのみで、出力先の symlink は辿らない
- 評価節は `candidates/<選ばれた候補>/evaluation_report.json` を表示するだけで、指標は計算しない（評価契約）。ファイル欠落の節は「なし」と表示して続行する。テストは `trainer/tests/test_report_html.py`

### 実行環境（uv venv）を要するテスト（issue #258）

- `crates/train/tests/real_trainer.rs` は実 `trainer/`（MLX・C1/C3・ONNX 書き出し）を Rust の `run_train` から起動して学習ジョブを完走させる（REQ-18/19/34/39。証拠種別: テストハーネス・合成データ・CPU）。`make py-sync` 済みの `trainer/.venv` と MLX CPU が必要で、`rust-ci` の 3 OS runner には無いため `#[ignore]` で既定の `make test` から分離している
- 実行コマンドは `make test-trainer-integration`（`scripts/test-trainer-integration.sh` の `specs` に並べたテスト〔本節の `real_trainer.rs` のほか、`sandbox_pipeline_real_trainer.rs`・`pipeline_real_trainer_qwen2.rs`・`pipeline_real_trainer_autoregressive.rs`〕を `--ignored --exact` で 1 件ずつ起動し、各起動の出力で `1 passed` を検査する）。`python-ci`（macos-15 arm64。main への push と `workflow_dispatch`）とローカルの `make ci` で実際に実行される。GPU・実機測定を伴わないため上の実機前提テストとは別扱いで、CI で実行されない形にする差分は「優先度定義」の回帰検出の後退（P0）に当たる
- `rust-ci` では `ignored` と報告され、Windows は `#![cfg(unix)]` で対象外（`run_train` が `UnsupportedPlatform`）

### PoC-26 の実機前提テスト（REQ-41・TASK-41.1-5・#390）

- トークナイザーの golden 照合は実物の `tokenizer.json` と `fixtures/poc26/tokenizer_golden.json` が要るため、環境変数 `FANDHE_EDGE_QWEN_DIR` が無い間は skip する（人間が実機で実行。手順は [docs/design/poc26-tokenizer-golden-procedure.md](docs/design/poc26-tokenizer-golden-procedure.md)）: `FANDHE_EDGE_QWEN_DIR=<dir> uv --no-config run --locked --directory trainer pytest tests/test_poc26_tokenizer.py -k golden`
- 学習・採点 CLI（`trainer/tools/poc26/lora_poc.py`）の実重みでの確認（往復・参照との突き合わせ・CPU 決定性）は人間が実機で行う。`train`・`predict`・`probe` は #387 で記録した sha256 を必須引数（`--model-sha256`・`--config-sha256`・`--tokenizer-sha256`・`--tokenizer-config-sha256`。64 桁の小文字 16 進）で受け、不一致は終了コード 64。`predict` は学習時に記録した `--adapter-sha256`（`adapters.safetensors` 全体のハッシュ。設定は metadata に入り同時に守られる）も必須。`--out-dir` は存在しない新規ディレクトリで、失敗時は一時ディレクトリを消すため同じ `--out-dir` で再実行できる（追補 1 の 10 節）。手順・合格条件・記録欄は [docs/design/poc26-preregistration-addendum-1.md](docs/design/poc26-preregistration-addendum-1.md) の 6 節。CI の pytest は合成モデル・CPU のテストハーネスのみ（実機の証拠にならない）

- Rust 推論ランタイムの実物 `tokenizer.json` との全件一致（`fixtures/preprocess/tokenizer_vectors.json` の 23 件。REQ-41・TASK-41.4-5・#413）も実機前提（`#[ignore]`。`rust-ci` では `ignored`）: `FANDHE_EDGE_QWEN_DIR=<dir> cargo test -p fandhe-edge-runtime --test tokenizer_golden -- --ignored --exact req41_real_tokenizer_vectors_all_match`。環境変数が無いまま実行すると失敗する。合成 tokenizer での全件一致は既定の `make test` で実行される（`env_isolation.rs` の `env -i` を含む）

- Qwen の演算ごとの処理時間の計測（REQ-41・TASK-41.7-7・#421）は 1.5B 形状の重い計測で正しさの検査ではないため `#[ignore]`（要 `--release`・数十秒・約 0.5 GB）: `cargo test -p fandhe-edge-runtime --release --test qwen_ops_timing -- --ignored --nocapture`。証拠種別はテストハーネス（合成重み）で、結果は [docs/design/qwen2-scoring-onnx-ops.md](docs/design/qwen2-scoring-onnx-ops.md) の 7 節

### 学習ワーカーの起動契約（Issue #12）

- 学習ワーカー（`trainer/`）は `package = false`（配布パッケージを持たないスタブ）のため、外部プロセスからの起動は唯一の起動口 `trainer/launch.py` を経由する契約とする: `<venv の python> -I trainer/launch.py train --request <path>`（`-I` 隔離モード必須。`trainer/launch.py`・`trainer/src/fandhe_edge_trainer/cli.py`・`trainer/src/fandhe_edge_trainer/supervisor.py::worker_argv` のモジュール docstring 参照）
- `PYTHONPATH` の手動設定を前提にした呼び出し（`python -m fandhe_edge_trainer ...`）への回帰・新規追加は P1
- Rust 側（`crates/train`）は `WorkerLauncher`（`crates/train/src/process.rs`）がこの起動口を `-I` 付きで起動する

## レビュー観点

### セキュリティ（P0 中心。`.claude/rules/security.md`・`.claude/rules/dependency-policy.md`・`.claude/rules/licensing.md`）

| 観点 | 確認内容 | 優先度 |
| ---- | ---- | ---- |
| 秘密情報 | 実トークン・API キー・接続資格情報がコード・テスト・fixture・ドキュメント・hooks・`settings.json` に含まれていないか | P0 |
| データの混入 | 学習・評価データの本文（個人情報・機密情報を含みうる）は、ログ・エラーメッセージ・fixture・ドキュメント・コミットメッセージ・PR 本文・PR のコメント・Issue のどこへも転記しない（`.claude/rules/security.md`）。自動レビューでは、差分とコミット本文（`git log <merge-base>..<head>`）に転記が無いか（件数・ハッシュ・行番号で示しているか）を確かめる。それ以外の場所は自動レビューで確かめられない（「レビューに渡るもの」）が、禁止の範囲からは外れない | P0 |
| ガード層: 経路の閉じ込め | CLI・MCP・TUI から渡されるパスについて、`../`・絶対パス・symlink によるルート外参照を、正規化後にルート配下であることの確認（`safe_join` 相当）で拒否しているか（REQ-39・PoC-20） | P0 |
| ガード層: 形式の許可制 | 読み込むモデル・データの形式を許可リストで判定しているか。pickle 偽装・非 ONNX ファイル・非対応の `kind` を拒否しているか（REQ-39） | P0 |
| ガード層: 資源の上限 | 1 件あたりの処理時間・RSS・ファイルサイズ（読み込み前に確認）に上限があるか。長さ・件数を上限検証してからアロケーションに使っているか。子プロセス・長時間処理にタイムアウトがあるか（REQ-39） | P0 |
| ガード層: 完全性と版 | 配布パッケージ・モデルを sha256 で検証し、不一致なら拒否しているか。読み取り専用配置への書き込みを拒否しているか。`kind_version` を許可リストで検証しているか（REQ-39） | P0 |
| ガード層の迂回 | TUI・MCP・内部 API から、CLI と同じガード層を通らずに処理へ到達する経路を追加していないか | P0 |
| 安全でない逆シリアル化・コード実行 | `pickle`・`torch.load`（`weights_only=False`）・`eval` / `exec`・非 safe な `yaml.load` を使っていないか。`subprocess` を `shell=True` で呼んでいないか | P0 |
| インジェクション | CLI 引数・定義ファイル・MCP リクエストを子プロセス起動・パス・シェルへ未検証で連結していないか | P0 |
| ローカル完結 | 推論・学習・評価の実行時に本ツール起因の通信（テレメトリ・自動更新・重み / データの自動ダウンロード）を発生させていないか（REQ-38） | P0 |
| MCP の公開範囲 | MCP サーバーをネットワークインターフェースへ公開していないか（ローカル〔stdio 等〕に限る）。学習・削除など副作用の大きい操作を推論・参照系と分けて公開しているか（REQ-36・REQ-37） | P0 |
| 外部入力の検証 | 定義ファイル・学習 / 評価データ・モデルファイル・CLI 引数・MCP リクエスト・学習ワーカーの出力の経路で `unwrap`・`expect`・添字アクセス（`[]`）を使わず、`get()`・`try_into()`・checked 演算で処理しているか | P0 |
| `unsafe`/FFI | `unsafe` の新規追加と、承認済み item の本体の変更が、同じ PR の `unsafe-allowlist.json` の更新と合っているか（出現・件数・`body_sha256`。本体を変えた記録は `approved_on`・`record` も今回の承認へ更新しているか）。`record` が指す承認の記録が実在するか。`unsafe` ブロックに `// SAFETY:` コメント（理由・維持すべき不変条件）があるか。許可リストを変える PR に `.github/CODEOWNERS` の持ち主の承認は必須でない（「台帳の持ち主」）。承認の記録が本物か（上の記録の実在とは別に、記録どおりの承認が実際にあり、その範囲が今回の変更に及ぶか）は、誰も確かめない（2026-12-08 利用者の決定。自動開発を優先してリスクを受容）。自動レビューは上の差分で確かめられる条件だけを判定し、この条件は変えない。実装前の明示の承認（`.claude/rules/coding-rust.md`）は変わらず要る | P0 |
| 依存の追加・更新 | Rust 依存が `=x.y.z`、Python 依存が `==x.y.z` の完全固定か（lock ファイルのコミットを含む）。Rust は `[workspace.dependencies]` に集約されているか。git 依存・crates.io 以外のレジストリ・バージョン無指定の依存を追加していないか。依存の追加・更新・削除が、同じ PR の `dependency-approvals.json` の更新と合っているか（`make check-dependency-approvals`）。`record` / `basis` が指す承認の記録（名前・バージョン・目的・配置する層、ライセンス、メンテナンス状況、推移的依存・ネイティブビルドの有無、配布サイズ・推論レイテンシへの影響と承認日。置き場所は台帳の `record`・`basis` が指す先で、Rust は `.claude/rules/dependency-policy.md`「承認済みの依存」の表〔推移的依存は同じ文書の「承認時に確認した推移的依存」〕、Python は `trainer/pyproject.toml` 冒頭コメント〔pytest の推移的依存は `.claude/rules/coding-python.md`「ツール」〕。`docs/design/dependency-approval-flow.md` の手順 5）が実在し、今回の名前と版を記しているか。台帳を変える PR に `.github/CODEOWNERS` の持ち主の承認は必須でない（「台帳の持ち主」）。承認の記録が本物か（上の記録の実在とは別に、記録どおりの承認が実際にあり、その範囲が今回の変更に及ぶか）は、台帳を変えるかどうか（環境マーカーなど適用範囲だけを変える差分を含む）によらず誰も確かめない（2026-12-08 利用者の決定。自動開発を優先してリスクを受容）。自動レビューは上の差分で確かめられる条件だけを判定し、この条件は変えない。通信を伴う操作の前の明示の承認（`.claude/rules/dependency-policy.md`）は変わらず要る。例外: `tools/` の計測用の独立 crate（独自の `[workspace]`・`publish = false`）は、`[workspace.dependencies]` への集約と推移的依存の `locked` への記録を求めない。代わりに、直接依存が fandhe-ai 系だけで同じ版の `=x.y.z` 固定・台帳 `cargo_tools` に名前と版の記録があり、`Cargo.lock` と道具専用の `deny.toml` をコミットしているか。推移的依存は、その版のタグの fandhe-ai の `Cargo.lock` から抜いた一覧 `tools/<名前>/fandhe-ai-lock.json` と name・version・checksum が全件一致し、一覧の変更が台帳の `transitive_sha256` の更新（承認の記録）と同じ PR にあるか（`make check-dependency-approvals`・`make deny-tools`。`.claude/rules/dependency-policy.md`「計測用の独立 crate（tools/）」） | P0 |
| ライセンス | crate・パッケージのライセンス表記が `MIT OR Apache-2.0` になっているか。GPL / LGPL / AGPL・MPL-2.0 等のコピーレフト系の依存を導入していないか | P0 |
| 重み・データのライセンス | 事前学習済み重み・語彙・データセットの取得・同梱・配布パッケージへの埋め込みについて、ライセンス・再配布可否を示したうえで事前に承認者の明示の承認を得て、その記録をコミット本文に書いているか（PR 本文はレビューに渡らないため記録先にしない。#774）。記録は、対象（名前・版か sha256・取得元）、ライセンス、再配布可否、容量、承認の日付・承認者（役割）・issue か PR の番号で、対象が差分と合っているか。記録が無い・対象が合わないときは指摘する。自動レビューが判定するのは、差分に現れるもの（同梱・埋め込み・取得するコードや手順）と記録が合っているかだけで、差分に現れない手元での取得は確かめられない。承認の記録が本物か（記録どおりの承認が実際にあり、その範囲が今回の変更に及ぶか）は、「依存の追加・更新」と同じく誰も確かめない（2026-12-08 利用者の決定）。取得の前の明示の承認（`.claude/rules/dependency-policy.md`「事前学習済み重み・外部データ」）は変わらず要る | P0 |

### アーキテクチャ・設計整合（`.claude/rules/coding-rust.md`・`CLAUDE.md`）

| 観点 | 確認内容 | 優先度 |
| ---- | ---- | ---- |
| 層構成 | 変更が spec の 6 層（共通コア: 定義ファイル・判定型・正準化ハッシュ／データ契約: 検査・分割と凍結・来歴／学習ワーカー: 候補学習・選定・選択口・ジョブ管理／評価器: 指標・有意性・回帰・診断／成果物・推論 SDK: 配布パッケージ・推論ランタイム／操作アダプター: CLI・TUI・MCP・ガード層）の想定責務に収まっているか | P1 |
| 依存方向 | 層間の一方向依存が保たれ循環がないか。共通コアが他のどの層にも依存していないか。複数 crate が共有する型が下位 crate に置かれているか | P0 |
| 推論の学習非依存 | 推論ランタイム・配布パッケージの経路に、学習側の依存（Python・MLX・学習用 crate）を持ち込んでいないか（REQ-32。Python・MLX が PATH に無い環境でも推論が成功すること） | P0 |
| 評価器の一元化 | 評価ロジック（指標・有意性判定）を評価器（TASK-24.1）以外の層・学習ワーカー側に再実装していないか | P0 |
| アダプターの薄さ | CLI・TUI・MCP に業務ロジックを置いていないか。TUI・MCP が CLI と同じ入出力契約を使っているか（REQ-33・REQ-36・REQ-37） | P1 |
| 正準化ハッシュの一元化 | 正準化・ハッシュ計算の規則が 1 箇所に集約され、他層で独自に計算していないか（REQ-15） | P1 |
| `docs/spec` 非依存ビルド | コード・`build.rs`・テスト・学習スクリプトが `docs/spec` 配下を読み込んでいないか（`docs/spec` 抜きでビルド・テストが成立するか） | P0 |
| spec 参照規約 | spec の内容を引用・要約する箇所に REQ-n・TASK-n・M-n・PoC-n が併記されているか（spec ファイルの丸ごとコピーになっていないか）。`docs/spec` 配下自体を本リポ側で編集していないか | P1 |
| エラーハンドリング | ライブラリコードが `Result` を返し panic させていないか | P0 |

### 評価契約（`.claude/rules/evaluation-contract.md`）

| 観点 | 確認内容 | 優先度 |
| ---- | ---- | ---- |
| 分割と凍結 | 分割が group 単位で、seed・分割規則・各分割のハッシュを記録しているか。評価データのハッシュが記録と一致しない場合に処理を停止しているか（fail-closed）。評価データが無い場合に `status:"skipped"`・exit 0 とし、評価済みを装っていないか（REQ-17） | P0 |
| 評価の独立性 | 評価の前後でモデル（重み・語彙・校正・しきい値）と評価データのハッシュが一致することを確認しているか。推論関数に `input` 以外（正解ラベル・分割情報・評価データの統計）を渡していないか（REQ-27） | P0 |
| 最終 test の 1 回適用 | 凍結した最終 test を 2 回以上適用できる経路、最終 test の結果を見て候補・しきい値を選び直す経路を作っていないか。選定が validation で行われているか（REQ-27） | P0 |
| 有意性判定 | 下限基準（majority）との比較が McNemar 検定（p < 0.05）か。複数候補の比較で Holm 補正を行っているか。件数不足を「判定不能」として返し、合格扱いにしていないか（REQ-25） | P0 |
| 指標の扱い | 分母が 0 の指標を `null` とし平均から除外しているか（0 や 1 で埋めていないか）。型の正しさと意味の正しさを別々に数えているか（REQ-24） | P1 |
| 推論の一致 | 1 件ずつの推論とバッチ推論の結果が全件一致することを機械照合するテストがあるか（REQ-28） | P0 |
| 入出力契約 | 終了コードが 7 種（`ok`=0・`judged_fail`=10・`out_of_scope`=11・`pending`=12・`limit_exceeded`=20・`invalid_input`=64・`runtime_error`=70）から外れていないか。CLI の出力が 1 呼び出し 1 JSON（例外は `infer --input-file` の 1 行 1 JSON のみ。`--out` 付きは結果行をファイルへ書き、stdout は `{"step":"infer","status":"ok","count","sha256"}` の要約 1 つ。OUT が既存・cwd 外・`..`・絶対パス・親なし・symlink は計算前に `invalid_input`〔64〕、書き込み失敗は `runtime_error`〔70〕。上書きしない。#459）か。エラーが機械可読な `code` / `message` の JSON か（REQ-21・REQ-33） | P1 |
| 契約の破壊的変更 | JSON 出力・終了コード・引数・配布パッケージ形式を変える差分が、`!` と `BREAKING CHANGE:` 付きのコミットになっているか。変更ごとに実装前に承認者の明示の承認を得て、その記録（日付・承認者・issue か PR の番号）をコミット本文に書いているか（PR 本文はレビューに渡らないため記録先にしない。#774）。記録が無ければ指摘する | P1 |
| 決定性 | 乱数の seed を引数で受け取り、グローバルな乱数状態に依存していないか。浮動小数を `==` で比較せず許容差（1e-9）を明示しているか。GPU 学習の非決定性をテストの許容幅拡大で吸収していないか | P1 |
| 証拠の種別 | 測定値・判定を記録する箇所（ドキュメント・コミット本文・テスト名）に証拠の種別（テストハーネス / 模擬 / 推定 / 実機）が明記されているか | P1 |

### 保守性・自己補修性

| 観点 | 確認内容 | 優先度 |
| ---- | ---- | ---- |
| 構造化された戻り値 | 公開 API の戻り値・判定結果・状態が、将来拡張できる構造を持つ型（enum 等）か（真偽値・フラットな文字列で済ませていないか） | P1 |
| スタブの明示 | 未実装・簡易実装箇所が「実装済みを装って」いないか。ドキュメントコメントに将来仕様と対応する REQ-n が明記されているか | P0 |
| コメント規約 | crate・モジュールの入口に `//!`、公開 API に `///`（Python は docstring）で役割要約があるか。呼び出し元・呼び出し先の文脈、他層との契約が書かれているか。逐語説明や spec 本文の長い引用になっていないか（`.claude/rules/code-comment-style.md`） | P2 |
| テストと REQ-n の対応 | 挙動が REQ-n に対応づけてテストされ、テスト名またはドキュメントコメントに ID が記されているか。期待値が具体値で書かれているか（真偽値のみの assert に頼っていないか）。統計計算に既知の数値例による具体値の assert があるか | P1 |
| テストの一時ディレクトリ | 共有の置き場所の例外（オーナー判断 2026-11-25・#794）: 例外を適用するのは、テストを動かすジョブの runner が GitHub ホストのラベル（`ubuntu-latest`・`macos-latest`・`macos-15`・`windows-latest`）だと workflow で確かめられる間だけ。その間は、共有の `/tmp` を含め、他人が使う UID が親のディレクトリのエントリを差し替える場面をテストの脅威の範囲に入れず、置き場所の親の所有者・権限の条件を求めない。差分がこの指定（`runs-on`、再利用 workflow の `runner-label`・`runner-json` の変更や削除、`container:`、テストを動かすジョブの追加）を変える、または確かめられない場合は、再帰削除する root の置き場所に親の所有者・権限の条件（他人が使う UID が書き込めないこと）を求めて P1。手元の PC は開発者が自分で管理する機械で、他の利用者を足せるのは本人だけ。本人の機械の設定はレビューの範囲外（オーナー判断 2026-11-25・#794）。確かめるのは作り方だけ: root は実行ごとに推測できない名前で `create_dir`（排他的。Unix は作成時から `0700`）で作り、消すのは自分が作った root だけ。置き場所は `CARGO_TARGET_TMPDIR` か `std::env::temp_dir()`。ソケット用は `/tmp` も可。指摘するもの: 固定名・PID と連番の名前・`create_dir_all` での使い回し、その実行が作っていないものの削除。本番のコード（`#[cfg(test)]` の外・`trainer/`・`scripts/`）の基準は変えない。ただし、その実行が作っていないものの削除は、実行環境を問わず P1 | P2 |
| スコープ外事項の追跡 | 実装・レビュー中に見つかったスコープ外の事項が、当該 PR に混入していないか（混ざっていれば別 PR へ分けるよう指摘する）。差分やコミット本文でスコープ外と分かる事項（差分から外したものも、最初から実装しなかったものも含む）について、差分かコミット本文（`git log <merge-base>..<head>`）に切り出し先の Issue 番号（spec 側の変更が要る事項は、本リポの Issue ではなく spec 側の課題としてユーザーへ報告した旨。起票しないと承認者が決めた事項は、その旨）があるか（`.claude/rules/out-of-scope-tracking.md`）。自動レビューが確かめるのは番号・旨の記載の有無までで、Issue の実在と中身はレビューから見えないため、マージの前に人が確かめる | P1 |

### 再利用・アセット化

本ツールは利用者ごとの用途に合わせた判定モデルを作る汎用ツールであり、特定用途の前提をコードに持ち込まないことが転用性の前提になる。評価ロジック・正準化ハッシュの一元化は「アーキテクチャ・設計整合」節で扱うため、ここでは重ねて指摘しない。

| 観点 | 確認内容 | 優先度 |
| ---- | ---- | ---- |
| 汎用処理の分離 | 複数の層・工程が使う汎用処理（パスの閉じ込め検証・サイズ上限付きの読み込み・JSON エラー応答の組み立て等）が下位層の 1 箇所に置かれ、CLI・TUI・MCP・学習ワーカーへ複製されていないか | P1 |
| 用途固有値のハードコード | 特定用途のラベル名・入出力構造・データセット名・ファイルパスを、定義ファイルや引数ではなくコードへ埋め込んでいないか。共通コア・推論ランタイムに特定用途の前提を持ち込んでいないか | P1 |
| 契約値・上限値の集約 | 終了コード・資源上限（REQ-39 の暫定値）・有意水準・浮動小数の許容差・`kind_version` の許可リストが、名前付き定数や設定として 1 箇所に集約されているか（同じ値のリテラルが複数箇所に散在していないか） | P1 |
| 拡張点の閉じ方 | 新しいモデルの種類を選択口（学習ワーカー層。REQ-18〜20）へ追加する際に、共通コア・評価器・既存の種類の実装の改変を要しない構造になっているか（種類ごとの分岐を上位層へ散らしていないか） | P1 |
| 推論ランタイムの単体利用性 | 推論ランタイムが配布パッケージだけを入力として、本リポの他の crate（学習ワーカー・操作アダプター）なしに組み込み利用できる API になっているか（REQ-32） | P1 |
| PoC からの移植 | PoC のコード・データを流用する場合に、本リポへ移植したうえで出典の PoC-n が記されているか（`docs/spec` 配下を直接参照していないか） | P1 |
| 利用者向けドキュメント | 公開 API・CLI の JSON 入出力・配布パッケージ形式を追加・変更する差分で、README・利用例・ドキュメントコメントが同じ PR で更新されているか。`docs/design/cli-contract.md` に書いた契約（`register` のデータの取り込みと作り直し判定・`train --kind`・`select --kind` と選定記録の `explicit_kinds`・`base_model`・`--batch-size`・入力表現の宣言・`qwen2_lora` の自己完結パッケージ・`evaluate`・`package`・`infer` の JSON 出力・終了コード・照合の規則）を変える差分では `docs/design/cli-contract.md`（CLI 契約の詳細）も | P2 |

### 規約（表記・コミット）

| 観点 | 確認内容 | 優先度 |
| ---- | ---- | ---- |
| 日本語規約 | コード内コメント・ドキュメントが日本語で書かれているか。エラーメッセージ・ログ・CLI 出力・JSON・MCP レスポンス等プログラムの出力文字列が英語になっているか（`.claude/rules/japanese-style.md`） | P2 |
| Conventional Commits | コミットメッセージ（`git log <merge-base>..<head>`）が Conventional Commits 形式か。type/scope が英語、説明文が日本語になっているか（`.claude/rules/conventional-commits.md`）。codex が見るのはコミットで、PR タイトルは見ない（「レビューに渡るもの」）。squash で main に入るコミットは、マージする人が確定の直前に、画面（コマンドなら渡す値）に出た件名と本文を Conventional Commits に照らして確かめる | P2 |

### CI・ワークフロー

| 観点 | 確認内容 | 優先度 |
| ---- | ---- | ---- |
| 第三者 action の固定 | サードパーティ action はコミット SHA で固定されているか | P0 |
| `Fandhe-AI/actions` の例外 | `Fandhe-AI/actions` は組織内（first-party）の上流リポジトリであり、上記「第三者 action の固定」の対象ではない。reusable workflow への参照は組織方針（2026-08-18 オーナー判断）により可変タグ `@latest` の使用が認められている。`@latest` の使用・SHA pin への置き換えを求める指摘をしない。`release.yml` が呼ぶ `crates-release.yml` も `@latest` で参照する（2026-12-11 に SHA 固定の例外を撤回） | 指摘しない（例外） |
| runner 方針 | public リポジトリのため既定は GitHub ホステッドランナー。self-hosted の使用が許可されるのは次の 3 つの別枠だけ。(1) `ai-review.yml` が呼ぶ reusable workflow の review ジョブの provider 専用 runner（provider: codex・antigravity・local LLM。組織承認済み例外。codex は 2026-08-07、antigravity は 2026-12-05、local LLM は 2026-12-06）。(2) 上の例外とは別に、AI レビューの gate / preflight / post_feedback の light-public（`gha-light-public`。承認済み 2026-12-09）。指定してよい場所は `ai-review.yml` の `post-feedback-runner`（preflight と post_feedback）と `gate-runner`（gate）の値だけで、条件は Fandhe-AI/actions の `docs/runner-policy.md` §3 が正。wrapper の入力以外の runner 宣言（`runs-on`・`runner`・`runner-label`）には (2) を使わない。(3) 上の 2 つとは別に、軽量の job（条件は同 §3。要点: ビルド・テスト・Docker・sudo・apt・`GITHUB_TOKEN` 以外の secrets・公開などの影響の大きい書き込み・PR のコードを扱う `pull_request_target` / `issue_comment` を使わない job）は単独の `runs-on: gha-light-public` 可（承認済み 2026-12-10。`[self-hosted, gha-light-public]` などの配列は不可。前提は repo の PR の作成が `collaborators_only` で fork PR が来ないこと。§3）。(1)〜(3) 以外の self-hosted は GitHub ホステッドランナーになっているか | P0 |
| permissions | ワークフロー・ジョブの `permissions` が最小権限で明示されているか | P0 |
| secrets の扱い | secrets が `pull_request` イベントのログへ出力されていないか。`${{ }}` を `run` へ直接埋め込まず `env` 経由で渡しているか | P0 |
| `ci.yml` の現状 | `ci.yml` は稼働中（`workflow_dispatch`・`pull_request`・main への `push` で発火）で、集約ジョブ `ci-complete` と各ジョブの check（`lint-docs / *`・`rust-ci (ubuntu-latest) / *`・`rust-ci-default-features (ubuntu-latest)`。PR に出ない macOS・Windows の check は必須にしない）が必須チェックに登録されている。発火条件（`pull_request`・main への `push`）を外す・絞める差分がないか（外すと必須チェックが PR に報告されず、全 PR のマージがブロックされる）。ただし `pull_request` を必須チェックのある main 向け（`branches: [main]`）に絞るのは除く（必須チェックは main〔既定ブランチ〕にだけ付くため。組織の CI 方針・Fandhe-AI/actions#227）。ジョブ・check 名の観点は下 2 行で確認する | P1 |
| `ci.yml` への変更 | `ci.yml` を変更する差分では、main への push と `workflow_dispatch` で 3 OS matrix（Linux・macOS・Windows）を維持しているか（PR は ubuntu だけ。2026-12-08 の組織の決定）、集約ジョブ `ci-complete` の `needs` に全ジョブが含まれているか、本リポに存在しない `make` ターゲット・`scripts/` を前提にしたジョブが混入していないかを確認する | P1 |
| 必須チェック名の変更 | ジョブ ID・`name:` の変更で check 名（`ai-review / ai-review-gate`・`ci-complete`・`lint-docs / *`・`rust-ci (ubuntu-latest) / *`・`rust-ci-default-features (ubuntu-latest)`。PR に出ない macOS・Windows の check と `python-ci` は必須に入れない。matrix の OS の追加・削除を含む）が変わる差分に、ruleset の必須チェックの更新手順（マージ前の置換）がコミット本文に記載されているか。置換は当該 PR のマージ前に行う操作のため、`docs/design/` の手順書へ足しただけでは代わりにならず、コミット本文で確かめる（「レビューに渡るもの」）。旧名のまま残ると全チェック pass でもマージがブロックされる | P1 |
| 台帳の持ち主 | `.github/CODEOWNERS` は `dependency-approvals.json`・`unsafe-allowlist.json`・`.github/CODEOWNERS` の持ち主を指定している（2026-11-27 利用者の決定・#774）。2026-12-08 の利用者の決定で ruleset `ledger-approval` を削除した（他の repo の設定に合わせるため）。これらを変える PR に持ち主の承認は必須でなく、承認の実在をサーバー側で確かめる仕組みは今は無い。持ち主の承認の有無は差分から確かめられないため指摘しない。`.github/CODEOWNERS` からこの 3 つの指定を外す・持ち主を変える・後ろの行で上書きする・パターンを狭める差分がないか | P1 |
| `release.yml` | `workflow_dispatch` 限定で、Fandhe-AI/actions の `crates-release.yml` を呼ぶ。全 member が `publish = false`（crates.io の公開名・公開方針は未確定）のため公開対象は 0 件で、実行しても package ジョブの対象の解決で失敗する（fail-closed）。公開対象が 0 件であること自体は指摘しない。environment `crates-io-release`（required reviewers・main のみの deployment branch policy）が未作成であることも、公開対象が 0 件の間に限り指摘しない。member の `publish = false` を外す・公開対象を足す差分では、environment の作成と保護ルールをマージ前に人が確かめる旨がコミット本文にあるかを確かめ、無ければ P1 とする（environment の有無は差分から確かめられないため）。呼び出しジョブの `permissions` が `contents: read` を超える差分（`auth: token` での `id-token: write` を含む）・`secrets: inherit`・`uses:` の参照を `@latest` 以外（SHA・ブランチ名など）へ変える差分は、上の「permissions」「secrets の扱い」の優先度で指摘する | 指摘しない（既知の暫定状態） |
| `macos-15` ランナーの指定 | GitHub 公式ドキュメント（https://docs.github.com/en/actions/using-github-hosted-runners/using-github-hosted-runners/about-github-hosted-runners の標準ランナー一覧）では、`macos-15`・`macos-latest` は ARM64（Apple Silicon）、Intel（x64）は `macos-15-intel`・`macos-13` 等の別ラベルである。したがって arm64 が必要なジョブの `runs-on: macos-15` は適切なラベルであり、arm64 用ラベルへの変更を求める指摘をしない。Intel 系ラベル（`-intel`・`-large`・`macos-13`）で arm64 を要するジョブを動かす差分は通常どおり P1 とする | 指摘しない（公式ドキュメントに基づく） |
| `update-external.yml` の `runner-json` | `runner-json` は folded block scalar（`>-`）で JSON 文字列 `"ubuntu-latest"`（二重引用符込み、バックスラッシュなし）を渡す正しい記法であり、`fromJSON` で `ubuntu-latest` に解決される。エスケープの誤りとして指摘しない | 指摘しない（正しい記法） |
