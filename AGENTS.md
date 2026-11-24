# AGENTS.md

## 本書の用途

本書は `.github/workflows/ai-review.yml`（`Fandhe-AI/actions` の `ai-review` reusable workflow を呼ぶ wrapper。check 名 `codex / preflight`・`codex / review`・`codex / post_feedback`）が Codex による PR 自動レビューの基準として読む、リポジトリ固有のレビュー観点集である。

- Codex の既定 prompt は **PR の base コミットの本書** を読む。そのため本書への変更は、当該 PR のレビューには反映されず、**マージ後の次の PR から実効** になる
- 本書は日本語で記述する。プログラムの出力文字列（エラーメッセージ・ログ・CLI 出力・JSON）や識別子・コマンドは原語（英語）のままでよい
- `docs/spec`（`fandhe-edge-model-spec` submodule）は private であり、レビュー実行環境からは読めない前提とする。レビューでは spec 本文との一致を判定材料にせず、**REQ-n・TASK-n・M-n・PoC-n の併記があるか** という、diff だけで確認できる観点に限定する。ID が欠けた spec 由来の変更は「spec 参照規約」観点（P1）として指摘する
- Rust の crate は `crates/<name>/` の 1 階層に置く。TASK-15.2（#28）で `crates/core`（`fandhe-edge-core`。共通コア）・`crates/cli`（`fandhe-edge-cli`。操作アダプターの CLI）を、TASK-17.1-1（#44）で `crates/data`（`fandhe-edge-data`。データ契約）を、TASK-24.1-1（#59）で `crates/eval`（`fandhe-edge-eval`。評価器）を作成した。#117 で `crates/runtime`（`fandhe-edge-runtime`。成果物・推論 SDK）、TASK-39.2-1（#153）で `crates/guard`、issue #177 で `crates/train` も作成済み。TUI・MCP の crate は後続 TASK で追加する。本書の層区分は spec の 6 層（共通コア・データ契約・学習ワーカー・評価器・成果物 / 推論 SDK・操作アダプター）に従う
- 本書の各観点の詳細な根拠は `.claude/rules/`（`security.md`・`evaluation-contract.md`・`coding-rust.md`・`coding-python.md`・`dependency-policy.md`・`licensing.md`・`ci.md` 等）にある。本書と `.claude/rules/` が食い違う場合は、本書の優先度判定を正としつつ、食い違い自体を P2 として指摘する

## 優先度定義

| 優先度 | 意味 | 判断基準 | 扱い |
| ---- | ---- | ---- | ---- |
| P0 | マージブロック | セキュリティ・ライセンス・評価契約・アーキテクチャ根幹の違反、または回帰検出の後退（テストの skip・ignore・許容差の拡大等）・実装済みを装う偽装など品質ゲートの破壊 | 修正するまでマージしない |
| P1 | 強く推奨 | 規約違反・入出力契約の無承認変更・保守性の重大な低下 | 未対応のままマージ不可（ai-review の codex ジョブが fail する）。対応不要の場合はスレッドで理由を明示して resolve する |
| P2 | 提案 | 改善提案 | CI を fail させない。次回以降の改善提案として記録すればよい |

## 承認の台帳（`docs/design/approval-ledger.md`）

承認が要る変更は 5 種類（`unsafe`・依存・重み・データのライセンス・契約の破壊的変更・非公開の仕様）。承認者は承認の issue（本文かコメント）に承認を書き、その issue へのリンクを台帳に 1 行 1 承認（日付・種類・対象・承認者・承認の記録）で書く。本レビューには PR 本文も issue も渡らないため、承認の記録は台帳で確かめる。

- 承認者として認める役割は「開発担当」と「開発責任者」の 2 つだけで、台帳の承認者欄はこのどちらか。役割と GitHub アカウントの対応はマージする担当が持ち、リンク先の投稿者と突き合わせる。この 2 つは本書（base 版）が正で、PR 側の台帳や文書で増やせない
- レビュー観点の表で「台帳に行があるか」と書いた項目は、PR の head の台帳（作業ツリーの `docs/design/approval-ledger.md`）に、その差分に当たる行があるかを見る。当たる行とは、この PR の差分で台帳に足された行のうち、種類が合い、対象（crate・パッケージ名と版・ファイル・item・コマンド・JSON の欄など）が差分の範囲を含み、承認者欄が上の 2 つの役割のどちらかで、承認の記録の欄にこのリポの issue の URL（`https://github.com/Fandhe-AI/fandhe-edge-model/issues/<番号>`。`#issuecomment-` 付き可。`/pull/` は不可）がある行。当たる行が無ければ、その項目に書いた優先度で指摘する
- 次の行は当たる行に数えない: 日付が 2026-11-24 より前の行（過去の承認を写した記録で、新しい差分には当てない）、対象が差分と照らせない包括的な行（「依存全般」「`crates/` 配下」など。依存は名前と版、`unsafe` はファイルと item、契約はコマンドと欄・引数名まで書く）、この PR で書き換えた行、対象が「取り消し: 」で始まる行で取り消された行
- 行が本物か（リンク先で承認者が本当に承認したか・承認した範囲が差分と合うか）は、リンク先を読めない本レビューでは判定しない。台帳に差分がある PR では、マージする担当がマージ前に、足された行すべてのリンク先を確かめ、確かめられなければマージしない。main に既にある行は、新しい差分の承認に使えない（同じ承認の issue を使う場合も、差分ごとにその PR で行を足す）
- 台帳の既存の行を書き換える・消す差分は P1（取り消し・範囲の変更・訂正は新しい行で書く決まり）
- 台帳が変わった PR は自動マージしない。目印は `.github/workflows/approval-ledger-human-check.yml` の検査で、台帳が変わった PR にだけ付き、意図して必須チェックにしていない（必須でない検査が HEAD にあると implement-issue-tree の自動マージが辞退する）。この workflow を変える・消す・`paths` から台帳を外す・発火を止める差分は P0
- 残る穴: 共有の認証で `gh pr merge` を直接実行すれば、この目印では止まらない。これは自動マージの共有認証について受容済みのリスクと同じ扱いで、本書では追加の対策を求めない
- 種類「非公開の仕様」の行が要るか（spec の内容を載せる範囲・spec が検討中・未確定とした事項を確定扱いにする判断）は、spec を読めない本レビューでは判定しない（本書の用途の `docs/spec` の項）。要否と行の真偽はマージする担当が確かめる

## ビルド・テスト・回帰確認コマンド

`make` ターゲットを正とする（括弧内に実行される cargo コマンドを併記する）。

```bash
make fmt-check   # cargo fmt --all --check
make lint        # cargo clippy --workspace --all-targets -- -D warnings（既定 feature）
make test        # cargo test --workspace（既定 feature）
make deny        # cargo deny --locked check advisories bans licenses sources
make py-ci       # 学習ワーカー（trainer/）: ruff format --check・ruff check・pytest（`uv --no-config run --locked`。ユーザー設定の exclude-newer と衝突させない。ミラーは環境変数で指定）
make test-trainer-integration  # 実 trainer（MLX CPU）を Rust から起動する結合テスト（#[ignore] 分離分。issue #258）
make check-runtime-linkage  # 推論ランタイムの動的リンク確認（Mac 実機前提。make ci には含まれない。#115）
make real-machine-check  # Mac 実機での動作確認 A〜K（人が実行。make ci には含まれない。#354）
make ci          # lint-docs + check-workspace-manifest + 上記 6 つを一括実行
make doctor      # 環境診断のみ（何も導入しない）
```

- Makefile の `fmt`/`lint`/`test` は `Cargo.toml`（workspace）と `crates/*/Cargo.toml`（メンバー crate）の両方が揃っている場合に実行され、欠けると `skip:` を表示してスキップする（`deny` は加えて `deny.toml` を要する）。TASK-15.2 以降は両方が揃っているため、これらは実行される。`skip:` を「検証済み」として扱う記述・変更は P1
- workspace 作成後の PR からは、PR 本文にこれらのコマンドの実行結果が記載されているか（同じ PR で CI 設定を変更する場合はその diff にこれらのコマンドが含まれているか）を確認する。本節の未達は、個別に優先度を明記した項目を除き既定で P1 とする
- clippy 警告は 0 件を維持する。理由コメントなしで `#[allow(...)]` により警告を握りつぶす差分は P1。crate・モジュール全体に及ぶ広範な `#![allow(...)]` や、`unsafe` 関連 lint・外部入力の検証を隠す lint（`clippy::unwrap_used`・`clippy::expect_used`・`clippy::indexing_slicing` 等）の外部入力経路での抑止は、理由コメントの有無を問わず P0
- テストの skip・ignore・アサーション弱体化・浮動小数の許容差の拡大で CI を通す差分は P0（回帰検出の後退を招くため）
- 学習ワーカーは `trainer/` の Python（uv プロジェクト）で実装する（オーナー判断 2026-09-27）。`trainer/` のコードは `make py-ci` と `python-ci.yml` で検証される。ruff の設定（特に `S` ルール）の緩和・`# noqa` による理由なしの抑止・`uv.lock` を更新しない依存変更は P1（`.claude/rules/coding-python.md`）

### 実機前提テスト

- GPU（Metal / MLX）・実機での性能測定（p95 レイテンシ・容量）・sandbox 下の通信 0 件確認（REQ-38）・長時間学習を要するテストは、GitHub ホステッド runner で実行できないため既定のテスト集合から明示的に分離されているか確認する。分離の仕組み・実行コマンドは該当タスクで決め、本書に追記する
- 分離したテストに理由（必要な環境）と REQ-n が記され、実機での実行結果が **証拠の種別（テストハーネス / 模擬 / 推定 / 実機）付きで** PR に記録されているか確認する
- 既定のテスト集合で動くはずのテストを、CI 通過のために実機前提テストへ移す差分は P0
- 実機での測定・判定が「人間」担当のタスクを、計測スクリプト準備を超えて Agent が単独で完了扱いにしていないか確認する

#### 容量の実機計測（REQ-30・TASK-30.1・#121）

- Mac（Apple Silicon）で人が実行する。前提は、実データで学習した C1・C3 のプロジェクトを、評価データ（`evaluation.jsonl`）なしで `register → inspect → train → select → evaluate → package` まで完走させたもの（GPU を使う学習は人が実行する）。評価データがあるプロジェクトの `package` は、選定候補の評価完了記録（`select` の後の `evaluate`。#314）が無ければ（`--smoke` の候補・`--allow-smoke` でも）拒否する。評価データありの計測は、実データで `select → evaluate → package` を通したプロジェクトが対象になる（評価データなしのときの `evaluate` は `status:"skipped"`・exit 0）。Agent は単独で実行しない
- 実行: 先にリポジトリで `cargo build -p fandhe-edge-cli --example package_capacity` を実行する。その後、プロジェクトの `package/` 配下で `<repo>/target/debug/examples/package_capacity weights=<onnx> label_table=definition.json metadata=artifact.json` を実行する（`package/` はリポジトリ外のため cargo は workspace を見つけられず、ビルド済みバイナリを直接呼ぶ。経路はカレントディレクトリ配下に閉じ込められる。REQ-39）
- 記録: `total_bytes` と 5 要素の内訳・kind（C1 / C3）と `onnx_sha256`・機種とメモリ・実行日・証拠種別「実機」を Issue #121 のコメントか PR に残す
- 40MB（REQ-30 の目安。`crates/runtime` の `REFERENCE_CAPACITY_BYTES`）は実機計測の参考値。`package` は既定の強制上限を持たず、定義の `limits.max_package_bytes` が無ければ容量を照合しない（目安超過は `capacity.over_guideline` で警告として報告するだけで、終了コードに影響しない。REQ-30・TASK-41.9・#406）。利用者が `limits.max_package_bytes` を設定したときだけ照合し、超過すると `limit_exceeded`(20) を返す。計測結果の評価では目安と利用者設定の上限を区別する。C1 の 2.57MB は語彙を ONNX 外に持つ旧方式の値で、比較の参考にとどめる
- `crates/runtime/tests/capacity_generated_packages.rs` は `fixtures/onnx_parity/` の生成物で内訳を照合するテストハーネスで、既定の `make test` で実行される（実機の証拠にはならない）

#### sandbox 下の完走確認（REQ-38・TASK-38.1-1・#162）

- 実機確認は `scripts/sandbox-run.sh` を macOS 実機（Apple Silicon・`/usr/bin/sandbox-exec`）で**人が手動実行**する。sandbox の外で先に `cargo build` と `make py-sync` を済ませ、定義ファイルとデータを用意する。例: `scripts/sandbox-run.sh --definition <定義> --project-dir <未作成の dir> --out-dir <空の dir> --candidates 1 --smoke`（評価データありは `fixtures/sandbox_run_eval/` を入力に `--smoke` なしで実行する。手順書 3-B）。任意の `--extended` で #469 の追加工程（`train --all`・`--status`・`--cancel`・台帳つき `infer`）も確認できる（`sandbox-monitor.sh` へも渡せる。手順書 3-C）
- 既定の `make test` に含まれる `crates/cli/tests/sandbox_run_script.rs` は偽の launcher を使うテストハーネスで、実際の通信遮断は行わない。実機の証拠にはならない（証拠種別: テストハーネス）
- 実バイナリの 7 工程は TASK-33.1-2（#136）で接続済み。データは定義ファイルと同じディレクトリの固定名 `train.jsonl`（必須）・`evaluation.jsonl`（任意）と、任意の来歴 `train.provenance.json`・`evaluation.provenance.json`（固定名は暫定。REQ-40。学習データの来歴の Jev 出力は `invalid_input`〔評価来歴は形式のみ検証。評価データ無しの評価来歴も `invalid_input`〕。来歴は凍結対象外で、`inspect` が再検証して `provenance_record.json` を書く。来歴は自己申告のメタデータでデータのハッシュとは紐付かず、置かなければ素通りで、取り込み後の差し替えも検出しない）から `register` が取り込み、学習ワーカーは環境変数 `FANDHE_EDGE_TRAINER_DIR`（絶対パス。未設定なら開発ツリーの `trainer/`）で指す。`--definition`・`--project-dir` は実行時のカレントディレクトリ配下に置く（経路の閉じ込め。REQ-39）。`register --previous-project-dir OLD`（cwd 配下の既存プロジェクト。読むだけ）は `OLD/definition.json` と新しい定義を共通コアの `decide_rebuild` で比べ、stdout の末尾の `rebuild`（`{"decision":"required|not_required|unchanged","previous_definition_sha256","reasons":[{"kind":"option_ids_changed","added","removed"}|{"kind":"judgment_type_changed","old","new"}|{"kind":"base_model_changed"}|{"kind":"instruction_changed"}],"display_name_changed","description_changed","training_data_changed","evaluation_data_changed"}`。`base_model_changed` は `base_model.sha256`〔重みの実体〕の差で、片側だけ宣言も含み name だけの差は含まない〔#667〕。`instruction_changed` は定義の `instruction` の追加・削除・内容変更〔#670〕。ID は辞書順、データ差は取り込み済みファイルとの sha256 比較で片側が無ければ `null`。無指定は `rebuild:null`）に載せる。判定に関係なく exit 0 でプロジェクトを作り、記録ファイルは作らない。`OLD` が無い・cwd 外・定義が読めない、`--project-dir` が `OLD` と同じかその配下は `invalid_input`（REQ-20・TASK-20.1〜20.3・#487）。評価データがあるときの `evaluate` は評価器へ接続済み（#314）で、凍結した評価データへ候補ごとに 1 回だけ適用して正解率・Macro-F1 などを返し、`candidates/<N>/evaluation_record.json`（評価完了の記録）を残す。最初の `evaluate` がその時点の学習済み候補をすべて最終 test の台帳（`final_test_ledger/`）へ事前登録するため、**最初の `evaluate` の前に全候補を `train` しておくこと**（後から学習した候補と `train --smoke` の候補は評価できず `invalid_input`）。適用権を取った後の失敗では再評価できない。評価データがあるプロジェクトの `package` は、選定候補の評価完了記録とモデル・`artifact.json`・評価データ・定義のハッシュが一致しなければ公開を拒否する（記録の完全性の外部検証は #168 で未実装）。結果 JSON と記録の形式は 2026-09-30 オーナー承認済み、`evaluate` の出力 JSON は `step`・`status`・`candidate`・`kind`・`n_total`・`correct`・`accuracy`・`macro_f1` の後ろに `macro_f1_excluded_labels`（F1 が未定義で Macro-F1 の平均から除いたラベルの ID を宣言順に列挙）・`per_label`（`[{"label","support","predicted","precision","recall","f1"}]`。選択肢の宣言順で、分母 0 の `precision`・`recall`・`f1` は `null`）・`type_meaning_quadrant`（`{"type_ok_meaning_ok","type_ok_meaning_ng","type_ng_count","abstain","error"}` の 5 つの整数。合計は `n_total`。REQ-24・TASK-24.2・24.3・#480）を必ず出し、続けて `out_of_scope_label`（定義の対象外ラベル。無ければ `null`。#478）・`calibration`（validation 分割だけで決めた温度と保留しきい値 `{"temperature","adopted","threshold","n_validation","validation_coverage"}`。validation が 0 件のときだけ `null`、校正の計算の失敗は適用権を取る前に `runtime_error`。#477）・`abstention`（validation の T・τ を凍結 test に当てた保留・対象外の件数 `{"answered","abstained","out_of_scope","coverage","correct_answered","adopted_error","unconditional_error"}`。`out_of_scope` は `answered` の内数で `answered + abstained` が `n_total`、全件保留なら `adopted_error` は `null`、校正が `null` なら `abstention` も `null`。#479・#478）を出す（キーの形は 2026-10-09 オーナー承認）。評価記録は `type_meaning_quadrant`・`calibration`・`out_of_scope_label`・`abstention`（件数のみ）を任意欄で持ち（欄の無い古い記録も読める）、`package` は合計が記録の `total` と一致することを照合して、食い違いは `invalid_input`。正解率の Wilson 区間（`package` の合否照合で使う）は stdout・評価記録に出さない。定義ファイルの省略可能な `baseline_comparison`（`assumed_p_b_bp`・`assumed_p_c_bp`・`power_bp` の 3 つが必須の 1 万分率の整数。`assumed_p_*_bp` は `0..=10000` で `p_b > p_c`・和は 10000 以下、`power_bp` は `1..=9999`。α は 0.05 固定。範囲外・欠落・未知の欄・`null` は `invalid_input`）があるときだけ、`evaluate` が下限基準（majority）との McNemar 比較（Holm の族の大きさは 1 で恒等）を評価記録の `baseline_comparison`（`majority_label`・`baseline_correct`・`b`・`c`・`required_n`・`verdict`）へ残す（#339・REQ-25。この比較は `evaluate` の出力 JSON に出さない）。majority は train 分割のラベルだけから作り（同数は選択肢の宣言順で先）、必要件数は定義の仮定から求め、どちらも最終 test の適用前に確定する（作れない・必要件数を算出できない場合は適用前に `invalid_input` で止まり適用権を使わない）。`package` は記録の比較欄を計算し直して照合し、改変・欄の有無の食い違いは `invalid_input`。有意性は合否に使わない。欄の無い定義は比較せず、定義の正準化ハッシュも変わらない。`package` の合否判定は、定義ファイルの省略可能な `acceptance.min_accuracy_bp`（`0..=10000`・1 万分率の整数。範囲外・欠落・未知の欄・`null` は `invalid_input`）を評価記録の正解率と Wilson 95% 区間で照合し、下限が基準以上なら pass（exit 0）、上限が基準未満なら fail（exit 10）、それ以外・件数 0 は undeterminable（exit 12）を返す（#328。評価データが無く基準があるときも exit 12）。exit 10・12 の JSON は `{"code","message","step":"package","judgment":"fail"|"undeterminable","acceptance_defined":true}`。基準が無ければ従来どおり `judgment:null`・`acceptance_defined:false`・exit 0。fail・undeterminable でも公開の関門は容量だけで `package/` は公開される。`evaluate` の後に基準を書き換えると評価記録の定義ハッシュが一致せず `invalid_input`（記録の `correct` の完全性は #168 で未実装）。定義ファイルの省略可能な `limits`（例 `{"max_infer_p95_us":50000,"max_package_bytes":40000000}`。両方とも省略可能・`{}`・`null`・未知の欄・範囲外は `invalid_input`。`max_infer_p95_us` は µs で `1..=3600000000`、`max_package_bytes` はバイトで 1 以上）が `package` の上限になる（#338。`acceptance`〔合否・exit 10/12〕とは別の欄）。`max_package_bytes` が無ければ容量は照合せず（既定の強制上限なし。目安 40,000,000 バイトの超過は `over_guideline` の警告のみ。REQ-30・TASK-41.9・#406）、`max_infer_p95_us` が無ければ p95 は計測しない。`max_infer_p95_us` があるときは、公開前に `train` 分割の入力だけ（validation・test と凍結した評価データは使わない。件数・総バイト数は先頭から切り詰め）で warmup 20・iters 1000 の p95 を計測して照合し（計測回数は設定不可）、超過は `package/` を公開せず exit 20（合否より優先。ちょうど等しいときは超過にしない）、計測の失敗は `runtime_error`（70）。`limits` の変更も定義ハッシュを変えるため、`evaluate` の後に書き換えると `invalid_input`。`package` の stdout JSON は exit 0・10・12・20 の末尾に `capacity`（`{"total_bytes","limit_bytes","exceeded","guideline_bytes","over_guideline","components"}`。`limit_bytes` は照合に使った利用者設定の上限で、未設定なら `null`（`exceeded` は常に `false`）。`guideline_bytes`（40000000）と `over_guideline`（`total_bytes > guideline_bytes`。ちょうどは超過でない）は上限の有無によらず常に出る。`components` は `weights`・`vocab_or_feature_transform`・`label_table`・`calibration`・`metadata` の 5 項目が各 `{"bytes","file_count"}`）と `infer_p95`（`max_infer_p95_us` があるときだけ `{"p95_us","limit_us","exceeded"}`・µs へ切り上げ。無ければ `null`）を持つ（#340・REQ-30・REQ-31。入出力契約の変更。#406・TASK-41.9 で `limit_bytes` は未設定時 `null`、`guideline_bytes`・`over_guideline` を追加し、breaking change）。#579・TASK-41.9 で `infer_p95` に目標 `guideline_us`（250000）・`over_guideline` を追加し、breaking change。目標超過は警告のみで exit 0 のまま。計測は `limits.max_infer_p95_us` があるときだけなので、上限なしでは目標超過の警告は出ない。性能は目標〔警告のみ〕・利用者設定の上限〔`exceeded`・exit 20〕・安全上限〔`infer`・`evaluate`・`package` の監督層・exit 20。#662〕の 3 層で、RSS の目標超過の警告は未出力）。exit 20 は `{"code":"limit_exceeded","message","step":"package","capacity","infer_p95"}` で、どの上限を超えたかは各 `exceeded` で区別する（exit 64・70 は `{"code","message"}` のまま）。証拠種別はテストハーネス（偽の時計・固定 fixture の ONNX）で、静かな Mac での実機 p95 計測は人の担当。実機での完走記録は人の担当。定義ファイルの省略可能な `out_of_scope_label`（`options[].id` のいずれか。存在しない id・`null`・空文字・文字列以外は `invalid_input`。省略時は正準化 JSON に現れず定義ハッシュ不変）があるとき、`infer` は argmax がそのラベルの行の `status` を `out_of_scope`（`JudgmentStatus::OutOfScope`。行の形・scores は `ok` と同じ）にする。`--text` は判定行を stdout に出して exit 11、`--input-file`（`--out` を含む）は全行計算できれば exit 0 のままで行の `status` で区別する（`--out` の要約は不変。1 件／バッチの全件一致は維持。REQ-22・TASK-22.2・#478。`evaluate` 側は上記の `out_of_scope_label`・`abstention` に出す）。選定候補の評価記録に `calibration` があるときだけ、`package` は `package/calibration.json`（1 行 JSON＋改行。キー順固定 `{"onnx_sha256","label_order","temperature","threshold"}`）を同梱して容量の `calibration` 枠に計上し、`infer` はそれを閉じ込めつき・上限 1 MiB で読んで（`onnx_sha256`・`label_order` の不一致は `package calibration does not match the model`、T・τ の範囲外・未知キーは `package calibration is invalid`。いずれも 64）、確信度が τ 未満の行を `status:"abstain"`（`--text` は exit 12）にする。優先順は 対象外 > 保留 > ok、判定は評価器の `decide_abstention_with_parameters`（`evaluate` と同じ規則）。同梱するときは配布用の `package/artifact.json` の末尾に `calibration_sha256`（`calibration.json` 全体の sha256）を追記し（候補側の `artifact.json`・評価記録の `artifact_meta_sha256` の照合は変えない。候補側にこの欄があれば `invalid_input`）、`infer` は記録があるのにファイルが無い（`package calibration is missing but its hash is recorded`）・記録が無いのにファイルがある（`package calibration has no recorded hash`）・sha256 の不一致（`package calibration does not match its recorded hash`）を 64 で拒否する（τ の改変・削除をパッケージ内の自己整合で検出。REQ-39。`artifact.json` ごとの改変は #168）。`evaluate` の主指標は保留なしのまま（REQ-22・REQ-28・REQ-30・#497）。`evaluate --previous-project-dir OLD`（cwd 配下の評価済みの旧プロジェクト。読むだけ）は、旧の選定候補が保存した予測（`evaluation_predictions.jsonl`。再推論しない）を旧の評価記録の `predictions_sha256`・凍結記録・定義と照合して読み、stdout の `abstention` の後ろの `comparison`（`previous`・`premise`〔`same_label_set`|`label_set_differs`〕・`removed_labels`・`added_labels`・`evaluation_data`〔`same`|`common_subset`。異なれば id・input・正解ラベルが一致する共通レコードで比較〕・`n_common`・`n_previous_only`・`n_current_only`・`counts`〔2×2 と遷移率の Wilson 95% 区間。共通 0 件で `null`〕）と評価記録の `previous_comparison`（区間なし）に正誤の遷移を出す。フラグが無ければ `comparison:null`。照合の違反（旧の評価未完了・予測や凍結データの不一致・cwd 外）は適用権を取る前に `invalid_input`、上限超過は `limit_exceeded`。終了コード・`package` の照合には使わず、p 値は出さない（REQ-26・TASK-26.1・26.2・#488・#489）。`package` は公開の直前に `<project>/version_ledger.json`（版管理台帳。1 行 JSON＋改行・キー順固定・未知キー拒否・上限 2 MiB。`{"schema_version":1,"entries":[{"kind":"model|data|experiment","id":"v<n>","sha256","created_at_unix"}]}`）を新規作成して読み取り専用にし、同じ `id`（台帳の model 件数＋1）で model（配布用 `package/artifact.json`）・data（`data/train.jsonl`）・experiment（`selection_record.json`）の 3 件を記録する。既存の台帳があれば `package/` の有無によらず `invalid_input`（`version ledger already exists`）、公開に失敗したら台帳を消し、exit 20 では作らない。`package --previous-project-dir OLD`（cwd 配下。読むだけ）は OLD の台帳の最新 model 版を OLD の `package/artifact.json` から再計算して照合し（台帳が無い・不正・不一致・欠落は `invalid_input`）、OLD の全件に今回の 3 件を足す。exit 0・10・12 の stdout の末尾（`infer_p95` の後ろ）に `"version":{"id":"v2","previous":"v1"}`（指定なしは `previous:null`）。前版復帰は `infer --package P --version-ledger L [--version-id V]`（`L` は cwd 配下。`V` 省略時は最新 model 版。`--version-id` 単独は `invalid_input`）で、`kind`・`kind_version` の検査の後・ONNX を開く前に `P/artifact.json` の sha256 を`(model, V)` の記録と照合する（未記録は `version is not recorded`、不一致は `package does not match version ledger`。いずれも 64。`--input-file`・`--out` も同じ。`package/` は変えない）。台帳ファイル自体の改変は検出しない（REQ-39・TASK-39.3・TASK-39.6・#491）。`package` は配布用の `package/artifact.json` に、`calibration_sha256`（あれば）の後ろへ常に `definition_sha256`（`package/definition.json` のバイト列の sha256）を追記し（候補側の `artifact.json` にこの欄があれば `invalid_input`）、`infer` は欄があれば保持 fd から読んだ `definition.json` と照合して不一致を `invalid_input`（`package definition does not match its recorded hash`）で拒否する（`--version-ledger` の有無によらない。欄の無い旧パッケージは照合しない）。これで台帳の model ハッシュが定義にも束縛される。再現性は `evaluate --project-dir P --candidate N --seed-run-project R [--seed-run-project R ...]`（反復可。自分を含め 3〜100 run）で判定する。各 `R` は `register → inspect` 後に複製し、`train --train-seed S → select → evaluate` を済ませた cwd 配下のプロジェクトで、読むだけ（seed ごとの学習は人が実行する）。`R` の評価記録の評価データ sha256・バイト長・定義ハッシュ・候補 ID・評価件数と、`R` の取り込み済み学習データ（`data/train.jsonl`）の sha256・分割記録（`split.json`）が自分と一致し（違えば `seed run project was trained on different data or split`）、選定候補の学習リクエスト（`request.json`）が `seed`・`root`・`train_path`・`out_dir` を除いて自分と一致し（`train --all` の配分された持ち時間・`--smoke` の epochs などが違えば `seed run project was trained with different settings`）、`config_id` の seed がリクエストの seed と一致して自分・他と重複しないことを適用前に照合し、違反・run 数の不足 / 超過は `invalid_input`（台帳を作らず適用権は残る）。stdout の `comparison` の後ろの `reproducibility`（無ければ `null`）は `{"runs":[{"seed","correct","total","ci95":{"lo","hi"}}],"verdict":"all_pairs_overlap|some_pairs_disjoint","disjoint_pairs":[[seed,seed]]}`（seed 昇順・Wilson 95%）、評価記録には `previous_comparison` の後ろに任意欄 `reproducibility`（`seeds`・`runs`・`verdict`）を残す。終了コード・`package` の照合には使わない。証拠種別はテストハーネス（偽ワーカー・合成した評価記録）で、Mac の GPU 学習での 3 seed の確認は未実施（人の担当。#103）（REQ-26・TASK-26.3・#490）。評価完了時の stdout は `reproducibility` の後ろに診断 `diagnostics`（常に非 null。`skipped` の形は不変）を出す: `train`（train 分割の行。validation は含めない）・`eval`（凍結評価データの全行）の基礎統計 `{"n_rows","unique_inputs","unique_labels","label_counts":[{"label","count"}],"min_label_count","min_labels","unobserved_labels","input_key_rule":"byte_exact"}`（`min_label_count` は観測ラベルだけの最小）、`confusable_pairs`（同じ 1 回の適用の混同行列の誤り上位 10 件 `[{"gold","predicted","count","gold_support"}]`。件数降順・同数は宣言順、誤りなしは `[]`）、`limitations`（`--previous-project-dir` で旧定義と選択肢数が異なるときだけ `[{"kind":"label_count_changed","previous","current","note"}]`、それ以外は `[]`）、`data_volume`（`{"train_rows","level":"below_100|from_100_to_3000|from_3000","effect":"large|plateau","note"}`）。載せるのはラベル ID・件数・固定英文のみ（入力本文は出さない）。基礎統計は適用権を取る前に求め、上限超過は `limit_exceeded`、その他の失敗は `runtime_error`（適用権を使わない）。評価記録には入れず、終了コード・合否・`package` の照合に使わない（REQ-29・TASK-29.1〜29.3・#492）
- `train --kind K`・`select --kind K`（繰り返し可）は、kind 省略時の既定候補（c1・c3）に入れない追加学習の種類（現在は `qwen2_lora` のみ。`EXPLICIT_ONLY_KINDS`）を、明示したときだけ候補に足す。候補番号は既定候補の後ろ（`qwen2_lora` は 2）。`select` は選定記録に任意欄 `explicit_kinds` を残し（指定が無ければ省略）、`package`・`evaluate` はその欄で同じ候補集合を再構成して選定を照合する。Holm の族の大きさは候補集合の件数。`--smoke` との併用と `--status`・`--cancel` との併用は拒否する。`qwen2_lora` は定義ファイルの `base_model`（`name`・`sha256`〔`config.json`・`tokenizer.json`・`*.safetensors` → sha256〕・任意の `license`・`origin`）と `train --base-model-dir DIR`（cwd 配下）を要する。`train` は候補ディレクトリを作る前に場所を閉じ込め、定義の sha256 と実ファイルを照合する（不一致・欠落・cwd 外・欠けた指定は 64、上限超過は 20）。学習ワーカーには正準化した絶対パスを `config.base_model_dir` で渡し、後工程の照合（`request_matches_candidate`）は `base_model_dir` だけ保存値を写す。`train --batch-size N`（`1..=64`＝`fandhe_edge_train::limits::MAX_QWEN2_LORA_BATCH_SIZE`。学習ワーカーの `limits.MAX_LORA_BATCH_SIZE` と `fixtures/train_contract/limits.json` の `max_qwen2_lora_batch_size` で一致を機械照合）は `qwen2_lora` の候補だけが受理し（c1・c3 の単発指定、`--kind qwen2_lora` の無い `--all` は 64。`--all` では qwen2_lora の候補にだけ適用）、`config.batch_size` へ入れて候補ディレクトリの `train_batch_size.txt`（`--device` の `train_device.txt` と同じ扱い。指定なしなら作らず request も従来どおり）へ記録する。`select`・`evaluate`・`package` は記録を期待値へ反映して `request_matches_candidate` で厳密に照合する（`base_model_dir` のような写しの例外にしない）。記録が正準形の `1..=64` でなければ 64。`--status`・`--cancel` との併用は拒否（REQ-41・REQ-39・#689。`--batch-size` の確認はユニットテストまでで、実機の 7B 学習は手順書 4-L で人が実行する）。`--batch-size` を除く CLI 経由の `train` は偽ワーカーの e2e（`pipeline_e2e.rs`）と実 trainer の `#[ignore]` テスト（`pipeline_real_trainer_qwen2.rs`）で確認済み。`select`・`evaluate`・`package`・`infer` の tokenizer 入力表現は `qwen2_lora` だけが通る（`infer` は #626、`select`・`evaluate`・`package` は #662 で接続）。他の kind の tokenizer 宣言は 64（message `unsupported input representation`）。REQ-41・TASK-41.10-1・#438・#628
- 定義ファイルの省略可能な `instruction`（タスクの説明。1〜1024 バイト・前後の空白なし・制御文字〔改行含む〕なし、`null`・空・範囲外は `invalid_input`。`qwen2_lora` の system プロンプトの冒頭に使い、学習リクエストの `config.system_instruction` へ写す。省略時は既定の文面で、定義ハッシュも変わらない。REQ-41・#666）。
- 配布パッケージの語彙ファイル（REQ-30・REQ-39・TASK-30.3・#125）: 語彙を持つ構成の成果物は、`artifact.json`・ONNX と同じ成果物ディレクトリに `vocab.json` を置く（`package` が `package/vocab.json` へ複写する。無い構成〔現行の既定候補 c1・c3。語彙は ONNX グラフ内〕では作らない）。`artifact.json` の `vocab_sha256`（小文字 16 進 64 桁。`vocab.json` 全体の sha256）は `vocab.json` があるときだけ必須で、`select`・`package`・`infer` が保持 fd からのストリーミングで照合し、記録なし・不一致・記録だけでファイルなしは `invalid_input`。形式は「トークン文字列 → 非負整数 ID（u32）」の JSON オブジェクトのみで、空・配列・末尾の余分なデータは拒否する。上限は件数 4,194,304・トークン 1 件 4096 バイト（デコード後）・ファイル 1 GiB。容量の目安（40MB。ONNX・語彙・`definition.json`・`artifact.json` の合計）を超える語彙構成の候補は `select` の選定対象から外し、`selection_record.json` の `excluded_candidates` に理由 `vocab_package_over_guideline`・合計バイト数・目安を記録する（全候補が除外された場合は `pending` で、除外結果を内部記録 `selection_exclusions.json`〔`excluded_candidates` は `selection_record.json` と同じ要素の形。`package`・`evaluate`・`infer` は読まない〕へ保存し、選定に成功すると削除する。形式不正の語彙は除外でなく `invalid_input`〔message `vocab file is invalid`〕）
- 入力表現の宣言（REQ-41・TASK-41.3-1・#402）: `artifact.json` の任意の欄 `input_representation`（`byte`｜`tokenizer`）。欄が無ければ `byte`（既存パッケージは変更なしで読める）。`null`・未知の値は `invalid_input`（64）。`tokenizer` は `qwen2_lora` だけが通る（`infer` は #626、`select`・`evaluate`・`package` は #662）。他の kind の `tokenizer` 宣言は 64（message `unsupported input representation`）で拒否する。解釈は共有 fixture `fixtures/input_representation/declaration_cases.json` で Rust（core）と学習側（`trainer`）が照合する（TASK-41.3-2・#403）
- `qwen2_lora` の自己完結パッケージ（REQ-41・TASK-41.6-3・#432）: 成果物は `artifact.json`・`model.onnx`・外部データ shard・`tokenizer.json`。`artifact.json` に `input_representation: tokenizer`・`tokenizer_file`・`tokenizer_sha256`・`external_data[]`・`scoring`・`base_model` を足し、`verify_output` が tokenizer と全 shard の sha256 を照合する。`Kind.export_onnx` は `open_member` を受け取り追加欄を返す。詳細は `docs/design/qwen2-scoring-onnx-ops.md` §9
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

- 手順と PR への記録項目は [docs/design/sandbox-offline-check-procedure.md](docs/design/sandbox-offline-check-procedure.md)。実機での完走確認と拒否ログの記録は**人が実行**する
- `crates/cli/tests/sandbox_pipeline_real_trainer.rs` は実 CLI と実 trainer（CPU・合成データ `fixtures/sandbox_run/`）で `sandbox-monitor.sh` → `sandbox-run.sh` を通すテストハーネス（`#[ignore]`。`make test-trainer-integration` で実行。`python-ci` と `make ci` で実際に走る）。launcher・`log` は偽物で、実機の証拠にならない。既定集合から移したテストではない
- 評価なし（`--smoke`・`fixtures/sandbox_run/`。`evaluate` は `skipped`）と評価あり（smoke なし・`fixtures/sandbox_run_eval/`。凍結した評価データへ 1 回だけ適用して `evaluate` が `ok`。#348）の 2 件をテストハーネスで通している。評価ありの実機確認は未実施（人の担当。手順書 3-B）。陽性対照は `sandbox-monitor.sh` に組み込み済み（TASK-38.2・#164。実機での実行は人の担当）

#### Claude Code の許可操作（確認画面）の確認（REQ-36・TASK-36.3・#160）

- 確認は [docs/design/claude-code-permission-prompt-procedure.md](docs/design/claude-code-permission-prompt-procedure.md) の手順で、確認画面が出る権限モードの Claude Code を使い**人が手動実行**する。Agent は手順と記録テンプレートの準備までで、実機の結果を Agent が確定させない。受け入れ条件は人の実測記録（証拠種別: 実機）が貼られて初めて満たされ、M9 もそれまで完了扱いにしない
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
- 記録: `<work-dir>/record.json`・`record.md` を PR に貼る（パス・ログは含めない。step の stdout・stderr は `<work-dir>/**/steps/` に保存）。記録は許可リスト方式（工程ごとに決まった欄だけを組み立て、最後の関門で許可されたキー以外の文字列を `<redacted>` に伏せる）。CLI の `message` は記録されず `message_bytes`・`message_sha256` になり、`infer` の `predicted_label` は `predicted_index` になる
- 前提・詳細・注意点: [docs/design/real-machine-check-procedure.md](docs/design/real-machine-check-procedure.md)（`reason` の語彙の一覧は §5、運用上の注意〔色を強制する環境変数・SIGKILL / SIGQUIT・出力先の変更〕は §3-5。#365）

### `env -i` 環境での推論（TASK-32.3・#115・REQ-32）

- `crates/runtime/tests/env_isolation.rs` は、環境変数を空にした子プロセスで C1・C3 の fixture 推論が exit 0 になることを確かめ、既定の `make test` で実行される（unix 限定。rust-ci の Linux・macOS runner で実行。証拠種別: テストハーネス）。実機前提へ移す差分は P0
- CLI `fandhe-edge infer` の `env -i` 下での起動確認は、`scripts/check-runtime-linkage.sh` が `infer --help` だけを `env -i PATH=/usr/bin:/bin` で起動して行う（help のみの smoke。失敗すれば D は `unexpected_exit_code`）。未追加なのは、配布パッケージを読んで推論そのものを `env -i` 下で実行する確認（別課題）。`env -i` 下の推論の確認は推論ランタイム層（`env_isolation`）に限る
- `make check-runtime-linkage`（`scripts/check-runtime-linkage.sh`。cargo は `--locked` で起動し、CLI の場所は cargo の報告から取って `cli_bin:` の行で出す）は Mac 実機で人間が実行し、`otool -L` で Python・MLX への動的リンクが無いことと `env -i` 実行の結果を「実機」として PR に記録する（`real-machine-check` の D は stdout の後ろから見て最初の `OK: tool=` の行と `cli_bin:` の行を使う）。Linux の `ldd` の結果は補助で、Mac 実機の証拠にはならない。未実施の間は「未実施」と書く

### 閲覧用 HTML レポート（REQ-35・M11）

- `python3 scripts/report_html.py --project <dir> [--out <file>] [--no-input-text]`（既定の出力は `<dir>/report.html`。stdout は出力パス 1 行）。標準ライブラリのみ・通信なし・JS なし。プロジェクトは読み取りのみで、出力先の symlink は辿らない
- 評価節は `candidates/<選ばれた候補>/evaluation_report.json` を表示するだけで、指標は計算しない（評価契約）。ファイル欠落の節は「なし」と表示して続行する。テストは `trainer/tests/test_report_html.py`

### 実行環境（uv venv）を要するテスト（issue #258）

- `crates/train/tests/real_trainer.rs` は実 `trainer/`（MLX・C1/C3・ONNX 書き出し）を Rust の `run_train` から起動して学習ジョブを完走させる（REQ-18/19/34/39。証拠種別: テストハーネス・合成データ・CPU）。`make py-sync` 済みの `trainer/.venv` と MLX CPU が必要で、`rust-ci` の 3 OS runner には無いため `#[ignore]` で既定の `make test` から分離している
- 実行コマンドは `make test-trainer-integration`（`--ignored --exact` で 4 件のテストを個別に起動し、各起動の出力で `1 passed` を検査する）。`python-ci`（macos-15 arm64）とローカルの `make ci` で実際に実行される。GPU・実機測定を伴わないため上の実機前提テストとは別扱いで、CI で実行されない分離は P0
- `rust-ci` では `ignored` と報告され、Windows は `#![cfg(unix)]` で対象外（`run_train` が `UnsupportedPlatform`）

### PoC-26 の実機前提テスト（REQ-41・TASK-41.1-5・#390）

- トークナイザーの golden 照合は実物の `tokenizer.json` と `fixtures/poc26/tokenizer_golden.json` が要るため、環境変数 `FANDHE_EDGE_QWEN_DIR` が無い間は skip する（人間が実機で実行。手順は [docs/design/poc26-tokenizer-golden-procedure.md](docs/design/poc26-tokenizer-golden-procedure.md)）: `FANDHE_EDGE_QWEN_DIR=<dir> uv --no-config run --locked --directory trainer pytest tests/test_poc26_tokenizer.py -k golden`
- 学習・採点 CLI（`trainer/tools/poc26/lora_poc.py`）の実重みでの確認（往復・参照との突き合わせ・CPU 決定性）は人間が実機で行う。`train`・`predict`・`probe` は #387 で記録した sha256 を必須引数（`--model-sha256`・`--config-sha256`・`--tokenizer-sha256`・`--tokenizer-config-sha256`。64 桁の小文字 16 進）で受け、不一致は終了コード 64。`predict` は学習時に記録した `--adapter-sha256`（`adapters.safetensors` 全体のハッシュ。設定は metadata に入り同時に守られる）も必須。`--out-dir` は存在しない新規ディレクトリで、失敗時は一時ディレクトリを消すため同じ `--out-dir` で再実行できる（追補 1 の 10 節）。手順・合格条件・記録欄は [docs/design/poc26-preregistration-addendum-1.md](docs/design/poc26-preregistration-addendum-1.md) の 6 節。CI の pytest は合成モデル・CPU のテストハーネスのみ（実機の証拠にならない）

- Rust 推論ランタイムの実物 `tokenizer.json` との全件一致（`fixtures/preprocess/tokenizer_vectors.json` の 23 件。REQ-41・TASK-41.4-5・#413）も実機前提（`#[ignore]`。`rust-ci` では `ignored`）: `FANDHE_EDGE_QWEN_DIR=<dir> cargo test -p fandhe-edge-runtime --test tokenizer_golden -- --ignored --exact req41_real_tokenizer_vectors_all_match`。環境変数が無いまま実行すると失敗する。合成 tokenizer での全件一致は既定の `make test` で実行される（`env_isolation.rs` の `env -i` を含む）

- Qwen の演算ごとの処理時間の計測（REQ-41・TASK-41.7-7・#421）は 1.5B 形状の重い計測で正しさの検査ではないため `#[ignore]`（要 `--release`・数十秒・約 0.5 GB）: `cargo test -p fandhe-edge-runtime --release --test qwen_ops_timing -- --ignored --nocapture`。証拠種別はテストハーネス（合成重み）で、結果は [docs/design/qwen2-scoring-onnx-ops.md](docs/design/qwen2-scoring-onnx-ops.md) の 7 節

### 学習ワーカーの起動契約（Issue #12）

- 学習ワーカー（`trainer/`）は `package = false`（配布パッケージを持たないスタブ）のため、外部プロセスからの起動は唯一の起動口 `trainer/launch.py` を経由する契約とする: `<venv の python> -I trainer/launch.py train --request <path>`（`-I` 隔離モード必須。`trainer/launch.py`・`trainer/src/fandhe_edge_trainer/cli.py`・`trainer/src/fandhe_edge_trainer/supervisor.py::worker_argv` のモジュール docstring 参照）
- `PYTHONPATH` の手動設定を前提にした呼び出し（`python -m fandhe_edge_trainer ...`）への回帰・新規追加は P1
- Rust 側ジョブ管理（TASK-34.x）からの実際の呼び出しは本 Issue のスコープ外（将来 Rust 側が本契約を採用するかはオーナー確認事項）

## レビュー観点

### セキュリティ（P0 中心。`.claude/rules/security.md`・`.claude/rules/dependency-policy.md`・`.claude/rules/licensing.md`）

| 観点 | 確認内容 | 優先度 |
| ---- | ---- | ---- |
| 秘密情報 | 実トークン・API キー・接続資格情報がコード・テスト・fixture・ドキュメント・hooks・`settings.json` に含まれていないか | P0 |
| データの混入 | 学習・評価データの本文（個人情報・機密情報を含みうる）がログ・エラーメッセージ・fixture・PR 本文へ転記されていないか（件数・ハッシュ・行番号で示しているか） | P0 |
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
| `unsafe`/FFI | `unsafe` の新規追加と、承認済み item の本体の変更（`unsafe-allowlist.json` の `body_sha256` を変える差分）が承認済みか（台帳に、その差分に当たる種類「`unsafe`」の行があるかで確認。「承認の台帳」節）。`unsafe` ブロックに `// SAFETY:` コメント（理由・維持すべき不変条件）があるか。`allow(unsafe_code)` を増やす差分は `unsafe-allowlist.json` の記録が出現と一致し、この PR で足した・変えた記録の `record` が台帳の当たる行と同じ承認の issue を指すか（main にある既存の記録を指してよいのは、変えていない記録だけ。機械照合は同じ PR での書き換えでは止まらない。承認が本物かは「承認の台帳」節のとおりマージする担当が確かめる） | P0 |
| 依存の追加・更新・削除 | Rust 依存が `=x.y.z`、Python 依存が `==x.y.z` の完全固定か（lock ファイルのコミットを含む）。Rust は `[workspace.dependencies]` に集約されているか。承認（名前・バージョン・目的・配置する層、ライセンス、メンテナンス状況、推移的依存・ネイティブビルドの有無、配布サイズ・推論レイテンシへの影響）を経ているか（台帳に、その差分に当たる種類「依存」の行があるかで確認。依存を削除する差分は、削除する名前と版に当たる行があるか。「承認の台帳」節）。git 依存・crates.io 以外のレジストリ・バージョン無指定の依存を追加していないか。`dependency-approvals.json` の記録が manifest・lock と一致し、この PR で足した・変えた記録の `record` / `basis` が台帳の当たる行と同じ承認の issue を指しているか（main にある既存の記録を指してよいのは、変えていない記録だけ。`make check-dependency-approvals`。機械照合は `dependency-approvals.json` の同時編集を防げない。承認が本物かは「承認の台帳」節のとおりマージする担当が確かめる） | P0 |
| ライセンス | crate・パッケージのライセンス表記が `MIT OR Apache-2.0` になっているか。GPL / LGPL / AGPL・MPL-2.0 等のコピーレフト系の依存を導入していないか | P0 |
| 重み・データのライセンス | 事前学習済み重み・語彙・データセットの取得・同梱・配布パッケージへの埋め込みについて、ライセンス・再配布可否の確認が承認されているか（台帳に、その差分に当たる種類「重み・データのライセンス」の行があるかで確認。「承認の台帳」節） | P0 |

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
| 契約の破壊的変更 | JSON 出力・終了コード・引数・配布パッケージ形式・定義ファイルのスキーマ（既存のキーの削除・意味の変更など）を変える差分が、`!` と `BREAKING CHANGE:` 付きのコミットで、承認されているか（台帳に、その差分に当たる種類「契約の破壊的変更」の行があるかで確認。「承認の台帳」節） | P1 |
| 決定性 | 乱数の seed を引数で受け取り、グローバルな乱数状態に依存していないか。浮動小数を `==` で比較せず許容差（1e-9）を明示しているか。GPU 学習の非決定性をテストの許容幅拡大で吸収していないか | P1 |
| 証拠の種別 | 測定値・判定を記録する箇所（ドキュメント・PR 本文・テスト名）に証拠の種別（テストハーネス / 模擬 / 推定 / 実機）が明記されているか | P1 |

### 保守性・自己補修性

| 観点 | 確認内容 | 優先度 |
| ---- | ---- | ---- |
| 構造化された戻り値 | 公開 API の戻り値・判定結果・状態が、将来拡張できる構造を持つ型（enum 等）か（真偽値・フラットな文字列で済ませていないか） | P1 |
| スタブの明示 | 未実装・簡易実装箇所が「実装済みを装って」いないか。ドキュメントコメントに将来仕様と対応する REQ-n が明記されているか | P0 |
| コメント規約 | crate・モジュールの入口に `//!`、公開 API に `///`（Python は docstring）で役割要約があるか。呼び出し元・呼び出し先の文脈、他層との契約が書かれているか。逐語説明や spec 本文の長い引用になっていないか（`.claude/rules/code-comment-style.md`） | P2 |
| テストと REQ-n の対応 | 挙動が REQ-n に対応づけてテストされ、テスト名またはドキュメントコメントに ID が記されているか。期待値が具体値で書かれているか（真偽値のみの assert に頼っていないか）。統計計算に既知の数値例による具体値の assert があるか | P1 |
| スコープ外事項の追跡 | 実装・レビュー中に見つかったスコープ外の事項が、当該 PR に混入せず Issue 追跡へ切り出されているか（`.claude/rules/out-of-scope-tracking.md`） | P1 |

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
| 利用者向けドキュメント | 公開 API・CLI の JSON 入出力・配布パッケージ形式を追加・変更する差分で、README・利用例・ドキュメントコメントが同じ PR で更新されているか | P2 |

### 規約（表記・コミット）

| 観点 | 確認内容 | 優先度 |
| ---- | ---- | ---- |
| 日本語規約 | コード内コメント・ドキュメントが日本語で書かれているか。エラーメッセージ・ログ・CLI 出力・JSON・MCP レスポンス等プログラムの出力文字列が英語になっているか（`.claude/rules/japanese-style.md`） | P2 |
| Conventional Commits | PR タイトル（および PR 本文に見えるコミットメッセージ）が Conventional Commits 形式か。type/scope が英語、説明文が日本語になっているか（`.claude/rules/conventional-commits.md`） | P2 |

### CI・ワークフロー

| 観点 | 確認内容 | 優先度 |
| ---- | ---- | ---- |
| 第三者 action の固定 | サードパーティ action はコミット SHA で固定されているか | P0 |
| `Fandhe-AI/actions` の例外 | `Fandhe-AI/actions` は組織内（first-party）の上流リポジトリであり、上記「第三者 action の固定」の対象ではない。reusable workflow への参照は組織方針（2026-08-18 オーナー判断）により可変タグ `@latest` の使用が認められている。`@latest` の使用・SHA pin への置き換えを求める指摘をしない | 指摘しない（例外） |
| runner 方針 | public リポジトリのため既定は GitHub ホステッドランナー。self-hosted の使用が許可されるのは `ai-review.yml` の `codex / review` ジョブ（組織承認済み例外）のみで、`codex / preflight`・`codex / post_feedback` を含む他ジョブ・他 workflow は GitHub ホステッドランナーになっているか | P0 |
| permissions | ワークフロー・ジョブの `permissions` が最小権限で明示されているか | P0 |
| secrets の扱い | secrets が `pull_request` イベントのログへ出力されていないか。`${{ }}` を `run` へ直接埋め込まず `env` 経由で渡しているか | P0 |
| `ci.yml` の現状 | `ci.yml` は稼働中（`workflow_dispatch`・`pull_request`・main への `push` で発火）で、集約ジョブ `ci-complete` と各ジョブの check（`lint-docs / *`・`rust-ci (<os>) / *`・`rust-ci-default-features (<os>)`）が必須チェックに登録されている。発火条件（`pull_request`・main への `push`）を外す・絞める差分がないか（外すと必須チェックが PR に報告されず、全 PR のマージがブロックされる）。ジョブ・check 名の観点は下 2 行で確認する | P1 |
| `ci.yml` への変更 | `ci.yml` を変更する差分では、3 OS matrix（Linux・macOS・Windows）を維持しているか、集約ジョブ `ci-complete` の `needs` に全ジョブが含まれているか、本リポに存在しない `make` ターゲット・`scripts/` を前提にしたジョブが混入していないかを確認する | P1 |
| 必須チェック名の変更 | ジョブ ID・`name:` の変更で check 名（`codex / *`・`python-ci`・`ci-complete`・`lint-docs / *`・`rust-ci (<os>) / *`・`rust-ci-default-features (<os>)`。matrix の OS の追加・削除を含む）が変わる差分に、ruleset の必須チェックの更新手順（マージ前の置換）が PR 本文に記載されているか。旧名のまま残ると全チェック pass でもマージがブロックされる | P1 |
| `release.yml` | `workflow_dispatch` 限定のプレースホルダであり、有効化には公開対象 crate 名・crates.io 公開方針の確定を要する。現状のプレースホルダ状態自体は指摘しない | 指摘しない（既知の暫定状態） |
| `macos-15` ランナーの指定 | GitHub 公式ドキュメント（https://docs.github.com/en/actions/using-github-hosted-runners/using-github-hosted-runners/about-github-hosted-runners の標準ランナー一覧）では、`macos-15`・`macos-latest` は ARM64（Apple Silicon）、Intel（x64）は `macos-15-intel`・`macos-13` 等の別ラベルである。したがって arm64 が必要なジョブの `runs-on: macos-15` は適切なラベルであり、arm64 用ラベルへの変更を求める指摘をしない。Intel 系ラベル（`-intel`・`-large`・`macos-13`）で arm64 を要するジョブを動かす差分は通常どおり P1 とする | 指摘しない（公式ドキュメントに基づく） |
| `update-external.yml` の `runner-json` | `runner-json` は folded block scalar（`>-`）で JSON 文字列 `"ubuntu-latest"`（二重引用符込み、バックスラッシュなし）を渡す正しい記法であり、`fromJSON` で `ubuntu-latest` に解決される。エスケープの誤りとして指摘しない | 指摘しない（正しい記法） |

## オーナー判断（日付・PR）

決定済みの判断と、その範囲。各行は「範囲」に書いたことだけを決定済みとして扱う。範囲を超える差分や、判断そのものを変える差分は通常どおりレビューする。

| 日付・PR | 判断 | 範囲 |
| ---- | ---- | ---- |
| 2026-11-24・#772 | 承認の記録は PR 本文でなく台帳（`docs/design/approval-ledger.md`）で確かめる。本レビューは行の有無（種類・対象・承認者）を見て、行が本物かはマージする担当がマージ前に確かめる。行が無いときの優先度は従来どおり | 「承認の台帳」節・`.github/workflows/approval-ledger-human-check.yml`（必須にしない目印の検査）と、レビュー観点の「`unsafe`/FFI」「依存の追加・更新・削除」「重み・データのライセンス」「契約の破壊的変更」の 4 行 |
