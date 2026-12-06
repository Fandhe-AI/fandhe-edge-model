# fandhe-edge-model

用途専用の小型ローカル判定モデルを作成・評価するツールの実装リポジトリです。利用者が用意した選択肢（ラベル）・入出力構造・学習データ・独立した評価データから、数十 MB 以下を志向する判定モデルを作り、Claude Code・Codex などから呼び出せるようにすることを目指します。

## 位置づけ

- **本リポジトリは public** です（OSS として公開する方針）
- **仕様・要件定義**: [fandhe-edge-model-spec](https://github.com/Fandhe-AI/fandhe-edge-model-spec)（`docs/spec` に submodule 参照。**private リポジトリとして意図的に非公開を維持**する方針であり、アクセス権のない環境からは submodule を解決できません）

## ステータス

実装は進行中です（CLI 7 工程は結線済み。進捗は Issue で管理します）。ビヘイビア定義は spec リポの [`04-behavior/`](https://github.com/Fandhe-AI/fandhe-edge-model-spec/blob/main/04-behavior/README.md)（旧要件 REQ-15〜41 を移行済み。旧要件定義は [`archive/`](https://github.com/Fandhe-AI/fandhe-edge-model-spec/blob/main/archive/README.md) に保存）、タスク定義は [`05-tasks.md`](https://github.com/Fandhe-AI/fandhe-edge-model-spec/blob/main/05-tasks.md)（TASK-15.1〜41.12）、マイルストーンは [`06-roadmap.md`](https://github.com/Fandhe-AI/fandhe-edge-model-spec/blob/main/06-roadmap.md)（M6〜M12。初期スコープは M6〜M10、その後に M12〔REQ-41・公開モデルの追加学習〕）を参照してください。

## 実装方針（要点）

- **薄い統合ツール**: 定義・データ検査・評価契約・成果物管理・CLI・推論ランタイムを自作し、学習は差し替え可能なワーカー（MLX など、または Rust の candle／burn）として呼び出します（暫定の推奨構成）
- **推論は学習に依存しない**: 推論ランタイムと配布パッケージに学習側の依存を持ち込みません
- **モデルの種類の選択口**: 判別型・生成型などの種類を同じ選択口から選べるようにし、種類は PoC の結果で増やします
- **評価契約**: 評価データの凍結・ハッシュの不変・下限基準に対する有意性の判定を、評価器の正しさとあわせて保証します
- **入力表現**: 既定は byte。モデルの種類（kind）ごとに byte か事前学習モデルのトークナイザーを選べる方針です（REQ-41・M12。sw2k などの自作語彙は除外のまま）。`artifact.json` の `input_representation`（`byte`｜`tokenizer`）で宣言します（tokenizer は `qwen2_lora` だけ CLI が受け付け、`infer`・`select`・`evaluate`・`package` で使えます。他の kind の tokenizer は `invalid_input` で拒否します。REQ-41・TASK-41.4・#626・#662）
- **呼び出し口**: CLI＋JSON を基本とします。ローカル MCP・Codex からの呼び出しも要件に含みますが、実クライアントとの接続は初期スコープ外です
- **ローカル完結**: 推論・学習・評価はローカルで完結させます
- **実装言語の境界**: 共通コアを Rust 中心とする案を暫定で推奨しています。学習側をどこまで Rust に寄せるかは未決です

詳細なビヘイビア（要件）は spec リポの [`04-behavior/`](https://github.com/Fandhe-AI/fandhe-edge-model-spec/blob/main/04-behavior/README.md) を唯一の正（SSOT）とします。

## `evaluate` 工程の出力（REQ-24・REQ-27・REQ-33・#314）

`fandhe-edge evaluate`（`--candidate <N>`）は、凍結した評価データへ選定済み候補を **1 回だけ** 適用し、JSON を 1 つ出力します。出力スキーマは 2026-09-30 にオーナー承認済みです（入出力契約への加算的な追加）。

評価データがあり評価が完了した場合（exit 0）:

```json
{"step":"evaluate","status":"ok","candidate":0,"kind":"c1","n_total":100,"correct":90,"accuracy":0.9,"macro_f1":0.88}
```

| フィールド | 意味 |
| ---------- | ---- |
| `candidate` | 評価した候補の番号 |
| `kind` | 候補のモデルの種類 |
| `n_total` | 評価データの件数（分母。0 件は完了にならない） |
| `correct` | 正解した件数 |
| `accuracy` | 正解率（`correct / n_total`） |
| `macro_f1` | Macro-F1（評価器で算出。分母 0 のラベルは平均から除外し、全ラベルで未定義なら `null`） |

評価データが未定義のときは `{"step":"evaluate","status":"skipped",...}`（exit 0）で、評価済みを装いません。成功時は `candidates/<N>/evaluation_record.json` を書き、`package` は記録と最終 test の台帳での適用完了を確認してから公開します。値は例示です。出力にはこのほか `per_label`・`type_meaning_quadrant`・`calibration`・`abstention`・`comparison`・`reproducibility`・診断レポート `diagnostics`（REQ-29・#492）が加わります。正解率の Wilson 区間は評価の出力には含めず、`package` の合否照合で使います。

定義ファイルに省略可能な `baseline_comparison`（例 `{"assumed_p_b_bp":1500,"assumed_p_c_bp":500,"power_bp":8000}`）を書いたときだけ、`evaluate` は下限基準（majority）との McNemar 比較を行い、結果（`majority_label`・`baseline_correct`・`b`・`c`・`required_n`・`verdict`）を評価記録 `evaluation_record.json` の `baseline_comparison` に残します（出力 JSON は変わりません。REQ-25・#339）。3 つの値は 1 万分率の整数で、`assumed_p_b_bp`・`assumed_p_c_bp` は 0..=10000（`p_b > p_c`・和は 10000 以下）、`power_bp` は 1..=9999、有意水準 α は 0.05 で固定です。`verdict` は `significantly_better`・`not_significantly_better`・`undeterminable`（評価件数が仮定から事前計算した必要件数に満たない）です。majority は train 分割のラベルだけから作り（validation・評価データは使わない）、最終 test の適用前に確定します。`package` は記録の比較欄を計算し直して照合し、majority・必要件数・`baseline_correct`（凍結した評価データから数え直し）・件数の整合・`verdict` の改変、欄の有無の食い違いは `invalid_input` で止めます。`b` と `c` を同じ量だけずらす改変は検出できません（候補の予測の封印記録が要る。#168 の範囲）。`verdict` は `package` の合否（`judgment`・終了コード）には使いません（記録と照合のみ。`baseline_comparison` だけの定義の `package` は `judgment:null`・`acceptance_defined:false`・exit 0 で、`acceptance` と併記しても合否は正解率だけで決まります。#344）。

定義ファイルに省略可能な `out_of_scope_label`（`options[].id` のいずれか）を書くと、`infer` は argmax がそのラベルの行の `status` を `out_of_scope` にします（行の形は `ok` と同じで、`scores` も変わりません。`JudgmentStatus` の値は `ok`・`out_of_scope`・`abstain`〔#497。下記〕）。`infer --text` はその行を stdout に出して exit 11（`out_of_scope`。`{"code","message"}` 形ではない）で終わり、`infer --input-file`（`--out` を含む）は全行を計算できれば exit 0 のままで、行の `status` で区別します（`--out` の要約は不変）。存在しない id・`null`・空文字・文字列以外は `invalid_input`、省略時は従来と同じ出力で定義の正準化ハッシュも変わりません（REQ-22・REQ-21・TASK-22.2・#478。`evaluate` は `out_of_scope_label` と `abstention` の `out_of_scope` に出します）。

追加学習の種類 `qwen2_lora` を使うときは、定義ファイルに省略可能な `base_model`（`name`・`sha256`〔ファイル名 → sha256。`config.json`・`tokenizer.json`・1 件以上の `*.safetensors`〕・任意の `license`・`origin`〔`https://` のみ〕）を書き、`train --kind qwen2_lora --base-model-dir DIR`（cwd 配下）で場所を渡します。`train` は学習ワーカーの起動前に sha256 を照合し、不一致は `invalid_input` で止めます。欄が無い定義の正準化ハッシュは変わりません（REQ-41・REQ-40・#628）。学習の実行デバイスは `--device cpu|gpu`（既定 cpu）、`qwen2_lora` の batch 件数は `--batch-size N`（`1..=64`。既定は 4 のまま）で指定でき、7B（Qwen2.5-7B-Instruct）は 32 GB 機で batch 4 が成立しないため `train --kind qwen2_lora --candidate 2 --base-model-dir DIR --device gpu --batch-size 2` のように指定します。`--batch-size` は `qwen2_lora` だけが受理し（それ以外は `invalid_input`）、値は候補ディレクトリの `train_batch_size.txt` に記録して `select`・`evaluate`・`package` が照合します（REQ-41・REQ-39・#689）。

明示指定専用の種類の候補番号は固定です（既定候補 c1=0・c3=1、`qwen2_lora`=2、`autoregressive`=3）。`--kind autoregressive` だけを指定すると候補は 0・1・3 で、2 は欠番です。欠番・範囲外の `--candidate` は `invalid_input`（64）で、`train --all` の出力の `candidate` と保存先 `candidates/<N>` も固定番号です（REQ-19b・REQ-41・#697）。

定義ファイルの省略可能な `instruction`（タスクの説明。1〜1024 バイト・前後の空白なし・制御文字〔改行含む〕なし、`null`・空・範囲外は `invalid_input`。`qwen2_lora` の system プロンプトの冒頭に使い、学習リクエストの `config.system_instruction` へ写す。省略時は既定の文面で、定義ハッシュも変わらない。REQ-41・#666）。

評価データがあり `evaluate` が校正（温度 T・保留しきい値 τ）を記録したプロジェクトでは、`package` が `package/calibration.json`（1 行 JSON。`{"onnx_sha256","label_order","temperature","threshold"}`）を同梱し、容量内訳の `calibration` 枠に計上します（`package` の stdout の形は不変）。`infer` は `calibration.json` があれば、校正後の確信度が τ 未満の行の `status` を `abstain` にします（行の形・`scores` は `ok` と同じ。判定規則は `evaluate` と共通）。優先順は `out_of_scope` > `abstain` > `ok` で、`infer --text` の `abstain` は exit 12（`pending`）、`--input-file`（`--out` を含む）は全行を計算できれば exit 0 のままです。`calibration.json` が配布 ONNX の sha256・定義の宣言順と一致しない、T・τ が範囲外、未知キーは `invalid_input`。評価データが無いプロジェクトには同梱されず、`infer` は保留を返しません。同梱するときは配布用の `package/artifact.json` に `calibration_sha256`（`calibration.json` 全体の sha256）を追記し（候補側の `artifact.json` は変えない）、`infer` は記録があるのにファイルが無い・記録が無いのにファイルがある・sha256 の不一致を `invalid_input` で拒否します（τ の改変や削除をパッケージ内の自己整合で検出。REQ-39）。`artifact.json` ごとの改変の検出は外部台帳（#168）の範囲です（REQ-22・REQ-28・REQ-30・#497）。

`package` は配布用の `package/artifact.json` に `definition_sha256`（`package/definition.json` のバイト列の sha256）も追記し、`infer` は欄があれば `definition.json` と照合して、不一致を `invalid_input`（`package definition does not match its recorded hash`）で拒否します（欄の無い旧パッケージは照合しません）。あわせて `package` は版管理台帳 `<project>/version_ledger.json` に、配布用 `artifact.json`・`data/train.jsonl`・`selection_record.json` の sha256 を同じ版 ID（`v1`・`v2`…）で記録して読み取り専用にし、stdout の末尾に `"version":{"id","previous"}` を載せます（`--previous-project-dir OLD` で OLD の台帳を照合して引き継ぎます）。`infer --version-ledger L [--version-id V]` は配布用 `artifact.json` を台帳の model 版と照合してから推論します（前版への復帰。定義・ONNX・校正は `artifact.json` の記録を介して束縛されます。台帳ファイル自体の改変は検出しません。REQ-39・#491）。

## Claude Code プラグイン（#726・REQ-33・REQ-36・REQ-38）

自分で作った判定モデルを、Claude Code から skill `judge` で呼べます。プラグインの中身は skill と判定ラッパーだけで、モデルとバイナリは同梱しません。

- 導入: [plugin/README.md](./plugin/README.md)。詳しい手順は [plugin-install-procedure](./docs/design/plugin-install-procedure.md)
- 公開前に確かめたことと残っていること: [plugin-release-checklist](./docs/design/plugin-release-checklist.md)

### 正答率の目安

モデルは利用者が自分のデータで作るため、正答率は選択肢と例文で変わります。下は本リポジトリで試した 1 つの例で、保証する値ではありません。この例のモデル・例文・評価データは配布していません。

例: Playwright MCP 0.0.83 のツール選択（26 択）。モデルは既定候補のバイト CNN（kind `c3`・配布 0.6 MB）。証拠種別は実機（Mac・Apple Silicon）。

| 何で測ったか | 件数 | 値 | 注 |
| ------------ | ---- | -- | -- |
| 凍結した試験データ（1 回だけ適用） | 324 | 84.7% | 学習が 757 場面の時点（#705） |
| 作り置きの確認用データ（半分は学習に無い画面・目的） | 324 | 93.0 ± 0.8% | 学習 2,946 場面・学習のやり直し 5 回の平均。学習量を決める判断に何度も使ったため、試験より甘く出うる（#705） |
| 実際の作業で Claude が選んだツールとの一致（1 回目） | 55 | 68%（37.6 件） | 判定を見せずに集めた文。5 回の平均（#704） |
| 同上（2 回目。中身を読む作業が多め） | 29 | 50%（14.4 件） | 同上（#704） |

- 実際の作業の文は短く、操作の決め手が書かれないことが多いため、作り置きのデータより下がります。Claude の選択が唯一の正解とは限りません
- 判定にかかる時間は中央値 12 ms・p95 23 ms でした（常駐あり・低電力モードはオフ。#726）

### 既知の制約

- 確かめた環境は macOS（Apple Silicon）と Claude Code 2.1.325・2.1.326 だけです
- モデル（パッケージ）は同梱しません。`register` から `package` までの工程で自分で作ります。学習ワーカーは Python（uv）と MLX を使います。判定（`infer`・`serve`）は Python なしで動きます
- バイナリは Rust（cargo）でビルドして入れます。ビルド済みのバイナリは配っていません
- 置き場所 1 つにつきパッケージ 1 つです。複数のモデルの切り替えは扱いません
- 常駐に委ねるのは `infer --text`（1 回に 1 文）だけです
- 判定の履歴は既定で保存しません。有効にすると入力の全文が手元のファイルに平文で残ります（下の「判定の履歴の保存」）
- 推論・常駐は通信しません。通信するのは導入のとき（`cargo install --git` と marketplace の取得）だけです

## 常駐プロセス `serve`（#708・#709・REQ-21・REQ-33・REQ-38・REQ-39）

`fandhe-edge serve --package <dir>` は 7 工程の外にある補助コマンドです。前景で動き、起動時に worker 子プロセスを起こし、worker がパッケージを `infer` と同じ検査（sha256 の全量照合を含む）で読み込んで保持します。親は `infer --text` の要求を Unix ソケットで受け、worker へ渡します。親は置き場所・ロック・ソケット・待ち行列・見張りを受け持ちます。複数のプロジェクト・セッションが 1 つの常駐を共有し、重いモデルの読み込みを 1 回に抑えます。

- 置き場所は `$HOME/Library/Application Support/fandhe-edge/`（`FANDHE_EDGE_SERVE_DIR` で変更）。ディレクトリ 0700・ソケット `serve.v1.sock` 0600・二重起動防止は `serve.lock`。ネットワークでは待ち受けません。置き場所が 0700 でない、またはソケットが無いときは、`infer` は何も出さず単独で判定します。ソケット名の数字は常駐と CLI の間の取り決めの版です。#708 の版の常駐（`serve.sock`）が動いていても、新しい CLI はそれを見ず、何も出さず単独で判定します。新しい `serve` は、古い `serve` が動いている間は起動できません（`serve.lock`）。古い `serve` を止めてから起動してください
- `infer` は、ソケットがあり、`--text` のみ（`--id`・`--input-file`・`--out`・`--version-ledger` なし）で、`artifact.json` の ONNX と shard の sha256 が常駐のパッケージと一致するときだけ委ねます。同一性は `artifact.json`・`definition.json`・校正ファイルの sha256 も含みます。shard の実体は常駐の起動時に 1 回だけ検証し、委ねる側は構成ファイル（`artifact.json`・`definition.json`・ONNX・shard・`tokenizer.json`・`vocab.json`・校正）の配置の指紋（相対名・dev・ino・サイズ・mtime・ctime の sha256）と `artifact.json` の記録で照合します。読み込み後にファイルを書き換える・消すと指紋が変わるため委ねず、単独が全量検証して拒否します。委ねても stdout のバイト列と終了コードは単独と同じです。それ以外は今までの経路で判定します
- 委ねる処理は `infer` の監督下の worker の中で行い、検査・ハッシュ・往復・書き込みが単独と同じ時間・RSS の上限と出力の見張りの下に入ります。入力が 1 MiB を超える場合は委ねず、単独のエラーを出します
- 単独へ戻る条件: 試しの接続ができない、検査が通らない、パッケージが違う、版が違う（`version mismatch`。要求に入れた取り決めの版・CLI の版が常駐と食い違う）、**常駐が応答の前に終わった（接続が切れた）**。つながって要求を送った後の時間切れは `limit_exceeded`（20）で、単独へは戻りません。待ちは 8 件までで、超えると `limit_exceeded`
- 常駐の資源上限: 親が worker の時間と RSS を、単独の監督と同じ種類別の上限で見張ります（約 50 ms ごと）。worker 自身も同じ上限と、親がいなくなったことを見張ります
- 判定が期限を過ぎた・RSS が上限を超えたときは、その要求に `limit_exceeded`（20）を返し、worker を止めて作り直します。常駐は続き、待っていた要求は作り直しの後に処理されます
- 常駐ごと終わる場合: 起動中の時間・RSS の超過（exit 20）、作り直しの起動失敗、作り直した worker の版・パッケージが起動時と違う（稼働中に CLI を更新した・パッケージを差し替えた）、作り直しが 3 回続けて 1 件も判定できない（いずれも次の `infer` は単独で判定します）
- 常駐での 1 件の時間の上限は、単独と同じ値です（常駐向けの値は実機の計測 #710 の後に決めます）
- `FANDHE_EDGE_NO_SERVE`（任意の値）を設定すると委ねません。常駐がいる環境では stderr に `serve: delegated` または `serve: standalone (<理由>)` を 1 行出します（stdout には出しません。ソケットが無い環境は従来どおり無言）
- アイドル終了: `--idle-exit-secs <N>`（1 以上）を付けると、最後の要求から N 秒（処理中の要求がある間は数えない）要求が無ければ、worker を止め、自分のソケットを消して exit 0 で終わります。未指定は終わりません（既定値は #710 の計測後に決めます）。`serve.lock` ファイルは残りますが、ロックは終了で解放され、次の `serve` はすぐ起動できます。終了が確定した後に来た要求は接続が切れるため、`infer` が単独で判定します。確認は約 0.2 秒ごとです
- SIGTERM は既定の動きで、残ったソケットは次の起動が作り直します。接続してきた相手の uid の照合は行っていません（置き場所 0700・ソケット 0600 の権限で、他の利用者は接続できません）
- **止めるには `fandhe-edge serve --stop`**（#728）。`--package` とは排他で、どちらか一方が必須です。ソケットへ停止要求を送り、常駐が worker を止めて終わる（exit 0）のを最大 1 秒待ちます。pid を使った kill はしません
  - 出力は JSON 1 つ。止まったら `{"status":"stopped"}`、常駐が居なければ `{"status":"not_running"}`（どちらも exit 0。置き場所は作りません。残ったソケットだけでも `not_running`）。1 秒以内に終わらなければ `limit_exceeded`（20）、停止要求を受け付けない・応答が不正なら `runtime_error`（70）
  - 止めた常駐は自分のソケットだけを消します（dev・ino が起動時の記録と一致するものだけ。差し替えられたものは消しません）。`serve.lock` は並行起動の排他を保つため消しません（プロセスの終了で解放されます）
  - 止めた瞬間に判定中だった要求は `runtime_error` にならず、`infer` は単独の判定へ戻ります（`serve: standalone (serve closed the connection)`）
  - 限界: この機能より前の常駐は停止要求を知らないため `runtime_error` になります。手で止めてください。取り決めの版（ソケット名の数字）が違う常駐は見えず、`not_running` になります

## 判定の履歴の保存（#711・REQ-33・REQ-38・REQ-39）

既定では判定の履歴を保存しません。環境変数 `FANDHE_EDGE_HISTORY` が `1` のときだけ、`infer --text` の 1 件ごとに 1 行 1 JSON を手元のファイルへ追記します。**入力の全文がそのファイルに残る**ため、有効化は利用者の明示操作です。

- 有効化: 値が `1` と完全一致するときだけ有効です。それ以外の値では、ファイルもディレクトリも作りません
- 対象: `infer --text`（`--id` 付きを含む）のみです。`--input-file`（`--out` を含む）は残しません
- 置き場所: 常駐と同じディレクトリ（既定 `$HOME/Library/Application Support/fandhe-edge/`、`FANDHE_EDGE_SERVE_DIR` で変更）の `history.jsonl` です。ディレクトリは 0700、ファイルは 0600 で作ります
- 書かない条件: 置き場所が 0700 の実ディレクトリでない（symlink を含む）、`history.jsonl` が通常ファイルでない（symlink を含む）、group・other の権限がある、置き場所か `history.jsonl` の所有者が実行したユーザーでない、のいずれかに当たるときは書きません。当たったファイルは `history.jsonl.1` へ回すこともしません
- 1 行の欄:

| 欄 | 内容 |
| -- | ---- |
| `time` | 判定を終えた時刻（Unix 秒） |
| `text` | 入力の全文 |
| `output` | stdout に出した JSON を読み直した値。キーの順・数値の表記は stdout と一致しないことがあります。JSON として読めないときは文字列のままで、控えは先頭 64 KiB までです |
| `exit_code` | 終了コード（数値） |
| `elapsed_ms` | 外側で測った所要時間（ミリ秒） |
| `package` | `--package` に渡された値（非 UTF-8 は置換文字に変換） |
| `cli_version` | CLI の版 |

- 常駐へ委ねた場合も単独の場合も、判定を行った `infer` が 1 行書きます。エラーの JSON を出して終わった場合も残ります
- 上限 64 MiB を超えていたら、次の追記の前に `history.jsonl.1` へ回します。前の `history.jsonl.1` は置き換わります。回せないときは書きません。消すには `history.jsonl` と `history.jsonl.1` を削除します
- 追記は `history.lock` の排他の下で行います。ロックは短く数回だけ試し、取れなければ書きません
- 保存の失敗は無視します。stdout・stderr・終了コードは、有効でも無効でも変わりません
- 保存は判定の結果を出し終えた後に、判定の時間・RSS の上限とは別に行います。0.5 秒待っても終わらなければ保存を捨てて終わります（その 1 行は残らないことがあります）。時間・RSS の上限で止めた判定も、`limit_exceeded` の行として残ります
- 限界: 保存を途中で捨てた場合、まれに欠けた行が残ることがあります。送信はしません（手元のファイルだけです）

## 開発環境構築

```bash
git clone git@github.com:Fandhe-AI/fandhe-edge-model.git
cd fandhe-edge-model
git submodule update --init --checkout   # docs/spec（private・要アクセス権）。`make submodule` でも同じ
```

`docs/spec`（`fandhe-edge-model-spec`）は private リポジトリのため、アクセス権のない環境では submodule 取得が失敗します。実装コードのビルド・テストは `docs/spec` 抜きでも成立するよう維持します。`.gitmodules` で `update = none` にしているため、`--checkout` を付けない `git submodule update` と `cargo install --git` は `docs/spec` を取りに行きません（#758）。

ビルド成果物（`target/`）のディスク使用量とリンク時間を抑えるため、ルート `Cargo.toml` の `[profile.dev.package."*"]` で依存クレート（workspace 外）のデバッグ情報を行番号のみにしています（`dev`・`test` に効き、`crates/*` の crate は full debuginfo のままです。panic 位置・バックトレースの行番号は残り、デバッガで依存の変数・型を見られなくなるだけです）。溜まった古い成果物は `cargo install cargo-sweep` のうえ `cargo sweep --time 14`（14 日以上使われていない成果物を削除）や `cargo sweep --installed`（rustup に現存しないツールチェーンでビルドした成果物を削除）で消せます。

学習ワーカー（`trainer/`）は `PYTHONPATH` の手動設定なしに、唯一の起動口 `trainer/launch.py` から起動できます（`-I` 隔離モード必須。Issue #12）:

```bash
trainer/.venv/bin/python3 -I trainer/launch.py train --request <request.json のパス>
```

## ライセンス

MIT OR Apache-2.0 のデュアルライセンスです（[LICENSE-MIT](./LICENSE-MIT) / [LICENSE-APACHE](./LICENSE-APACHE)）。
