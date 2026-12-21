# fandhe-ai の C3 学習の測り方

fandhe-ai 0.17.2 で C3（バイト入力の小型 CNN）を学習し、学習時間と validation の正解数を MLX と比べる手順。
結果と経緯の正本は [#895](https://github.com/Fandhe-AI/fandhe-edge-model/issues/895)。ここは同じ測り方を別の機体（Linux・DGX Spark・CUDA・Windows の WSL2）でも回すための入口。

製品（`crates/`・`trainer/`）とは別物で、製品の workspace には入らない。推論・配布パッケージにも入らない。
依存は承認台帳の `cargo_tools` に載せる（「[依存の承認の記録](#依存の承認の記録)」）。

## 1 コマンドで回す

```sh
git clone https://github.com/Fandhe-AI/fandhe-edge-model.git
cd fandhe-edge-model/tools/fandhe-ai-trial
./run.sh
```

`run.sh` が順に行うこと:

1. `work/` が無ければデータを作る。`fandhe-edge` をビルドし、`prepare_data.py` で PR の件名から学習・validation データを作る。
   その後、毎回 `prepare_data.py --verify` で測定が読む全ファイルの sha256 を照合し、#895 と違えば止まる
2. `c3trial/`（fandhe-ai 0.17.2 で C3 を学習する小さな Rust のプログラム）をビルドする
3. 実装ごとに seed 42・43・44 で学習する。周ごとに実装の順番を入れ替え、各回の前に 1 分の load average が `LOAD_MAX` 未満になるのを最大 300 秒待つ
4. `summarize.py` で表にし、`results/<日時>/summary.md` に書く

| 環境変数 | 既定 | 意味 |
| --- | --- | --- |
| `IMPLS` | Mac: `mlx-cpu mlx-gpu fa-cpu fa-metal`（MLX が無ければ `fa-cpu fa-metal`）。Linux: `fa-cpu`（`nvidia-smi` があれば `fa-cpu fa-cuda`） | 測る実装。`mlx-cpu`・`mlx-gpu`・`fa-cpu`・`fa-metal`・`fa-cuda` 以外はビルドの前にエラーで止まる（`./test-impls.sh` で確かめる）。`mlx-*` は Mac だけ |
| `LOAD_MAX` | `12` | 各回の前に待つ load average の上限 |
| `PROFILE` | `0` | `1` で 1 step の内訳（`profile_<device>.jsonl`）も測る |
| `MLX_PYTHON` | `../../trainer/.venv/bin/python` | MLX の入った Python |

## 必要な物

- このリポの全履歴（`git clone` の既定でよい。`--depth` を付けない）。PR 番号を `git log` から集めるため
- `gh`（GitHub にログイン済み）。PR のタイトルとコミットの見出しを GraphQL で取るため
- Rust（stable）と `cargo`。初回のビルドで crates.io から依存を取る
- `python3`（標準ライブラリだけを使う。3.12 で確かめた。Unicode の版が違うと NFKC の結果が変わりうるが、そのときは sha256 の照合で止まる）
- C コンパイラ。Linux では加えて `perl` と `make`（fandhe-ai の依存の OpenSSL を同梱ビルドするため）
- 最大 RSS を測るなら、Linux は GNU time（`/usr/bin/time -v`。Debian・Ubuntu は `time` パッケージ）。無くても学習時間は測れる

通信するのは初回のビルド（crates.io）とデータの作り直し（GitHub API）だけ。学習中は通信しない。

## OS ごとの手順

### Mac（Apple Silicon）

- そのまま `./run.sh`。fandhe-ai は CPU と Metal（`fa-cpu`・`fa-metal`）を測る
- MLX と比べるときは、先にリポ直下で `make py-sync`（`trainer/` の仮想環境を lock どおりに作る）
- 低電力モードをオフにして測る（`pmset -g` の `lowpowermode 0`）。`results/<日時>/env.txt` に記録される

### Linux・DGX Spark（CUDA）

- `./run.sh`。`nvidia-smi` があれば `fa-cuda`（`Device::Cuda(0)`）も測る
- fandhe-ai 0.17.2 は CUDA の backend を持つ（cudarc の動的読み込み。ビルドに CUDA Toolkit は要らない）。
  実行には CUDA 13 系のドライバと NVRTC（`libnvrtc`）が要る。見つからなければ `fa-cuda` の回だけ失敗し、ほかの回は続く
- この手順の CUDA での実行は、まだ誰も確かめていない。動いたかどうかも #895 に書いてほしい
- ROCm の backend は試験段階のため、この手順では扱わない

### Windows

- WSL2 の Ubuntu で、Linux の手順どおりに回す
- ネイティブの Windows（PowerShell）では `run.sh` が動かない。`c3trial` のビルドが通ることだけを確かめた（`cargo check --target x86_64-pc-windows-msvc`）

## 出力の読み方

`results/<日時>/summary.md` の例（#895。証拠の種別：実機。Apple M5・低電力モードオフ）:

| 実装 | 学習時間の中央値 | 正解数（/97） |
| --- | --- | --- |
| MLX CPU | 12.1 s | 74・75・74 |
| MLX GPU | 4.2 s | 74・77・76 |
| fandhe-ai 0.17.2 CPU | 15.9 s | 73・76・76 |
| fandhe-ai 0.17.2 Metal | 25.6 s | 73・76・76 |

- 学習時間: 40 epoch の学習だけの秒数（データの読み込みと validation の予測を含まない）。3 seed の中央値と各値
  - 上の表の MLX の値は、モデルの初期化とデータのエンコードも含めて測った。今の `mlx_side.py` は fandhe-ai 側と同じく学習ループだけを測る
- 正解数: validation 97 件のうち予測が正しかった件数。全部を最多のラベルと答えると 42 件
- 倍率: `fa-cpu/mlx-cpu` などの比。大きいほど fandhe-ai が遅い
- 予測の差: 同じ seed で 2 つの実装の予測が食い違った件数と、McNemar 検定の p 値。p ≥ 0.05 なら正解率に差があるとは言えない
- 最大 RSS・peak footprint（Mac）: `/usr/bin/time` の値。学習全体の最大
- `load.jsonl`: 各回の開始時の load average と待った秒数。`LOAD_MAX` を超えたまま始まった回は時間が伸びている
- 同じ seed・同じ device なら正解数は機体によらず近い値になる見込み。学習時間は機体と負荷で変わる
  - MLX GPU は同じ seed でも回ごとに予測が数件変わる（同じ機体での再実行で 1〜2 件）

## 結果の貼り方

Fandhe-AI/fandhe-edge-model#895 にコメントで、次の 2 つをそのまま貼る。

- `results/<日時>/summary.md`
- `results/<日時>/env.txt`（OS・CPU・GPU・低電力モード・`IMPLS`）

`work/` には学習データの本文があるため、貼らない。

## データの出どころ

`data/` のうち git に入れているのは、本文を含まない次のファイルだけ。

- `init_<seed>.f32`: C3 の初期重み。`trainer/` の C3（MLX 0.32.2）を `mx.random.seed(seed)` で初期化した値
- `order_<seed>.i32`: epoch ごとの学習データの並び。同じく MLX の乱数で作った値
- `meta.json`: ラベルの並びと系列長

どちらも `python mlx_side.py export-init`（MLX の入った Python）で作り直せる。fandhe-ai 側も MLX 側もこの初期重みと並びを読むため、
実装の違い以外の差が入らない。

学習・validation データ（`data/*_ids.i32`・`data/*_labels.i32`・`work/`）は `prepare_data.py` が次の手順で作る。

1. main のコミット `d1f37fb`（#700）までの squash コミットから PR 番号を集める（357 件）
2. 各 PR のタイトルと PR 内のコミットの見出しを GraphQL で取り、`Merge` で始まる行を除いて重複を消す
3. Conventional Commits の type をラベル、説明文を入力にする
4. `fandhe-edge register`・`inspect` で group 単位に分ける（seed 42。train 885・validation 97・test 126）
5. 説明文をバイト id（NFKC・空白の詰め・UTF-8 の各バイト + 1・最大 512）にする

各段の sha256 を照合し、#895 で使ったデータと 1 つでも違えば止まる。既に `work/` があれば作り直さずに止まる。
作り直すときは `work/` を別の名前へ移してから `./run.sh` を回す。

## 依存の承認の記録

`c3trial` の直接依存。決まりは `.claude/rules/dependency-policy.md`「計測用の独立 crate（tools/）」。
台帳 `dependency-approvals.json` の `cargo_tools` の `record` がこの節を指す。

| crate | 版 | 目的 | 承認 |
| --- | --- | --- | --- |
| `fandhe-ai` | `=0.17.2` | C3 の学習・予測（テンソル・自動微分・AdamW・デバイスの選択） | 2026-12-10 利用者が承認（#895） |
| `fandhe-ai-autodiff` | `=0.17.2` | 1 step の内訳（backward の段ごとの時間）の診断 | 2026-12-10 利用者が承認（#895） |
| `fandhe-ai-tensor-core` | `=0.17.2` | 1 step の内訳（演算ごとの時間）の診断 | 2026-12-10 利用者が承認（#895） |
| `fandhe-ai-backend-metal` | `=0.17.2` | Metal の転送回数の診断（macOS だけ） | 2026-12-10 利用者が承認（#895） |

- 推移的依存: v0.17.2 のタグの fandhe-ai の `Cargo.lock`
  （<https://github.com/Fandhe-AI/fandhe-ai/blob/v0.17.2/Cargo.lock>）から crates.io の 138 件を抜いた
  `c3trial/fandhe-ai-lock.json` に揃える。審査は fandhe-ai の `.claude/rules/deps-policy.md`（同じタグ）
- ライセンス: `c3trial/deny.toml` は本リポの `deny.toml` の許可に `CDLA-Permissive-2.0`（`webpki-root-certs`。
  fandhe-ai の `ureq` 経由）を足したもの。道具は配布しないため許す（2026-12-10 承認）
- 配布サイズ・推論レイテンシへの影響: 無し（製品の workspace・配布パッケージに入らない）
