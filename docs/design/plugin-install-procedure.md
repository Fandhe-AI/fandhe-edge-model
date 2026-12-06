# Claude Code プラグインの導入手順と実機確認の手順

対応: REQ-33・REQ-36・REQ-38・REQ-39・#726・#730。前提は `plugin/`（#729）、`serve --idle-exit-secs`（#727）、`serve --stop`（#728）。
spec の内容は要約であり、詳細は spec の各 REQ を参照する。

## 1. 目的・担当・証拠種別

- 目的: 利用者がプラグインを入れる手順、人が実機で確かめる手順と記録欄、版のタグの切り方、パッケージの渡し方、案内文の下書きを 1 か所にまとめる。
- 担当: 導入手順（第 2 節）は利用者向け。実機確認（第 3 節）は**人**が行う。Agent は手順の準備までに留め、実機の結果を確定させない。
- 証拠種別: 人が実機で行った記録は「**実機**」。Agent が一時ディレクトリで行う予行は「テストハーネス」で、受け入れ条件を満たさない。
- 通信: `cargo install --git` と marketplace の取得は通信を伴うため、実行前に利用者が承認する（REQ-38）。本ツールの実行時（推論・常駐）は通信しない。

## 2. 導入手順（利用者向け）

1. バイナリ
   - `cargo install --git https://github.com/Fandhe-AI/fandhe-edge-model --tag <版> --locked fandhe-edge-cli`
   - `<版>` は導入するプラグインの `plugin.json` の version に `v` を付けたもの。CLI とプラグインの版は一致させる。
   - `command -v fandhe-edge` で PATH にあることを確かめる。
   - `cargo build -p fandhe-edge-cli` を使う場合、バイナリは `target/debug/` に出るだけで PATH に入らない。`export PATH="$PWD/target/debug:$PATH"` を実行したシェルから Claude Code を起動して引き継ぐ。判定ラッパーの `command -v` が失敗すると exit 70 になる。
   - 常駐のソケット名（`serve.v1.sock` の `v1`）は通信プロトコル版（`PROTOCOL_VERSION`）に対応し、プラグインのリリース版ではない。同じプロトコル版なら新旧の CLI は同じソケットを使うため、更新後の `serve --stop` で旧版の常駐も止まる。ただし停止要求を知らない旧版の常駐は停止できず、版の違う要求は `version_mismatch` で拒否される。ソケットが分かれるのはプロトコル版が変わる場合で、そのとき新版からは旧版の常駐が見えず `not_running` になる。
   - いずれの場合も、CLI を更新する前に旧版の `fandhe-edge serve --stop` で常駐を止める。止め忘れた旧版の常駐は、アイドル終了を待つか手で止める。
2. パッケージ
   - 利用者が用意する。モデルは同梱も取得もしない。完全性は既存の sha256 照合に任せる。
   - 第三者の重みを含む場合の再配布可否は、[licensing](../../.claude/rules/licensing.md) に従い利用者が判断する。
   - 置き場所はどこでもよい（例: `~/.fandhe-edge/package/`）。判定ラッパーがパッケージの親ディレクトリへ移ってから名前だけを渡すため、ガード層の閉じ込め（REQ-39）を緩めずにプロジェクト外のパッケージを使える。
   - 1 置き場所につき 1 パッケージ。
   - 手元で作ったパッケージを人へ渡すときの手順は第 6 節。
3. 環境変数
   - 全プロジェクトで使うなら `~/.claude/settings.json`、1 プロジェクトだけなら `.claude/settings.local.json`（git 管理外）の `env` に書く。例: `{"env":{"FANDHE_EDGE_PACKAGE":"/Users/<利用者>/.fandhe-edge/package"}}`
   - 絶対パスで書く（`~` は展開されない）。相対パスは Claude Code を起動したディレクトリ基準になる。
   - `FANDHE_EDGE_IDLE_EXIT_SECS` は任意。既定 600（推定値。#710 の計測後に見直す）。
4. 許可ルール
   - `permissions.allow` に、判定ラッパー `bin/fandhe-edge-judge` の呼び出しだけに一致するルールを 1 行足す。
   - 広い許可（`Bash(*)`・`sh`・`fandhe-edge` 全体）は勧めない。
   - 書式は `Bash(<プラグインの絶対パス>/bin/fandhe-edge-judge *)`。`<プラグインの絶対パス>` は `CLAUDE_PLUGIN_ROOT` の値で、確認画面の「Yes, and don't ask again for:」に表示される。選ぶとプロジェクトの `.claude/settings.local.json` に保存される。
   - 2026-11-18 の実機確認（Claude Code 2.1.326・ローカルの clone を marketplace にした場合）で確定した。呼び出しは単体で、確認画面にも 1 つのコマンドとして出た。ルールを保存した後の呼び出しでは確認画面が出なかった。
   - GitHub から追加した場合（2026-12-02 の実機確認。v0.1.0）、プラグインは `<Claude Code の設定ディレクトリ>/plugins/cache/fandhe-edge-model/fandhe-edge/<版>` に版ごとの複製として置かれ、`CLAUDE_PLUGIN_ROOT` もそこを指す。`claude plugin list` には読み込み元（Read from:）が出ない。
   - 確認画面の「Yes, and don't ask again for:」で保存されるルールは `Bash(<CLAUDE_PLUGIN_ROOT>/bin/fandhe-edge-judge *)`。パスに版が入るため、更新で版が変わればルールの取り直しが要る見込み（未確認）。
   - `CLAUDE_PLUGIN_ROOT` に空白があるとき（設定ディレクトリが `~/Library/Application Support/...` の下など）、skill はパスを `"…"` で囲んで呼ぶが、確認画面で保存されるルールはクォートが無いため当たらず、毎回確認画面が出た。`Bash("<CLAUDE_PLUGIN_ROOT>/bin/fandhe-edge-judge" *)` と手で書くと当たった（確認画面なし・exit 0）。空白の無い `~/.claude` の下での挙動は未確認。
   - `defaultMode` が `auto` だと確認画面が出ない。ルールを確かめるときは `claude --permission-mode default` で起動する。
5. marketplace の追加とプラグインの導入
   - `claude plugin marketplace add Fandhe-AI/fandhe-edge-model`（ローカルの clone パスでも可）の後、`claude plugin install fandhe-edge@fandhe-edge-model`。対話では `/plugin` から同じ操作ができる。
   - コマンドの形は Claude Code の版で変わりうるため `claude plugin --help` で確かめる。
   - 2026-11-16 の実機確認（Claude Code 2.1.325）では上の 2 コマンドで導入できた。ローカルの clone を marketplace にした場合、プラグインは clone 先のファイルをそのまま読み、タグでは固定されない（`CLAUDE_PLUGIN_ROOT` が clone 先を指す）。GitHub から追加した場合は、タグではなく main の先頭の commit を取った（2026-12-02 の実機確認。取ったのは 19935de で、`plugin/` の中身は v0.1.0 と差が無かった）。版を固定したいときは、`plugin/` の中身が導入した CLI の版と合っているかを確かめる。
   - `marketplace add` の取得は SSH の clone だった（同日の確認）。
   - プラグインの `bin/` は Bash ツールの PATH に載る（同日の確認。`command -v fandhe-edge-judge` で `plugin/bin/` のパスが出た）。
6. 動作確認
   - skill `judge` 経由で判定が通り、JSON が返ること。
   - 使い終えたら `fandhe-edge serve --stop` で手で止められること（出力は `{"status":"stopped"}` か `{"status":"not_running"}`）。

## 3. 実機確認の手順と記録欄（人が実行）

### 共通の準備

- 合成パッケージを `tmp-plugin-check/` に作る。作り方は [claude-code-permission-prompt-procedure.md](claude-code-permission-prompt-procedure.md) の第 3 節に従う（`fixtures/onnx_parity/c1.onnx` と heredoc）。
- `cargo install --path crates/cli --locked` で `fandhe-edge` を PATH に載せる。`cargo build -p fandhe-edge-cli` を使う場合、バイナリは `target/debug/` に出るだけで PATH に入らない。`export PATH="$PWD/target/debug:$PATH"` を実行したシェルから Claude Code を起動し、PATH を引き継ぐ。判定ラッパーの `command -v` が失敗すると exit 70 になる。
- `FANDHE_EDGE_SERVE_DIR` を一時ディレクトリへ向ける（普段使いの常駐とぶつけない）。`env` にも同じ値を書く。
- `FANDHE_EDGE_IDLE_EXIT_SECS` は 120 にする。30 秒では、判定の後に `ps` を見る前に常駐が終わってしまう（2026-11-16 の実機確認）。実測は設定値に対する値として記録する。
- 項目 5 で「無し」を確かめるときは、`FANDHE_EDGE_PACKAGE` を空文字で上書きする。項目を消すだけだと、ユーザー全体の `settings.json` に値があればそちらが使われる。
- 低電力モードはオフ（[ci](../../.claude/rules/ci.md) の基準）。数値にモードを明記する。
- 常駐の有無は別ターミナルで確かめる。親と worker で 2 行出る。

  ```sh
  ps -axo pid,ppid,etime,rss,command | grep '[f]andhe-edge serve'
  ```

### 項目 0: 前提の確定

- 許可ルールの書式を `/permissions` と実際の確認画面から確定する。
- `claude plugin` の導入コマンドの形と、プラグインの取得元（タグ固定か checkout か）を確定する。
- プラグインの `bin/` が Bash ツールの PATH に載るか観察する。
- 結果を第 2 節へ反映する。

### 項目 1: プラグインから判定を呼べる

- 期待値: skill 経由で判定が通り、exit 0、stdout が JSON 1 つ。

### 項目 2: アイドル終了

- 通常終了: 判定の後に Claude Code を `/exit` で終える。
- 強制終了: 判定の後に Claude Code のプロセスを `kill -9` する。
- どちらも、最後の判定からの経過秒を計り、親と worker の両方が居なくなるまでの時間を記録する。
- 期待値: アイドル時間＋数秒以内に居なくなる。ソケットが残っていない。

### 項目 3: 2 セッションで共有できる

- 同じ cwd で 2 つの Claude Code セッションから続けて判定する。
- 期待値: 常駐の親と worker の組が 1 つだけで pid が変わらない。2 件目以降は読み込み待ちなしで返る。

### 項目 4: 裏で起動した `serve` が Bash ツールの終了後も残る

- 判定の呼び出しが終わった直後に、別ターミナルで `ps` を見る。
- 期待値: 残っている。
- 残らない場合は、#726 の設計どおり `--detach` を足す新規 issue の材料として報告する。本書やプラグインは直さない。

### 項目 5: `env` がラッパーに届く

- `env` に設定したときは判定が通る。`FANDHE_EDGE_PACKAGE` を外すと code `invalid_input`・exit 64 になる。
- `FANDHE_EDGE_IDLE_EXIT_SECS` の値が常駐に効いている（項目 2 の秒数と一致する）。

### 記録テンプレート

本文を転記しない（[security](../../.claude/rules/security.md)）。入力テキスト・stdout 本文は貼らず、終了コードと件数だけにする。記録先はコミット本文（AGENTS.md「実機前提テスト」。自動レビューは PR 本文・Issue を読めない。#726 へ写してもよい）。

```text
証拠種別: 実機
実施日:
機種・OS:
Claude Code の版:
fandhe-edge の版（タグまたは commit）:
低電力モード:
項目 0（許可ルールの書式・導入コマンド・PATH）:
項目 1（exit・JSON 1 つか）:
項目 2（設定秒 / 通常終了の実測秒 / 強制終了の実測秒 / ソケット残り）:
項目 3（常駐の組の数 / pid 不変か）:
項目 4（判定直後に残っていたか）:
項目 5（env 有り exit / env 無し exit / idle 秒の反映）:
```

### 記録（2026-12-02）

項目 1 を中心に行った。項目 2〜5 は行っていない。

```text
証拠種別: 実機
実施日: 2026-12-02
機種・OS: macOS
Claude Code の版: 未記録
fandhe-edge の版（タグまたは commit）: CLI は v0.1.0（868a904）、プラグインは main の 19935de（plugin/ は v0.1.0 と差なし）
低電力モード: 未記録
項目 0（許可ルールの書式・導入コマンド・PATH）: 第 2 節 4・5 に反映（GitHub から追加・空白を含むパスのルール）
項目 1（exit・JSON 1 つか）: exit 0・stdout に JSON 1 つ（serve: delegated は stderr）。曖昧な入力では exit 12（abstain）になりうる
項目 2（設定秒 / 通常終了の実測秒 / 強制終了の実測秒 / ソケット残り）: 未実施
項目 3（常駐の組の数 / pid 不変か）: 未実施
項目 4（判定直後に残っていたか）: 未実施
項目 5（env 有り exit / env 無し exit / idle 秒の反映）: 未実施
serve --stop: {"status":"stopped"}
```

### 後片付け

- `fandhe-edge serve --stop` で常駐を止める。
- `tmp-plugin-check/` を削除し、`settings` の変更を戻し、`git status` で未追跡ファイルが無いことを確かめる。
- 使い終えた出力の削除は `trash` コマンドで行う（実行は本人）。

## 4. 版のタグの切り方

版は次の 3 か所を揃える。`trainer/tests/test_plugin.py` が一致を機械照合する。

- ルート `Cargo.toml` の `[workspace.package] version`（`Cargo.lock` も更新される）
- `plugin/.claude-plugin/plugin.json` の `version`
- `.claude-plugin/marketplace.json` の `plugins[].version`

手順:

1. 上の 3 か所を上げる。
2. 機械照合の対象外の旧版文字列を直す。対象は `plugin/README.md` の `cargo install` の行と `plugin/bin/fandhe-edge-judge` のエラー文。`grep -rn 'v<旧版>' plugin README.md` で漏れを探す。
3. `make test` と `make py-ci` を通す。
4. main にマージした commit に注釈付きタグ `v<版>` を切って push する。タグの push は共有状態を変えるため、オーナーが実行するか明示承認を得てから行う。

`release.yml`（crates.io）は本タグとは無関係（公開対象の crate はまだ無い）。ビルド済みバイナリの配布は、Rust を使わない利用者へ広げる段で別に扱う（#726）。

## 5. 制約・限界

- 1 置き場所 1 パッケージ。複数モデルの切り替えは扱わない。
- 常駐に委ねるのは `infer --text` のみ。セッション終了 hook では止めない。
- 常駐は 0700 の置き場所と 0600 の Unix ソケットだけで、ネットワークに公開しない。`serve --stop` も同じソケット経由。
- アイドル時間 600 秒は推定値。

## 6. パッケージの渡し方（置き場所と sha256）

モデル（パッケージ）は本リポで配布しない。手元で作ったパッケージを相手へ渡すときの手順。相手が自分で作るなら要らない。

渡す人:

- 中身を確かめる。`package/` には定義（`definition.json`。選択肢・指示文）と重み・語彙が入り、学習・評価データ・例文・判定の履歴は入らない。定義の文面を相手に見せてよいかを確かめる。
- 第三者の重み（Qwen2 など）を含むなら、再配布の可否を [licensing](../../.claude/rules/licensing.md) に従って人が判断する。
- 1 つのファイルにまとめて sha256 を取る。`COPYFILE_DISABLE=1` は macOS の `._` ファイルを混ぜないため。

  ```sh
  COPYFILE_DISABLE=1 tar -C <プロジェクト> -czf fandhe-edge-package.tar.gz package
  shasum -a 256 fandhe-edge-package.tar.gz
  ```

- ファイルと sha256 は別の経路で渡す（例: ファイルは共有ドライブ、sha256 はチャット）。同じ経路だと、差し替えられたときに両方がそろって変わる。

受け取る人:

- sha256 を照合する。一致しなければ展開せず、渡した人へ知らせる。

  ```sh
  echo "<sha256>  fandhe-edge-package.tar.gz" | shasum -a 256 -c
  ```

- 一覧を見て、すべて `package/` で始まることを確かめてから展開する。

  ```sh
  tar -tzf fandhe-edge-package.tar.gz
  mkdir -p ~/.fandhe-edge
  tar -xzf fandhe-edge-package.tar.gz -C ~/.fandhe-edge
  ```

- 置き場所は `~/.fandhe-edge/package/`。`FANDHE_EDGE_PACKAGE` に絶対パスで書く（第 2 節 3）。
- パッケージ内の照合（`artifact.json` に記録した ONNX・tokenizer・shard・定義の sha256）は `infer` が毎回行う。`artifact.json` ごとの差し替えはそれでは分からない（#168）ため、上の tar の照合で補う。
- 版を替えるときは、`fandhe-edge serve --stop` で常駐を止めてから置き換える。

## 7. 案内文の下書き

使ってもらう相手へ送る文の下書き。`<…>` を埋めてから送る。送るのは人。

```text
fandhe-edge（Claude Code から呼ぶ小さな判定モデル）を試してもらえますか。

必要なもの: macOS（Apple Silicon）・Rust（cargo）・Claude Code

1. CLI を入れる
   cargo install --git https://github.com/Fandhe-AI/fandhe-edge-model --tag v0.1.0 --locked fandhe-edge-cli
   command -v fandhe-edge で場所が出れば済み
2. パッケージを置く
   <ファイルの置き場所> から fandhe-edge-package.tar.gz を取り、別に送る sha256 と照合する
   echo "<sha256>  fandhe-edge-package.tar.gz" | shasum -a 256 -c
   tar -tzf fandhe-edge-package.tar.gz で中身がすべて package/ で始まることを見てから
   mkdir -p ~/.fandhe-edge && tar -xzf fandhe-edge-package.tar.gz -C ~/.fandhe-edge
3. ~/.claude/settings.json の env に置き場所を絶対パスで書く
   {"env":{"FANDHE_EDGE_PACKAGE":"/Users/<あなたのユーザー名>/.fandhe-edge/package"}}
4. プラグインを入れる
   claude plugin marketplace add Fandhe-AI/fandhe-edge-model
   claude plugin install fandhe-edge@fandhe-edge-model
5. Claude Code で判定を頼む（skill judge が呼ばれる）
   初回は確認画面が出る。「Yes, and don't ask again for:」を選ぶと、判定ラッパーだけを許すルールが保存される
6. 使い終えたら fandhe-edge serve --stop（使わなければ 10 分で自分で終わる）

知っておいてほしいこと
- 判定はすべて手元で行い、外へ通信しない
- 正答率の目安と既知の制約: https://github.com/Fandhe-AI/fandhe-edge-model の README「Claude Code プラグイン」
- 気づいたこと・外れた判定は <連絡先> へ。入力の本文は送らなくてよい
```
