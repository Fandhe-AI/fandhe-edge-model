# 承認の台帳

承認が要る変更について、誰がどの issue で承認したかを 1 か所に残す台帳。
自動レビュー（ai-review の codex）には PR 本文も issue も渡らないため、承認の記録はこの台帳の行で確かめる。
確かめ方と承認者の範囲は AGENTS.md の「承認の台帳」節が正。

## 書き方

- 1 行 = 1 承認。承認の対象になる変更を入れる PR で、その変更と同じ PR に行を足す。自動レビューが当たる行と見るのは、その PR で足された行だけ。
  同じ承認の issue を別の PR で使うときも、その PR で行を足す
- 行は足すだけにする。取り消し・範囲の変更・誤りの訂正も、新しい行で書く（既存の行を書き換えない・消さない）
- 承認の前に、承認者が承認の issue（本文かコメント）に「何を・どの範囲で承認するか」を書く（依存は dependency-policy の 1〜5 も書く）。PR の本文・コメントは承認の記録に使わない
- 取り消しは、対象を「取り消し: <元の行の日付と対象>」で始める行で書く
- 2026-11-24 より前の日付の行は過去の記録で、新しい差分の承認には使えない
- マージする担当は、台帳に差分がある PR のマージ前に、足された行すべてのリンク先を開き、その役割の人が投稿者としてその範囲を承認したことを確かめる。
  確かめられない行があればマージしない。台帳に差分がある PR は自動マージ（implement-issue-tree の `autoMerge`）に任せない。
  目印は `.github/workflows/approval-ledger-human-check.yml` の検査（必須にしない。HEAD にあると自動マージが辞退する）

| 欄 | 書くこと |
| ---- | ---- |
| 日付 | 承認の日（YYYY-MM-DD） |
| 種類 | 下の 5 つのどれか |
| 対象 | crate・パッケージ名と版、ファイル、item、コマンド、JSON の欄など、承認した範囲。差分と照らせる粒度で書く |
| 承認者 | 承認した人の役割。「開発担当」か「開発責任者」のどちらか（AGENTS.md「承認の台帳」節）。GitHub アカウントは書かない |
| 承認の記録 | 承認を書いた issue の本文かコメントへのリンク |

| 種類 | 当たる変更 |
| ---- | ---- |
| `unsafe` | `unsafe` の新規追加、`allow(unsafe_code)` の追加、承認済み item の本体の変更（`unsafe-allowlist.json`） |
| 依存 | Rust・Python の依存の追加・更新・削除、承認済みの依存を置く層の追加（`dependency-approvals.json`） |
| 重み・データのライセンス | 事前学習済み重み・語彙・データセット・外部のデータと許諾文の取得・同梱・配布パッケージへの埋め込み（ライセンスと再配布可否の確認） |
| 契約の破壊的変更 | JSON 出力・終了コード・引数・定義ファイルのスキーマ・配布パッケージ形式の変更（`!` と `BREAKING CHANGE:`） |
| 非公開の仕様 | 非公開の spec（`docs/spec`）の内容をこのリポへ載せる範囲、spec が検討中・未確定とした事項を確定扱いにする判断 |

`dependency-approvals.json`・`unsafe-allowlist.json` は manifest・lock・出現箇所との機械照合のための台帳で、
この台帳と役割が違う。依存と `unsafe` の変更では両方を更新する。
自動レビューが行の有無を見る範囲は、AGENTS.md のレビュー観点の表のとおり。

## 台帳

2026-11-24 より前の承認は、承認の issue がある分だけ写した。
issue に承認の投稿が無いもの（PR 本文・`.claude/rules/dependency-policy.md` の表・`trainer/pyproject.toml` の冒頭コメントにだけあるもの、`libc` と `darwin::pidinfo` のように記録が issue（#329）を指すが承認の投稿が無いもの）は写していない。
それらは main に入った時点の記録のまま扱う。

| 日付 | 種類 | 対象 | 承認者 | 承認の記録 |
| ---- | ---- | ---- | ---- | ---- |
| 2026-09-29 | 依存 | `serde_json` `=1.0.151`（dev-dependency）と `unicode-normalization` `=0.1.22` を推論ランタイム層（`crates/runtime`）へ置く | 開発責任者 | [#112 のコメント](https://github.com/Fandhe-AI/fandhe-edge-model/issues/112#issuecomment-5890408061) |
| 2026-10-01 | 契約の破壊的変更 | `package` の合否判定へ定義の合否基準を接続（スキーマ追加・出力契約の変更。#341） | 開発責任者 | [#328 の本文](https://github.com/Fandhe-AI/fandhe-edge-model/issues/328) |
| 2026-10-01 | 契約の破壊的変更 | `package` で推論の p95 と容量を定義の `limits` と照合（#342） | 開発責任者 | [#338 の本文](https://github.com/Fandhe-AI/fandhe-edge-model/issues/338) |
| 2026-10-01 | 契約の破壊的変更 | `evaluate` へ下限基準（majority）との McNemar 比較を接続（#343） | 開発責任者 | [#339 の本文](https://github.com/Fandhe-AI/fandhe-edge-model/issues/339) |
| 2026-10-01 | 契約の破壊的変更 | `package` の合否へ McNemar の判定を結合しない範囲へ戻す（#345） | 開発責任者 | [#344 の本文](https://github.com/Fandhe-AI/fandhe-edge-model/issues/344) |
| 2026-10-03 | 契約の破壊的変更 | `package` の出力 JSON へ容量内訳と p95 を載せる（#350） | 開発責任者 | [#340 の本文](https://github.com/Fandhe-AI/fandhe-edge-model/issues/340) |
| 2026-10-07 | 重み・データのライセンス | Qwen2.5-0.5B-Instruct（Apache-2.0）を PoC-26 で使う。トークナイザー golden fixture を `fixtures/poc26/` に置く（#450）。配布パッケージへの同梱は含まない | 開発担当 | [#387 のコメント](https://github.com/Fandhe-AI/fandhe-edge-model/issues/387#issuecomment-6029526227) |
| 2026-10-09 | 契約の破壊的変更 | Phase 2 バッチ A（#477〜#480）の入出力契約（#499・#501・#502） | 開発担当 | [#469 のコメント](https://github.com/Fandhe-AI/fandhe-edge-model/issues/469#issuecomment-6078950743) |
| 2026-10-09 | 契約の破壊的変更 | Phase 2 バッチ B（#497・#481・#482・#483）の入出力契約（#503・#504・#505） | 開発担当 | [#469 のコメント](https://github.com/Fandhe-AI/fandhe-edge-model/issues/469#issuecomment-6082839611) |
| 2026-10-10 | 契約の破壊的変更 | Phase 2 バッチ C（#484・#485・#486）の入出力契約（#509・#511・#512） | 開発担当 | [#469 のコメント](https://github.com/Fandhe-AI/fandhe-edge-model/issues/469#issuecomment-6092559365) |
| 2026-10-10 | 契約の破壊的変更 | Phase 2 バッチ D（#487〜#490）の入出力契約（#513・#514・#516） | 開発担当 | [#469 のコメント](https://github.com/Fandhe-AI/fandhe-edge-model/issues/469#issuecomment-6095453035) |
| 2026-10-10 | 契約の破壊的変更 | Phase 3 バッチ E（#506・#491・#492・#493）の入出力契約（#518・#520） | 開発担当 | [#469 のコメント](https://github.com/Fandhe-AI/fandhe-edge-model/issues/469#issuecomment-6097690388) |
| 2026-10-14 | 重み・データのライセンス | Qwen2.5-1.5B-Instruct・Qwen2.5-7B-Instruct（Apache-2.0）の取得。重みはリポの外に置く | 開発担当 | [#550 のコメント](https://github.com/Fandhe-AI/fandhe-edge-model/issues/550#issuecomment-6160402937) |
| 2026-10-16 | 契約の破壊的変更 | 定義ファイル・配布パッケージのメタデータへ入力表現の宣言（`byte`・`tokenizer`。宣言なしは `byte`）を足す（#588） | 開発担当 | [#402 の本文](https://github.com/Fandhe-AI/fandhe-edge-model/issues/402) |
| 2026-10-16 | 重み・データのライセンス | `qwen2_lora` の配布パッケージへ Qwen2.5-1.5B-Instruct の重みを同梱する（LICENSE の同梱・改変の記録が条件） | 開発担当 | [#387 のコメント](https://github.com/Fandhe-AI/fandhe-edge-model/issues/387#issuecomment-6208393089) |
| 2026-10-17 | 重み・データのライセンス | Unicode データ（`crates/runtime/src/tokenizer/unicode_tables.rs`）と許諾文 `UNICODE-LICENSE.txt` の同梱・再配布 | 開発担当 | [#411 のコメント](https://github.com/Fandhe-AI/fandhe-edge-model/issues/411#issuecomment-6227862595) |
| 2026-10-27 | 契約の破壊的変更 | 定義ファイルに任意項目 `instruction` を足し、`qwen2_lora` の system プロンプトの冒頭に使う（#669） | 開発担当 | [#666 のコメント](https://github.com/Fandhe-AI/fandhe-edge-model/issues/666#issuecomment-6436052073) |
| 2026-10-27 | 契約の破壊的変更 | `register --previous-project-dir` の `reasons` にベースモデルの変更を足す（#668） | 開発担当 | [#667 の本文](https://github.com/Fandhe-AI/fandhe-edge-model/issues/667) |
