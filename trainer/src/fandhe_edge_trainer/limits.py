"""学習ワーカーが読み込む外部入力の資源上限（REQ-39）を 1 箇所に集約する。

**状態: オーナー確認済み（2026-09-27。Issue #11）**。以下の各定数は学習ワーカー
固有の値であり、推論ガード層（Rust 側）向けに REQ-39 が定義する資源上限（推論
1 件あたり実行時間 10 秒・推論プロセス RSS 2GB・読み込みファイル 1GB）とは別物
として扱う。学習は推論より壁時計・RSS・データ量が大きくなるため、学習ワーカー
専用の値を本ファイルで別に定める（オーナー判断 2026-09-27）。spec（REQ-18・
REQ-39）には同日、この判断を注記として追記済み（spec リポの f695f0b）。

各定数のコメントは次の形式に統一する（Issue #11 の受け入れ条件＝オーナー
判断で値を確定しコメントに根拠を記録する、の確定した値と根拠の記録）。

- **現行値**: このモジュールで定義している値そのもの（オーナー判断で現行値の
  まま確定。値は変更しない）
- **根拠**: 対応する REQ-n・PoC-n、または「仮置き」（既存実装・レビュー指摘に
  基づく暫定案で、比較対象の外部基準を持たない）
- **証拠種別**（本ファイル内で使う根拠の分類。評価契約が定義する測定証拠の
  種別〔テストハーネス・模擬・推定・実機。[evaluation-contract](../../../.claude/rules/evaluation-contract.md)〕
  とは異なる軸であることに注意）: 目安（spec の目安値をそのまま/換算して準用）・
  推定（値を導く具体的な計算式がコメントに書かれている）・実測（実機計測）・
  仮置き（既存実装・レビュー指摘に基づく暫定案で、値を導く計算根拠を持たない）
  のいずれか
- **状態**: いずれもオーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）

この形式は本ファイルの「ジョブ全体の資源上限」節・「c3」節・「c1」節（学習
データ・モデル・ハイパーパラメータの資源上限）に適用する。`MIN/MAX_LABELS`・
`MAX_LABEL_BYTES`・`MIN/MAX_MAX_BYTES`・`MIN/MAX_SEED`（40 行目付近）は入力
スキーマの妥当性検証の境界値であり、各コメントに個別の根拠を付記している。
"""

from __future__ import annotations

#: 現行値: 1 MiB。根拠: 仮置き（学習リクエスト JSON として十分な大きさ、という
#: 経験則によるもので、外部基準は無い）。証拠種別: 仮置き。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
MAX_REQUEST_BYTES = 1 * 1024 * 1024

#: 学習ジョブ内での採点用 validation 入力（リクエストの `validation_inputs`。
#: REQ-18・REQ-27。issue #84 PR #238・選択肢 2）の上限。値は Rust 側の
#: `crates/train/src/limits.rs` および `fandhe_edge_core`（`MAX_INFER_INPUT_BYTES`・
#: `judgment::MAX_INPUT_ID_BYTES`）と揃え、共有 fixture
#: （`fixtures/train_contract/limits.json`）で照合する。
#:
#: `MAX_VALIDATION_INPUT_BYTES`: 1 件の入力の UTF-8 バイト数（現行値 1 MiB。
#: 推論入力 1 件の上限）。`MAX_VALIDATION_ID_BYTES`: 1 件の `id` の UTF-8
#: バイト数（現行値 1024）。`MAX_VALIDATION_INPUT_TOTAL_BYTES`: `id`＋`input`
#: の合計（現行値 64 MiB）。validation 入力はリクエスト JSON の内側を通るため、
#: 実際に効く上限は `MAX_REQUEST_BYTES`（1 MiB）であり、合計上限（64 MiB）は
#: それより緩い（オーナー判断で据え置き。選択肢 (a)）。1 MiB ちょうどの
#: 入力 1 件もリクエスト全体の上限を超えるため運べない。
#: 根拠: Rust 側と同じ値を独立に持つ（推定ではなく既存上限の流用）。
#: 証拠種別: 仮置き（既存上限の流用）。
MAX_VALIDATION_INPUT_BYTES = 1_048_576
MAX_VALIDATION_ID_BYTES = 1024
MAX_VALIDATION_INPUT_TOTAL_BYTES = 64 * 1024 * 1024

#: 学習結果 JSON（ワーカーの標準出力）の上限（bytes）。現行値: 1 MiB
#: （`crates/train/src/limits.rs::MAX_RESULT_BYTES`。根拠: 仮置き）。
MAX_RESULT_BYTES = 1 * 1024 * 1024

#: `validation_inputs` を持つリクエストの結果 JSON（`validation_predictions`
#: を含む）の標準出力上限の**天井**（bytes）。実際の上限はリクエストごとに
#: `contract.py::validation_result_bytes_bound`（許可するラベル・id から正確に
#: 計算。Rust 側 `validation_result_bytes_bound` と同じ式。共有 fixture
#: `result_cap_cases.json` で照合）で決め、この天井を超えるリクエストは
#: `validate_request` が `limit_exceeded` で拒否する（issue #84 PR #238 レビュー）。
MAX_RESULT_BYTES_WITH_VALIDATION = 64 * 1024 * 1024

#: 現行値: 64 MiB（累積読み取りバイト数で判定する）。根拠: 仮置き（実運用データ
#: 規模の実測値が無いため、想定データ規模から見繕った暫定値）。証拠種別: 仮置き。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
MAX_TRAIN_DATA_BYTES = 64 * 1024 * 1024

#: 現行値: 200,000 件（行数ではなく、検証を通過した examples の件数）。
#: 根拠: 仮置き。証拠種別: 仮置き。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
MAX_TRAIN_EXAMPLES = 200_000

#: 現行値: 64 KiB（JSON パース・NFKC 正規化の前に検査する）。根拠: 仮置き。
#: 証拠種別: 仮置き。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
MAX_TRAIN_LINE_BYTES = 64 * 1024

#: label_order の最小・最大件数。現行値: 2〜1024。根拠: 仮置き（下限は判定型
#: として意味のある最小の選択肢数、上限は具体的な計算根拠を持たない経験則）。
#: 証拠種別: 仮置き。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
MIN_LABELS = 2
MAX_LABELS = 1024

#: 1 ラベルあたりの最大 UTF-8 バイト数。現行値: 256。根拠: 仮置き。
#: 証拠種別: 仮置き。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
MAX_LABEL_BYTES = 256

#: max_bytes（バイト入力の最大長）の許容範囲。現行値: 1〜4096。根拠: 仮置き
#: （上限の 4096 は `check_total_tokens`〔`budget.py`〕の乗数として資源上限にも
#: 連動するが、値自体は具体的な計算根拠を持たない経験則）。証拠種別: 仮置き。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
MIN_MAX_BYTES = 1
MAX_MAX_BYTES = 4096

#: seed の許容範囲（`mx.random.seed`・`numpy.random.default_rng` が受け付ける
#: 非負 32 bit 符号なし整数の範囲に合わせる）。現行値: 0〜2**32-1。
#: 根拠: 依存ライブラリの API 仕様（外部基準あり、資源上限としての性質は無い）。
#: 証拠種別: 目安。状態: オーナー確認済み（2026-09-27。Issue #11。API 仕様に
#: 基づくため変更の必要性は低いと判断し、現行値のまま確定）。
MIN_SEED = 0
MAX_SEED = 2**32 - 1

# --------------------------------------------------------------------------
# ジョブ全体の資源上限（REQ-39: 学習時間・メモリ）。`budget.py::ResourceBudget`
# が検査する。リクエストの任意項目 `time_limit_seconds`・`rss_limit_bytes` で
# 下げることはできるが、ここでの上限を超える値は拒否する（invalid_request）。
# --------------------------------------------------------------------------

#: 現行値: 3600 秒（1 時間。1 学習ジョブあたりの上限）。根拠: REQ-18・PoC-10
#: （`train_mlx.py` の `BUDGET = 3600.0` と同じ水準）。証拠種別: 目安。
#: REQ-18 の探索予算「1 時間」との関係（オーナー判断 2026-09-27。spec の REQ-18・
#: TASK-18.1・18.2 に注記済み）: 探索予算は全候補の学習の合計に対する予算で、
#: 選定（TASK-18.1。`crates/train` に実装済み・#83・#84）は候補ごとの持ち時間を決めて、リクエストの
#: `time_limit_seconds` で各学習ジョブへ渡す。本定数は、その持ち時間が超えては
#: ならない 1 ジョブの絶対の上限として残す（持ち時間に達した候補は TASK-18.2 で
#: 「予算到達」と記録し、合格扱いにしない）。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値（1 ジョブあたり
#: 3600 秒）のまま確定）。
MAX_TRAIN_WALL_SECONDS = 3600

#: 現行値: 8 GiB（学習ジョブ 1 回あたりのプロセス RSS の既定・上限。qwen2_lora だけ
#: 下の `MAX_QWEN2_LORA_TRAIN_RSS_BYTES`＝24 GiB）。
#: 根拠: 仮置き。証拠種別: 仮置き（開発機の実メモリ規模に対する妥当性の検証は
#: PR #15 時点で未実施。CPU smoke 学習の実測ピーク RSS を参考値として計測する
#: 案があるが、計測自体は本 Issue のスコープ外〔`outOfScope` 参照〕）。
#: **論点**: `device="gpu"` の場合、同じ値が MLX（Metal）の active memory 上限
#: としても流用される（`budget.py::ResourceBudget.check`）。ホスト RSS と GPU
#: メモリという別々のメモリ空間を同一数値で管理する設計を含めて、オーナー確認
#: 済み（`budget.py::ResourceBudget.check` の docstring も参照）。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
MAX_TRAIN_RSS_BYTES = 8 * 1024 * 1024 * 1024

#: qwen2_lora の学習ジョブ 1 回あたりの RSS の既定・上限（24 GiB）。他の kind は
#: `MAX_TRAIN_RSS_BYTES`（8 GiB）のまま。
#: 根拠: 7B（Qwen2.5-7B-Instruct）の実機 PoC のピークは学習約 18.3 GB・書き出し 24.44 GB。
#: 24 GiB（25,769,803,776）は Metal の推奨ワーキングセット 24.96 GiB を下回り、PoC 追補 2 で 7B に
#: 固定した値で、推論側 `FINETUNE_INFER_RSS_LIMIT_BYTES` と同じ。
#: 証拠種別: 実機（Apple M5・32 GiB の PoC）。
#: 値は Rust `crates/train/src/limits.rs::MAX_QWEN2_LORA_TRAIN_RSS_BYTES` と同値
#: （fixtures/train_contract/limits.json で照合）。
#: 上限緩和はオーナー判断 2026-11-04・#689（先の 12 GiB は 2026-10-27・#665）。REQ-39・REQ-41。
MAX_QWEN2_LORA_TRAIN_RSS_BYTES = 24 * 1024 * 1024 * 1024


def max_train_rss_bytes_for_kind(kind: str) -> int:
    """`kind` ごとの学習 RSS の既定・上限。qwen2_lora のみ 24 GiB、他は 8 GiB。"""
    if kind == "qwen2_lora":
        return MAX_QWEN2_LORA_TRAIN_RSS_BYTES
    return MAX_TRAIN_RSS_BYTES


#: 現行値: 20,000,000（examples 件数 × epochs の見積もり上限。学習開始前に
#: 見積もりで検査し、実測を待たずに拒否する。1 ステップも回さずに reject
#: できる）。検査の仕組み自体〔見積もりベースで実測前に拒否する〕はセキュリティ
#: レビュー由来だが、`20_000_000` という具体的な数値を導く計算式はコメントに
#: 無い。根拠: 仮置き。証拠種別: 仮置き。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
MAX_TRAIN_SAMPLE_STEPS = 20_000_000

#: 現行値: 50,000,000（学習データ全体を数値トークン列へエンコードした際の
#: 総トークン数〔examples 件数 × max_bytes の見積もり〕の上限）。エンコード
#: 結果を Python のリストのリストとして保持すると、この見積もりを経ずに際限
#: なくメモリを確保してしまうため、エンコード前に検査する（P0-1）。検査の
#: 仕組み自体はセキュリティレビュー由来だが、`50_000_000` という具体的な数値
#: を導く計算式はコメントに無い。根拠: 仮置き。証拠種別: 仮置き。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
MAX_TRAIN_TOTAL_TOKENS = 50_000_000

#: 現行値: 40 MiB（学習済みモデルの重み〔float32 換算〕の総バイト数の上限。
#: 長時間・大量メモリを要する学習・ONNX 書き出しを、開始前に断念させる）。
#: 根拠: REQ-30 の配布パッケージ容量目安（約 40MB）を学習側でも早期検査の目的
#: で準用。証拠種別: 目安。
#: **論点**（記録として残す）: (1) MB と MiB の単位差（40MB ≈ 38.1MiB・
#: 40MiB ≈ 41.9MB）を無視して同一視している、(2) REQ-30 は本来推論側
#: （配布パッケージ・利用者設定の上限）向けの目安だが、学習ワーカー側でも
#: 固定値として準用する。いずれもオーナー判断により現行値（40 MiB）のまま
#: 準用することで確定した。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
MAX_MODEL_BYTES = 40 * 1024 * 1024

#: 追加学習の種類 `qwen2_lora` の書き出しモデル上限（20 GiB。REQ-39・REQ-41・
#: TASK-41.6-6・#582・#654）。LoRA 統合後の bf16 書き出しはベース重みとほぼ同じ大きさに
#: なるため、40 MiB（`MAX_MODEL_BYTES`）とは両立しない（#430）。
#: 根拠: 7B（Qwen2.5-7B）の bf16 重み 15,231 MB の約 1.4 倍（オーナー判断 2026-10-25・#654。
#: 当初の 8 GiB は 1.5B の 3087 MB の約 2.8 倍だった。#582）。Rust ガード層
#: `MAX_PACKAGE_TOTAL_BYTES`・`MAX_BASE_MODEL_TOTAL_BYTES` と同値で、推論側で読めない大きさは
#: 書き出させない。証拠種別: 推定。
MAX_QWEN2_LORA_MODEL_BYTES = 20 << 30

#: 書き出しモデル上限の種類ごとの表（REQ-39・#582）。共有 fixture
#: （`fixtures/train_contract/limits.json` の `max_model_bytes_by_kind`）と Rust 側
#: `crates/train/src/limits.rs` で照合する。
MAX_MODEL_BYTES_BY_KIND: dict[str, int] = {
    "c1": MAX_MODEL_BYTES,
    "c3": MAX_MODEL_BYTES,
    "autoregressive": MAX_MODEL_BYTES,
    "qwen2_lora": MAX_QWEN2_LORA_MODEL_BYTES,
}


def max_model_bytes_for_kind(kind: object) -> int:
    """`kind` の書き出しモデル上限（bytes）。表に無い値・str 以外は最も厳しい
    `MAX_MODEL_BYTES` に落とす（fail-safe。REQ-39）。"""
    if isinstance(kind, str):
        return MAX_MODEL_BYTES_BY_KIND.get(kind, MAX_MODEL_BYTES)
    return MAX_MODEL_BYTES


# --------------------------------------------------------------------------
# kind="c3" のアーキテクチャ・ハイパーパラメータ上限。
#
# 本来は「新しい kind を追加する際に共通コア・既存の種類の実装を改変しない」
# （拡張点の閉じ方）という方針上、kind 固有の上限は `kinds/c3.py` 側に置く方が
# 望ましい。ここへ集約しているのはレビュー指摘（「資源上限は名前付き定数として
# limits.py へ集約する」）に従うためで、C1 等の追加時にこのセクションが
# 肥大化するようなら kind ごとの上限モジュールへ分割することを検討する。
#
# 以下の各定数はすべて 現行値=既存実装のとおり／根拠=仮置き（レビュー指摘に
# 基づく暫定案で、個別の計算根拠は持たない）／証拠種別=仮置き／
# 状態=オーナー確認済み（2026-09-27。Issue #11。現行値のまま確定）。
# --------------------------------------------------------------------------
MAX_C3_EMB = 1024
MAX_C3_FILTERS = 1024
MIN_C3_WIDTHS = 1
MAX_C3_WIDTHS = 8
MAX_C3_WIDTH_VALUE = 31
MAX_C3_EPOCHS = 1000
MAX_C3_BATCH_SIZE = 4096
MAX_C3_LR = 1.0
MAX_C3_WEIGHT_DECAY = 1.0

# --------------------------------------------------------------------------
# kind="c1" のハイパーパラメータ・語彙構築の上限（TASK-19.2。REQ-19・REQ-39）。
# 上記 C3 セクションと同じ考え方（新しい kind を追加する際に既存の種類の実装を
# 改変しない拡張点の閉じ方）で、c1 固有の上限を独立したセクションとしてここへ
# 追加する。
#
# 以下の各定数は 現行値=既存実装のとおり／状態=オーナー確認済み（2026-09-27。
# Issue #11。現行値のまま確定）で共通する。根拠・証拠種別は定数ごとに
# 異なる: `MAX_C1_NGRAM`（int64 演算の範囲からの計算根拠あり）・
# `MIN_C1_C`（float32 の有限性からの計算根拠あり）・`MAX_C1_BATCH_ELEMENTS`
# （確保テンソルの積からの計算根拠あり）は証拠種別=推定（計算根拠あり）。
# `MAX_C1_VOCAB_CANDIDATES`・`MAX_C1_VOCAB_CHUNK_WINDOW_ELEMENTS` は目標値から
# 逆算したメモリ見積もりの記載があるため証拠種別=推定（計算根拠あり）。
# `MIN_C1_MIN_DF`・`MAX_C1_MIN_DF`・`MAX_C1_MAX_FEATURES`・`MAX_C1_C`・
# `MAX_C1_SPARSE_ELEMENTS`・`MAX_C1_EPOCHS`・`MAX_C1_BATCH_SIZE`・`MAX_C1_LR`
# は具体的な数値を導く計算式を持たないため証拠種別=仮置き（根拠=仮置き）。
# `MAX_C1_C` は `MIN_C1_C` と対で並べているが、下限のような有限性からの計算式は
# 持たない（`l2_coef = 0.5 / (C * n_examples)` は C が大きいほど 0 に近づく
# だけで非有限にはならないため、上限を導く計算根拠にはならない。レビュー
# 指摘〔codex, Issue #11 PR #15〕）。
# --------------------------------------------------------------------------

#: n-gram の n の許容上限。base-257 キー化（`kinds/c1.py::_ngram_keys`）は
#: `257 ** n` の int64 演算に依存するため、n=7 でも `257**7 ≈ 1.2e17` は
#: int64 の範囲（最大 ≈ 9.2e18）に十分収まる。7 を超える n は語彙構築の
#: 計算量・メモリ見積もりが不透明になるため許可しない。
MAX_C1_NGRAM = 7

#: `min_df`（文書頻度の下限）の許容範囲。
MIN_C1_MIN_DF = 1
MAX_C1_MIN_DF = MAX_TRAIN_EXAMPLES

#: `max_features`（語彙の最大列数）の許容範囲。既定値 200,000 の 10 倍を上限とする
#: （REQ-30 の配布パッケージ容量目安をモデルサイズ側の `check_model_bytes` で
#: 別途検査するため、ここでの上限はモデル構築前の一次的な妥当性検査に留める）。
MAX_C1_MAX_FEATURES = 2_000_000

#: sklearn 風の正則化強度 `C`（大きいほど正則化が弱い）の許容範囲。
#: 下限（`MIN_C1_C`）は罰則係数 `0.5 / (C * n_examples)` が float32 でも
#: 有限に収まるための値（C=1e-6・n_examples=1 で係数 5e5）。これより小さい C
#: は係数が発散し、設定誤りが `training_diverged` に化けるため `invalid_config`
#: で拒否する。根拠: REQ-39（計算式あり）。証拠種別: 推定（計算根拠あり）。
#:
#: 上限（`MAX_C1_C`）は `MIN_C1_C` と対称に置いているが、C が大きいほど
#: 罰則係数は 0 に近づくだけで非有限にはならないため、下限と同種の計算根拠は
#: 持たない（正則化が実質ゼロに近づく設定を許容し続けてよいかという妥当性の
#: 論点であり、有限性の論点ではない）。現行値 1.0e6 は具体的な数値を導く
#: 計算式を持たない暫定値。根拠: 仮置き。証拠種別: 仮置き。
#: 状態: オーナー確認済み（2026-09-27。Issue #11。レビュー指摘
#: 〔codex, PR #15〕により証拠種別を「推定」から「仮置き」へ訂正した上で、
#: 現行値のまま確定）。
MIN_C1_C = 1.0e-6
MAX_C1_C = 1.0e6

MAX_C1_EPOCHS = 1000
MAX_C1_BATCH_SIZE = 4096
MAX_C1_LR = 10.0

#: 語彙構築中（`kinds/c1.py::_build_vocabulary`）に、文書頻度の集計配列
#: （`(n, base257 key)` を束ねた結合キーと、その出現件数を保持する 2 本の
#: numpy 配列）が保持しうる相異なるキー数の上限。numpy によるベクトル化抽出
#: （チャンクごとの `np.unique` によるマージ）はこのキー数そのものを抑制
#: しないため、病的な入力（極端に長い・多様なバイト列を大量に含む学習データ）
#: でも配列が際限なく増え続けないよう、学習開始前に見積もった上限とは別に、
#: チャンク処理のたびに実測値で打ち切る（1 エントリあたり int64 配列 2 本
#: （結合キー・出現件数）で 16 bytes と見積もり、本上限でも 1 GiB 未満に
#: 収まる）。
MAX_C1_VOCAB_CANDIDATES = 5_000_000

#: 疎特徴量（列インデックス・値の対）を文書ごとに固定幅へ詰め物する際の、
#: 全文書分の要素総数（`examples 件数 × 詰め物後の疎行の幅`）の上限。
#: `check_total_tokens` と同様に、確保前の見積もりで検査する（P0-1 の考え方の
#: 準用）。
MAX_C1_SPARSE_ELEMENTS = 200_000_000

#: ミニバッチのフォワード（`TfidfLogReg.__call__` の `mx.take` による gather
#: `(B, nnz, K)` とそれに続く要素積）が確保しうる要素数（`batch_size × max_nnz
#: × n_classes`）の上限（セキュリティ監査 P0）。`MAX_C1_SPARSE_ELEMENTS`・
#: `check_model_bytes`・`check_sample_steps`・`check_total_tokens` はいずれも
#: 「学習データ全体」を縛るが、1 ミニバッチが確保する 3 次元テンソルの
#: ピークサイズは別の変数の積（`batch_size`・`max_nnz`・`n_classes`）で決まり、
#: これらすべてを個別に上限内へ収めても積が跳ね上がりうる（例:
#: batch_size=4096・max_nnz=4096*7=28672・n_classes=16 だと
#: 4096*28672*16 ≈ 1.88e9 要素 ≈ float32 で 7.5 GiB。順伝播の gather 結果と
#: 逆伝播用の勾配バッファで少なくとも 2 倍の同時確保が起きうる）。学習ループ
#: 開始前（1 バッチも確保する前）にこの上限で fail-closed に拒否する
#: （`limit_exceeded`・exit 20。素の MLX 確保失敗による exit 70・OOM kill を防ぐ）。
#: 既定値は float32 換算で 1 要素あたり概算 8 bytes（順伝播+逆伝播の 2 倍見積もり）
#: として `MAX_TRAIN_RSS_BYTES`（他の kind の既定 8 GiB）の一部（ここでは目安として
#: 1.5 GiB 程度）に収まる水準。
MAX_C1_BATCH_ELEMENTS = 200_000_000

#: `_build_vocabulary` が 1 チャンクあたりに生成する n-gram 窓要素数の目標上限
#: （セキュリティ監査 P2-1）。実際のチャンク件数（文書数）はこの値を
#: 「1 文書あたりの窓数の上限」（`ids_arr` の実際の列幅 × n の種類数）で
#: 割って動的に決める。値が小さいほど 1 チャンクの一時配列のピークメモリは
#: 下がるが、チャンク数（Python ループの反復回数）は増える。既定値は
#: int64（8 bytes/要素）換算で 1 チャンクあたり概算 32 MiB 程度に収まる水準。
MAX_C1_VOCAB_CHUNK_WINDOW_ELEMENTS = 4_000_000

# --------------------------------------------------------------------------
# kind="autoregressive" のアーキテクチャ・ハイパーパラメータ上限
# （REQ-19b・TASK-19b.1-1・#79）。C1・C3 セクションと同じ考え方（拡張点を
# 閉じるため、種類固有の上限もここへ集約する）で追加する。
#
# **状態: オーナー未確認（暫定値）**。C1・C3 セクションの各定数は Issue #11
# でオーナー確認済みだが、本セクションの値は本 Issue（#79）の実装時に
# 一次的に設定した仮置きであり、オーナー確認は未実施（`AGENTS.md`
# 「ユーザー承認フロー」の資源上限緩和には該当しない新規追加だが、値の
# 妥当性そのものは未検証）。C1/C3 の既存上限（`MAX_C1_EPOCHS`=1000 等）と
# 桁を揃えた仮の値であり、実運用データでの計測後に見直す想定。
# 根拠: 仮置き。証拠種別: 仮置き。状態: オーナー未確認。
# --------------------------------------------------------------------------

#: decoder のレイヤー数の許容上限。既定値（`DEFAULT_CONFIG["layers"]=2`）の
#: 16 倍を仮の上限とする。
MAX_AR_LAYERS = 32

#: 埋め込み・隠れ層次元数の許容上限。
MAX_AR_DIMS = 1024

#: multi-head attention のヘッド数の許容上限。`dims % heads == 0` を別途検証する。
MAX_AR_HEADS = 64

MAX_AR_EPOCHS = 1000
MAX_AR_BATCH_SIZE = 4096
MAX_AR_LR = 10.0
MAX_AR_WEIGHT_DECAY = 1.0

#: 学習率 warmup のステップ数の許容上限。
MAX_AR_WARMUP_STEPS = 100_000

#: 学習 1 ステップで decoder attention が保持しうる要素数の上限
#: （`batch_size × heads × L^2 × layers × _AR_TRAIN_ATTN_RETAINED_TENSORS`。
#: `L` は 1 行の全長 = `max_bytes + 1 + max_label_len + 1`。`_AR_TRAIN_
#: ATTN_RETAINED_TENSORS`＝2 は `scores`・`softmax` 出力の 2 テンソルが
#: 逆伝播用に残ることの見積もり。`kinds/autoregressive.py::
#: _AR_TRAIN_ATTN_RETAINED_TENSORS` docstring 参照）の上限
#: （`MAX_C1_BATCH_ELEMENTS` と同じ考え方。セキュリティ監査 P0 相当）。
#: 学習ループ開始前（1 バッチも確保する前）にこの上限で fail-closed に
#: 拒否する（`limit_exceeded`・exit 20）。
#:
#: `layers` を乗じる理由: `ByteDecoder` は `layers` 個の `DecoderLayer` を
#: 直列適用するが、MLX の自動微分は逆伝播のため各層のフォワード時の
#: 中間テンソルを学習ステップ内で同時に保持しうる。旧式（`layers` を
#: 含まない `batch_size × heads × L^2`）は `layers=32`・`heads=dims=64`・
#: `batch_size=1`・`max_bytes≈1700` のような設定を通過させてしまい、
#: attention テンソルの保持だけで `MAX_TRAIN_RSS_BYTES`（8 GiB。ar は qwen2_lora ではない）を超える
#: 実例があった（Codex P0 指摘。`kinds/autoregressive.py::
#: AutoregressiveKind.train` 参照。REQ-39）。値そのもの（200,000,000）は
#: 変更せず、見積もり式のみを是正した。
MAX_AR_ATTENTION_ELEMENTS = 200_000_000

#: 推論 1 件（バッチ N=1）あたりで ONNX グラフが確保しうる、選択肢領域の
#: 対数確率抽出用テンソル（`choice_logp`・`choice_onehot`・`masked_vocab`。
#: いずれも `[K, M, VOCAB_SIZE]` 形状。`kinds/autoregressive.py::_export_ar_onnx`
#: 参照）の要素数上限（`K × M × VOCAB_SIZE`）。書き出し前（グラフ構築前）に
#: この上限で fail-closed に拒否する（`limit_exceeded`・exit 20）。
#:
#: バッチ件数 N 分の上限は、書き出し時に `MAX_AR_INFER_BATCH_N` との
#: 組み合わせで `n_max = min(MAX_AR_INFER_BATCH_N, 本定数 // (本定数の
#: N=1 相当値))` として算出し、ONNX グラフ内へ埋め込んだ固定長テーブルの
#: `Gather`（`_export_ar_onnx` の `n_guard_table` 参照）で fail-closed に
#: 検査する（推論時の実際の N がこの `n_max` を超えると Gather が範囲外
#: 参照で失敗する。オーナー判断 2026-09-28。PR #222 レビュー指摘を受けて
#: グラフ内で完結させる方針に変更。以前は推論ランタイム・ガード層側の
#: 将来対応としていたが、ガード層は未実装のため空隙が残っていた）。
#: ガード層（REQ-39・`crates/guard`）でも、同じ条件を `invalid_input`
#: として拒否すべき（グラフ内の失敗は `runtime_error`/exit 70 にしかならず、
#: 機械可読な入力エラーにはならないため）。現状、1 回の ONNX グラフ実行に渡す N の上限
#: （`n_max`。`MAX_AR_EXPORT_ATTENTION_ELEMENTS` からの上限との最小値。
#: 下の `MAX_AR_INFER_BATCH_N` を参照）はグラフ内でだけ強制し、ガード層でこの N を検査して
#: `invalid_input` を返す処理は未実装。Rust のバッチ推論 API が受け付ける入力件数の上限
#: （`MAX_INFER_BATCH_LEN`）とは別の上限である。
MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS = 200_000_000

#: decoder の attention が確保しうる要素数（`N × K × heads × layers × L^2`。
#: `L = T + 1 + M`）の上限（`kinds/autoregressive.py::
#: _ar_export_attention_elements` 参照。PR #222 レビュー指摘。REQ-39）。
#: 書き出す ONNX グラフは `ids: INT64 ["N","T"]` の `N`・`T` を動的軸として
#: 受け取るため、いずれも書き出し時点では未確定である。
#:
#: `_export_ar_onnx` が組み込む `Slice(ids, 0, max_bytes, axis=1)`
#: （`kinds/autoregressive.py` モジュール docstring 6 番）により、グラフ内で
#: 実際に計算へ使われる `T` は、PAD の有無に関わらず学習時の `max_bytes` が
#: 厳密な上限になる（以前は密な入力かつ PAD なしという限定的な近似
#: だったが、Slice の導入でこの限定が外れた。PR #222 レビュー指摘）。
#: 書き出し時点（`_check_ar_export_resources`）では `N=1`・`T=max_bytes`
#: の 1 ケースを検査する。`N > 1` 分の上限は、`MAX_AR_EXPORT_CHOICE_
#: LOGPROB_ELEMENTS` の docstring に記した `n_max` の算出式（本定数の
#: N=1 相当値も分母に使う）を通じて、ONNX グラフ内へ埋め込んだ固定長
#: テーブルの `Gather` で fail-closed に検査する（オーナー判断
#: 2026-09-28。PR #222 レビュー指摘）。
MAX_AR_EXPORT_ATTENTION_ELEMENTS = 200_000_000

#: 推論バッチ件数 `N` の書き出し時ハードシーリング（モデル構成に依らない
#: 固定上限。REQ-39。オーナー判断 2026-09-28・PR #222 レビュー指摘への対応）。
#: `_export_ar_onnx` は、この値と `MAX_AR_EXPORT_ATTENTION_ELEMENTS`・
#: `MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS`（いずれも N=1 相当の見積もりから
#: 逆算した N の上限）の最小値を「このモデル固有の n_max」として ONNX
#: グラフへ埋め込む（`n_max + 1` 要素の定数テーブルを実際の N で `Gather`
#: し、範囲外なら fail-closed に失敗する）。
#:
#: **状態: オーナー未確認（暫定値）**。本ファイル冒頭の共通形式に厳密には
#: 従わない一時的な値で、`MAX_C1_BATCH_SIZE`・`MAX_C3_BATCH_SIZE`・
#: `MAX_AR_BATCH_SIZE`（いずれも学習側のミニバッチサイズ上限。4096）と
#: 桁を揃えた仮の値。根拠: 仮置き（学習側のバッチサイズ上限からの類推で、
#: 推論バッチの実運用規模を計測した結果ではない）。証拠種別: 仮置き。
#: 用途が異なる（学習ミニバッチ vs 推論バッチ）ため、実運用データでの
#: 計測後に見直す想定。テーブルの初期化子サイズがこの値に比例するため、
#: 際限なく大きくしないこと（書き出し時のメモリにも影響する）。
MAX_AR_INFER_BATCH_N = 4096

#: `predict_records`（#80 の学習ワーカー内確認用推論経路。PoC-24 `predict`
#: 相当）が 1 回の呼び出しで受け付ける行数（`rows`）の上限（REQ-39。Codex
#: レビュー指摘 P0。PR #234）。`predict_records` は `chunk_size` ごとに
#: `_score_choices_mlx` を呼ぶため 1 チャンクあたりの計算量は
#: `MAX_AR_BATCH_SIZE` で抑えられるが、`rows`（呼び出し元がまとめて渡す
#: 全入力）自体の件数には別途上限が無く、`rows = list(rows)` での一括
#: リスト化は件数に比例してメモリを消費する。`predict_records` はチャンク
#: ごとに予測レコードを `yield` する設計（全件を `list[dict]` へ蓄積しない。
#: Codex レビュー指摘 P0・PR #234）に変更済みだが、`rows` 自体の一括
#: リスト化は残るため、本定数による件数上限は引き続き必要（`chunk_size` は
#: モデル計算の単位を制限するだけで、この一括リスト化側の RSS 上限は
#: 保証しない。security.md「ガード層: 資源の上限」）。
#:
#: **状態: オーナー未確認（暫定値）**。`MAX_AR_INFER_BATCH_N`（推論バッチ
#: 件数の書き出し時上限。4096）の 1000 倍を仮の上限とする。根拠: 仮置き
#: （呼び出し元は現状 CLI の `infer --input-file`〔TASK-33.1。現状未配線〕
#: 想定で、実運用の呼び出し規模を計測した結果ではない）。証拠種別: 仮置き。
#: 呼び出し元が確定し実運用規模が判明した時点で見直す想定。
MAX_AR_PREDICT_ROWS = 4_096_000

# --------------------------------------------------------------------------
# qwen2_lora（ベースモデルの読み込み。`qwen2_model.load_base_model`。REQ-41・TASK-41.5-2・#425）
# --------------------------------------------------------------------------

#: ベースモデルの重みファイル 1 つのサイズ上限（5 GiB）。
#: 学習側（ベースモデルの読み込み）だけの上限で、パッケージ側の shard 上限（Rust ガード層
#: `split_files::MAX_SHARD_FILE_BYTES`・`qwen2_onnx.SHARD_MAX_BYTES`・推論で使う 2 GiB）とは別。
#: 根拠: 1.5B の model.safetensors は 3.09 GB、7B の各ファイルは 3.6〜3.9 GB（HF の分割既定は 5 GB、
#: Qwen の重みは最大 3.95 GB）で 2 GiB を超える。7B の埋め込み・lm_head は 1 テンソルで
#: 1,089,994,752 B あり 1 GiB 未満に分割できない。証拠種別: 実ファイルの大きさ（1.5B 実測）。
#: 上限緩和はオーナー判断 2026-10-27（上限の見直しを一任）・#665。
MAX_BASE_MODEL_FILE_BYTES = 5 << 30

#: ベースモデルの重みファイルの合計サイズ上限（20 GiB）。7B bf16 15,231 MB の約 1.4 倍。
#: Rust ガード層 `MAX_PACKAGE_TOTAL_BYTES`（20 GiB）と同値。オーナー判断 2026-10-25・#654。
#: 証拠種別: 推定。
MAX_BASE_MODEL_TOTAL_BYTES = 20 << 30

#: ベースモデルの重みファイルの件数上限。根拠: Rust ガード層 `MAX_SPLIT_FILES`（#580）と同値。
#: 証拠種別: 準用。状態: 同上（確認未了）。
MAX_BASE_MODEL_WEIGHT_FILES = 256

#: `config.json` のサイズ上限（64 KiB）。根拠: PoC-26 の値（実物の config は 1 KiB 未満）。
#: 証拠種別: 仮置き。状態: オーナー未確認。
MAX_BASE_MODEL_CONFIG_BYTES = 64 * 1024

#: `tokenizer.json` のサイズ上限（16 MiB）。根拠: Rust 推論ランタイム `MAX_TOKENIZER_JSON_BYTES`
#: と同値（実物の Qwen2.5 は約 7 MiB）。証拠種別: 準用。状態: 同上（確認未了）。
MAX_TOKENIZER_JSON_BYTES = 16 * 1024 * 1024

# --------------------------------------------------------------------------
# qwen2_lora（LoRA の追加学習。`kinds/qwen2_lora.py`。REQ-41・TASK-41.5-3・#426）
# --------------------------------------------------------------------------
# 以下はすべて PoC-26 の値（`tools/poc26/` の `common.py`・`cli.py`・`train.py` 等）の準用。
# 証拠種別: 仮置き。状態: オーナー確認未了。

#: LoRA の rank の上限。
MAX_LORA_RANK = 256

#: LoRA の scale の上限（mlx-lm の既定 20 の十分上）。
MAX_LORA_SCALE = 1000.0

#: 学習ステップ数の上限。
MAX_LORA_ITERS = 100_000

#: ミニバッチ件数の上限。
MAX_LORA_BATCH_SIZE = 64

#: 学習列の長さ（token 数）の下限と上限。超過した列は切り詰めずに `limit_exceeded` で止める。
MIN_LORA_SEQ_LENGTH = 8
MAX_LORA_SEQ_LENGTH = 4096

#: 学習率の上限。
MAX_LORA_LR = 1.0

#: 損失位置の float32 logits の要素数（batch_size x max_seq_length x vocab）の上限。
#: backward は forward の約 3 倍を保持しうると見て、5e8 要素（float32 で 2 GB、x3 = 6 GB <
#: RSS 上限 8 GiB）に抑える。係数 3 は保守的な見積もりで実測ではない（推定）。
MAX_LOSS_LOGITS_ELEMENTS = 500_000_000
