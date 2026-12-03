"""kind="autoregressive"（バイト単位の小型自己回帰 decoder。REQ-19b・TASK-19b.1-1）。

PoC-24（`docs/spec/03-poc/model-kind-selector/scripts/kinds/autoregressive_kind.py`）の移植。対応づ
け (b) は各選択肢の表記＋EOS の条件付き対数尤度（長さ正規化なし）の softmax を事後確率とする（事前登
録: PoC-24 `preregistration.md` 3 節）。PoC-24 から意図的に変えた点:

1. train データのみで学習し固定エポック数で終える（`kinds/c3.py` の docstring 1 番と同じ理由）。
2. 対応づけ (b) を ONNX グラフ内に組み込み、C1・C3 と同じ入出力契約を守る（`_export_ar_onnx`）。
3. 詰め物が途中に混ざっても単独推論とバッチ推論が一致する（REQ-28）よう、MLX・ONNX とも (a) key 側の
   詰め物マスクを causal マスクへ加算（対角は常に許可）し、(b) 位置 id を `CumSum(full_ids > 0) - 1`
   で作る（`_build_additive_mask`・`_positions`。PoC-16 が C3 で検出した不一致と同根）。
4. 選択肢ブロックを固定幅 `M = max_label_len + 1` にし、decoder を 1 回だけ実行する。
5. 選択肢は NFKC 正規化せず生の UTF-8 バイト+1 でエンコードする（`_encode_choices`）。
6. `ids` の T 軸をグラフ内で `max_bytes` へ Slice する（REQ-39。`_check_ar_export_resources`）。
   `ids` の値域と `N` の上限もグラフ内で fail-closed に検査する（オーナー判断 2026-09-28）。失敗は
   `runtime_error`（exit 70）にしかならず、ガード層（未実装）も `invalid_input` として拒否すべき。

**スタブ（TASK-19b.2）**: 自由生成は無く、判定不能の型区別（`Unmapped(NO_CHOICE_MATCH)`）・解決の
集約（`resolve_generated_output`）・防御的な契約検査・件数集計だけを実装し、不一致の検出は未実装
（REQ-19b）。PoC-24 に失敗の実例は無く「未検証」。確認は合成データ（証拠種別: テストハーネス）。
予測レコードの組み立て（`predict_records`）は TASK-19b.1-2。
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import IO, Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .. import budget as budget_mod
from ..contract import TrainExample, TrainRequest
from ..encoding import encode_bytes
from ..errors import WorkerError, truncate_list_for_message
from ..exitcode import ExitCode
from ..limits import (
    MAX_AR_ATTENTION_ELEMENTS,
    MAX_AR_BATCH_SIZE,
    MAX_AR_DIMS,
    MAX_AR_EPOCHS,
    MAX_AR_EXPORT_ATTENTION_ELEMENTS,
    MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS,
    MAX_AR_HEADS,
    MAX_AR_INFER_BATCH_N,
    MAX_AR_LAYERS,
    MAX_AR_LR,
    MAX_AR_PREDICT_ROWS,
    MAX_AR_WARMUP_STEPS,
    MAX_AR_WEIGHT_DECAY,
    MAX_TRAIN_LINE_BYTES,
    MAX_TRAIN_RSS_BYTES,
    MAX_TRAIN_WALL_SECONDS,
)

KIND = "autoregressive"
KIND_VERSION = 1

#: 特殊トークン（PoC-24 と同じ値）。`encoding.encode_bytes` が使う「バイト値+1」
#: の語彙（1..256）に、選択肢との区切り（SEP）・終端（EOS）を追加する。
#: PAD=0 は `encoding.encode_bytes` の詰め物規約と共通（空入力は `[0]` になる。
#: クラス docstring 3 番参照）。
PAD, SEP, EOS = 0, 257, 258
VOCAB_SIZE = 259

#: 推論入力 `ids`（外部入力。ONNX グラフの `ids` テンソル）として許可する
#: 値の上限（`encoding.encode_bytes` が返す「バイト値+1」語彙 1..256 と
#: PAD=0 を合わせた `[0, MAX_INPUT_ID]`）。SEP（257）・EOS（258）はグラフが
#: 選択肢展開の際に内部で挿入する特殊トークンであり、外部入力として
#: 渡されてよい値ではない（`_export_ar_onnx` の `ids` 値域ガード参照。REQ-39）。
MAX_INPUT_ID = SEP - 1

#: 詰め物位置をマスクする際に加える負の大きな値（`kinds/c3.py::_MASK_NEG_VALUE`
#: と同じ考え方）。MLX 側フォワード（`_build_additive_mask`）と ONNX 側グラフ
#: （`_export_ar_onnx`）の両方がこの 1 箇所を参照する。
_MASK_NEG_VALUE = -1e9

#: `build_prediction_record` が受け付ける予測レコードの `id`（入力の識別子。
#: 入力本文そのものは入れない。security.md）のバイト長上限（REQ-39）。
#: `crates/core/src/judgment.rs::MAX_INPUT_ID_BYTES` と同じ値を使う（Rust 側
#: の `infer` 工程〔TASK-33.1。現状未配線〕が受理する `id` の上限と揃え、
#: 学習ワーカー側で先に拒否できるようにする）。
MAX_PREDICTION_ID_BYTES = 1024

#: `DecoderLayer._attn` が 1 層あたりに保持する `[..., L, L]` 形状のテンソル数
#: （`scores`＝`softmax` 適用前のスケール済みスコア、`attn`＝`softmax` の出力
#: 確率）。MLX の自動微分は逆伝播で `softmax` の勾配計算に出力（`attn`）を、
#: `*scale + mask` の勾配計算に入力（`scores`）を、それぞれ必要とするため、
#: 学習時はこの 2 テンソルが同時にメモリ上に残り得る（`AutoregressiveKind.train` の
#: 資源上限検査 `attn_elements` 参照。REQ-39）。
#: `ctx`（`attn @ v`）は `[..., L, head_dim]` で `head_dim ≤ L` の典型的な
#: 設定では `L^2` より小さいため、保守的な見積もりとして数えない。
_AR_TRAIN_ATTN_RETAINED_TENSORS = 2

#: 既定ハイパーパラメータ（モジュール docstring 1 番）。PoC-24 の S サイズ・学習設定を踏襲し、固定
#: エポック（`epochs=40`）で最後まで学習する。早期終了・最良エポック復元・grid 探索・
#: `--config-from` は持ち込まない。
DEFAULT_CONFIG: dict[str, Any] = {
    "layers": 2,
    "dims": 128,
    "heads": 4,
    "dropout": 0.1,
    "lr": 5e-4,
    "warmup_steps": 100,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "epochs": 40,
}

_CONFIG_FIELDS = set(DEFAULT_CONFIG)


def _validate_config(cfg: dict[str, Any]) -> None:
    """`request.config` によるハイパーパラメータ上書きを検証する（`kinds/c3.py::
    _validate_config` と同じ考え方。TASK-19.1 の入口）。
    """
    unknown = set(cfg) - _CONFIG_FIELDS
    if unknown:
        raise WorkerError(
            "invalid_config",
            f"unknown config fields: {truncate_list_for_message(sorted(unknown))}",
            ExitCode.INVALID_INPUT,
        )

    def _bounded_int(name: str, lower: int, upper: int) -> None:
        v = cfg[name]
        if not isinstance(v, int) or isinstance(v, bool) or not (lower <= v <= upper):
            raise WorkerError(
                "invalid_config",
                f"config.{name} must be an integer in [{lower}, {upper}]",
                ExitCode.INVALID_INPUT,
            )

    _bounded_int("layers", 1, MAX_AR_LAYERS)
    _bounded_int("dims", 1, MAX_AR_DIMS)
    _bounded_int("heads", 1, MAX_AR_HEADS)
    _bounded_int("epochs", 1, MAX_AR_EPOCHS)
    _bounded_int("batch_size", 1, MAX_AR_BATCH_SIZE)
    _bounded_int("warmup_steps", 1, MAX_AR_WARMUP_STEPS)

    if cfg["dims"] % cfg["heads"] != 0:
        raise WorkerError(
            "invalid_config",
            "config.dims must be divisible by config.heads",
            ExitCode.INVALID_INPUT,
        )

    def _finite_number(
        name: str, lo: float, hi: float, *, lo_inclusive: bool, hi_inclusive: bool
    ) -> None:
        v = cfg[name]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise WorkerError(
                "invalid_config", f"config.{name} must be a finite number", ExitCode.INVALID_INPUT
            )
        lo_ok = (lo <= v) if lo_inclusive else (lo < v)
        hi_ok = (v <= hi) if hi_inclusive else (v < hi)
        if not (lo_ok and hi_ok):
            lo_b, hi_b = ("[" if lo_inclusive else "("), ("]" if hi_inclusive else ")")
            raise WorkerError(
                "invalid_config",
                f"config.{name} must be in {lo_b}{lo}, {hi}{hi_b}",
                ExitCode.INVALID_INPUT,
            )

    _finite_number("lr", 0.0, MAX_AR_LR, lo_inclusive=False, hi_inclusive=True)
    _finite_number("weight_decay", 0.0, MAX_AR_WEIGHT_DECAY, lo_inclusive=True, hi_inclusive=True)
    _finite_number("dropout", 0.0, 1.0, lo_inclusive=True, hi_inclusive=False)


def _is_finite_loss(value: float) -> bool:
    """学習ループの発散検出（`math.isfinite` を切り出した薄いラッパー）。

    `_validate_config` も同じ `math.isfinite` を使うため、テストで発散だけを
    模擬したい場合にモジュールレベルの `math.isfinite` をそのまま monkeypatch
    すると config 検証まで巻き込んでしまう。学習ループのこの 1 箇所だけを
    差し替えられるよう独立した関数にしてある（`tests/test_ar_train.py::
    test_ar_train_diverges_is_reported_as_pending` 参照）。
    """
    return math.isfinite(value)


def _reject_duplicate_choice_encoding(label_order: list[str], ids_list: list[list[int]]) -> None:
    """`label_order[i]` の各エンコード結果に重複があれば拒否する（防御的検査。
    `_encode_choices` docstring 参照）。UTF-8 エンコードは相異なる文字列に対して
    単射なので実際には起こり得ないが、対応づけ (b) の正しさが選択肢ごとの
    系列の一意性に依存するため、独立した純粋関数として切り出し fail-closed に
    検証する（`label` の値そのものはエラーメッセージへ含めない。security.md。
    添字だけを報告する）。
    """
    seen: set[tuple[int, ...]] = set()
    for i, ids in enumerate(ids_list):
        key = tuple(ids)
        if key in seen:
            raise WorkerError(
                "invalid_config",
                f"label_order[{i}] encodes to the same byte sequence as another label",
                ExitCode.INVALID_INPUT,
            )
        seen.add(key)


def _encode_choices(label_order: list[str]) -> dict[str, list[int]]:
    """選択肢（label）を生の UTF-8 バイト+1 へエンコードする（クラス docstring 5 番）。

    `contract.py::_validate_label_order` が非空・256 バイト以下・重複無しを
    検証済みだが、エンコード後の系列が偶然一致した場合に備え、ここでも
    `_reject_duplicate_choice_encoding` で防御的に衝突を検出する。
    """
    ids_list = [[b + 1 for b in label.encode("utf-8")] for label in label_order]
    _reject_duplicate_choice_encoding(label_order, ids_list)
    return dict(zip(label_order, ids_list, strict=True))


def _ar_param_count(layers: int, dims: int, heads: int, max_len: int) -> int:
    """`ByteDecoder(layers, dims, heads, dropout, max_len)` のパラメータ総数を、
    モデルを実際に構築せずに解析的に求める（`kinds/c3.py::_c3_param_count` と
    同じ考え方。サイズ超過のモデルを構築する前に拒否するため）。

    内訳: `embed`（`VOCAB_SIZE × dims`）・`pos`（`max_len × dims`）・
    各 `DecoderLayer`（`ln1`・`ln2` 各 `2*dims`、`wq`/`wk`/`wv`/`wo` 各
    `dims*dims+dims`、`ff1`（`dims*(4*dims)+4*dims`）、`ff2`
    （`(4*dims)*dims+dims`）。1 層あたり `12*dims^2 + 13*dims`）・最終 `ln`
    （`2*dims`）・`out`（`dims*VOCAB_SIZE+VOCAB_SIZE`）。`heads`・`dropout` は
    パラメータを持たない。
    """
    embed_params = VOCAB_SIZE * dims
    pos_params = max_len * dims
    layer_params = 12 * dims * dims + 13 * dims
    final_ln_params = 2 * dims
    out_params = dims * VOCAB_SIZE + VOCAB_SIZE
    return embed_params + pos_params + layers * layer_params + final_ln_params + out_params


def _build_additive_mask(full_ids: mx.array) -> mx.array:
    """causal self-attention 用の加算マスク（`[B, 1, L, L]`）を作る。

    クラス docstring 3 番 (a) の不変条件（key 側の詰め物マスクと causal マスクを
    足し合わせるが、対角成分は詰め物であっても常に許可する）を実装する。
    対角成分を強制的に許可しない場合、詰め物だけで構成される query 行
    （例: `encode_bytes("") == [0]` の行の位置 0）が全て `-inf` になり softmax が
    NaN になる（その NaN は key としてこの位置を参照する後続の全ての行へ
    伝播し、REQ-28 の一致契約を壊す）。対角成分は自分自身の hidden state にしか
    影響せず、詰め物位置の出力自体は決して gather されない（`_score_choices_mlx`・
    `_export_ar_onnx` のいずれも選択肢領域の位置だけを読む）ため、常に許可しても
    対応づけ (b) の結果は変わらない。

    ONNX 側グラフ（`_export_ar_onnx`）もまったく同じ式（causal 比較 →
    詰め物ペナルティの加算 → 対角成分を `(1 - diag)` で強制的にゼロへ戻す）を
    実装する（opset 13 に `Trilu`/`EyeLike` を使わず `Range`/`Greater`/`Equal` で
    組む必要があるため、比較演算だけで完結するこの式にしてある）。
    """
    length = full_ids.shape[1]
    idx = mx.arange(length)
    row = idx[:, None]
    col = idx[None, :]
    causal_f = (col > row).astype(mx.float32) * _MASK_NEG_VALUE  # [L, L]
    valid_key = (full_ids > 0).astype(mx.float32)  # [B, L]
    pad_pen = (1.0 - valid_key) * _MASK_NEG_VALUE  # [B, L]
    base = causal_f[None, :, :] + pad_pen[:, None, :]  # [B, L, L]
    diag_f = (row == col).astype(mx.float32)  # [L, L]
    final = base * (1.0 - diag_f[None, :, :])  # [B, L, L]
    return final[:, None, :, :]  # [B, 1, L, L]（heads 次元へブロードキャスト）


def _positions(full_ids: mx.array) -> mx.array:
    """位置 id を `CumSum(full_ids > 0) - 1`（0 未満は 0 へ clamp）で求める
    （クラス docstring 3 番 (b)）。実トークンは詰め物の位置に関係なく連続した
    位置を受け取る。
    """
    valid = (full_ids > 0).astype(mx.int32)
    pos = mx.cumsum(valid, axis=1) - 1
    return mx.maximum(pos, 0)


class DecoderLayer(nn.Module):
    """pre-LN の decoder 層（causal self-attention のみ。cross-attention なし）。

    `nn.MultiHeadAttention` を使わず、q/k/v/o の `nn.Linear` と明示的な
    attention 計算で実装する（ONNX への写像を 1 対 1 にするため。`_export_ar_onnx` の
    docstring 参照）。bias 有り・スケール `1/sqrt(head_dim)` は ONNX 側と揃える。
    """

    def __init__(self, dims: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dims // heads
        self.ln1 = nn.LayerNorm(dims)
        self.wq = nn.Linear(dims, dims)
        self.wk = nn.Linear(dims, dims)
        self.wv = nn.Linear(dims, dims)
        self.wo = nn.Linear(dims, dims)
        self.ln2 = nn.LayerNorm(dims)
        self.ff1 = nn.Linear(dims, dims * 4)
        self.ff2 = nn.Linear(dims * 4, dims)
        self.drop = nn.Dropout(dropout)

    def _attn(self, h: mx.array, mask: mx.array) -> mx.array:
        b, length, dims = h.shape
        q = self.wq(h).reshape(b, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.wk(h).reshape(b, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.wv(h).reshape(b, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(0, 1, 3, 2)) * scale + mask
        attn = mx.softmax(scores, axis=-1)
        ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(b, length, dims)
        return self.wo(ctx)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        h = self.ln1(x)
        x = x + self.drop(self._attn(h, mask))
        h = self.ln2(x)
        return x + self.drop(self.ff2(nn.gelu(self.ff1(h))))


class ByteDecoder(nn.Module):
    """バイト単位の小型自己回帰 decoder（PoC-24 `ByteDecoder` の移植。マスク付き
    causal self-attention。クラス docstring 3 番の詰め物耐性を持つ）。
    """

    def __init__(self, layers: int, dims: int, heads: int, dropout: float, max_len: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, dims)
        self.pos = nn.Embedding(max_len, dims)
        self.layers = [DecoderLayer(dims, heads, dropout) for _ in range(layers)]
        self.ln = nn.LayerNorm(dims)
        self.out = nn.Linear(dims, VOCAB_SIZE)

    def __call__(self, full_ids: mx.array) -> mx.array:
        mask = _build_additive_mask(full_ids)
        pos_idx = _positions(full_ids)
        h = self.embed(full_ids) + self.pos(pos_idx)
        for layer in self.layers:
            h = layer(h, mask)
        h = self.ln(h)
        return self.out(h)


def _build_choice_block(choice_id_list: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """選択肢の一覧を固定幅 `[K, M]` の `choice_tokens`（各行 = バイト+1 → EOS →
    PAD）と、その有効性マスク `[K, M]`（`choice_tokens != PAD`）へ変換する
    （§2.3。`M = max_label_len + 1`）。
    """
    k = len(choice_id_list)
    m = max((len(c) for c in choice_id_list), default=0) + 1
    tokens = np.zeros((k, m), dtype=np.int64)
    for i, c in enumerate(choice_id_list):
        tokens[i, : len(c)] = c
        tokens[i, len(c)] = EOS
    valid = (tokens != PAD).astype(np.float64)
    return tokens, valid


def _score_choices_mlx(
    model: ByteDecoder, ids_batch: list[list[int]], choice_id_list: list[list[int]]
) -> np.ndarray:
    """対応づけ (b) の MLX 実装（モジュール docstring 2 番）。

    - 入力: `ids_batch`（N 件。`encode_bytes` が返す、詰め物を含まない可変長のトークン列）と
      `choice_id_list`（K 件。`_encode_choices` が返す、EOS・PAD を含まない可変長のトークン列）
    - 戻り値: `[N, K]` の条件付き対数尤度合計（choice+EOS の合計。長さ正規化なし）。
      predicted_label・scores への変換は呼び出し側（`map_scores_to_choice`・
      `build_prediction_record`）の責務で、`predict_records`（TASK-19b.1-2）と `test_ar_train.py` の
      golden テスト・簡易正解率確認が直接の呼び出し元
    - 資源上限（REQ-39）: `full`（`[N*K, length]`）・decoder の attention
      （`[N*K, heads, length, length]`）を確保する前に、見込み要素数
      （`N × K × heads × layers × L^2`）を `MAX_AR_EXPORT_ATTENTION_ELEMENTS`（書き出し時
      `_check_ar_export_resources` が同じ式で検査する上限の流用）で fail-closed に拒否する。
      `chunk_size` は計算量を抑えるが、`K`・`length` はモデル構成・データに依存するため確保量を抑
      えきれない
    - `logits`・`log_softmax`（`[N*K, length, VOCAB_SIZE]`）は attention とは別に vocab 次元分を確保
      する。書き出し時の `choice_logprob_elements` 検査は `[K, M, VOCAB_SIZE]` しか見ておらず
      （`length` は `M` より広い）及ばないため、`full` を確保する前にこの形状の見積もりを
      `MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS` で fail-closed に拒否する
    """
    model.eval()
    n = len(ids_batch)
    choice_tokens, valid_mask = _build_choice_block(choice_id_list)
    k, m = choice_tokens.shape
    t = max(1, max(len(x) for x in ids_batch))
    length = t + 1 + m

    layers_n = len(model.layers)
    heads = model.layers[0].heads if model.layers else 0
    attn_elements = n * k * heads * layers_n * length * length
    if attn_elements > MAX_AR_EXPORT_ATTENTION_ELEMENTS:
        raise WorkerError(
            "limit_exceeded",
            f"estimated attention elements {attn_elements} exceeds limit"
            f" {MAX_AR_EXPORT_ATTENTION_ELEMENTS} (N x K x heads x layers x length^2)",
            ExitCode.LIMIT_EXCEEDED,
        )

    logprob_elements = n * k * length * VOCAB_SIZE
    if logprob_elements > MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS:
        raise WorkerError(
            "limit_exceeded",
            f"estimated logits/log-softmax elements {logprob_elements} exceeds limit"
            f" {MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS} (N x K x length x vocab_size)",
            ExitCode.LIMIT_EXCEEDED,
        )

    full = np.zeros((n * k, length), dtype=np.int32)
    for row_n, ids in enumerate(ids_batch):
        base = row_n * k
        full[base : base + k, : len(ids)] = ids
        full[base : base + k, t] = SEP
        full[base : base + k, t + 1 : t + 1 + m] = choice_tokens

    logits = model(mx.array(full))
    logp = nn.log_softmax(logits, axis=-1)
    choice_logp = logp[:, t : t + m, :]  # [N*K, M, V]
    target = np.tile(choice_tokens, (n, 1))  # 行順は n*K+k（full の構築と同じ順）
    target_mx = mx.array(target)[..., None]
    gathered = mx.take_along_axis(choice_logp, target_mx, axis=-1)[..., 0]  # [N*K, M]
    valid_tile = mx.array(np.tile(valid_mask, (n, 1)).astype(np.float32))
    summed = (gathered * valid_tile).sum(axis=1)  # [N*K]
    mx.eval(summed)
    return np.array(summed, dtype=np.float64).reshape(n, k)


@dataclass(frozen=True)
class Mapped:
    """対応づけ (b) が選択肢 ID の解決まで成功したことを表す（#80）。

    壊れた値（`choice_id` が `None` になりうる等）を表現できない型にする
    ため、`Unmapped` と分けた 2 型で `ChoiceMapping` を構成する
    （coding-rust.md「判定結果・状態は enum で表し壊れた値を表現できない
    型にする」と同じ考え方を Python 側でも踏襲する）。

    `probs` は `label_order` の宣言順に並べた事後確率
    （`choice_posteriors` の出力をそのまま保持する）。`index` は argmax の
    添字（タイブレークは宣言順。`crates/core/src/judgment.rs` の
    `predicted_choice_id` タイブレーク規則と揃える）。
    """

    choice_id: str
    index: int
    probs: tuple[float, ...]


class UnmappedReason(Enum):
    """対応づけ (b) が失敗した理由（#81。内部値で JSON には出さない）。

    「判定不能」は `NO_CHOICE_MATCH` だけを指す（`crates/eval` の件数不足による
    `BaselineVerdict::Undeterminable`〔REQ-25〕とは別概念）。
    """

    #: 判定不能: 生成出力がどの選択肢 ID にも一致しない（REQ-19b 異常系・TASK-19b.2）。
    NO_CHOICE_MATCH = "no_choice_match"
    #: 対数尤度・事後確率が非有限（数値異常。PoC-24 preregistration 3 節の推論エラー相当）。
    INVALID_SCORE = "invalid_score"


@dataclass(frozen=True)
class Unmapped:
    """対応づけ (b) が選択肢 ID を解決できなかったことを表す（#80・#81）。

    `reason` は内部値（`UnmappedReason`）で、JSON の予測レコードには出さない
    （`build_prediction_record` 参照。どちらの理由でも `status:"error"`）。
    件数は `ChoiceMappingTally` が理由別に数える。壊れた値を作れないよう、
    `UnmappedReason` 以外は `TypeError`（内部の実装バグの fail-closed 検出）。
    """

    reason: UnmappedReason

    def __post_init__(self) -> None:
        if not isinstance(self.reason, UnmappedReason):
            raise TypeError("Unmapped.reason must be an UnmappedReason")


#: 対応づけ (b) の結果を表す型（`map_scores_to_choice` の戻り値）。
ChoiceMapping = Mapped | Unmapped


def choice_posteriors(loglik_row: np.ndarray) -> np.ndarray | None:
    """対応づけ (b) の事後確率（選択肢間の softmax）を求める（#80。PoC-24
    `_predict_one` 相当。`docs/spec/03-poc/model-kind-selector/
    preregistration.md` 3 節の事前登録どおり、長さ正規化を行わない
    `_score_choices_mlx` の出力へそのまま softmax を適用する）。

    `loglik_row` は `_score_choices_mlx` が返す `[N, K]` の 1 行。float64 で
    `x - max` を引いてから `exp` を取り合計で割る、数値的に安定化した
    softmax を計算する。入力が 1 次元・長さ 1 以上・全要素が有限であること
    を事前に検証し、満たさなければ `None` を返す（呼び出し側で
    `Unmapped(UnmappedReason.INVALID_SCORE)` にする。fail-closed）。出力も有限であること
    を再確認し、満たさなければ同様に `None` を返す（`ok` を装わない）。
    """
    if loglik_row.ndim != 1 or loglik_row.shape[0] < 1:
        return None
    row = np.asarray(loglik_row, dtype=np.float64)
    if not np.all(np.isfinite(row)):
        return None
    shifted = row - row.max()
    exp = np.exp(shifted)
    probs = exp / exp.sum()
    if not np.all(np.isfinite(probs)):
        return None
    return probs


def resolve_choice_id(choice_tokens: Sequence[int], label_order: Sequence[str]) -> str | None:
    """選択肢のトークン列（バイト+1。`_encode_choices` と同じ表現）を、
    `label_order` の中からバイト単位で完全一致する選択肢 ID へ解決する
    （#80。受入基準の「完全一致する具体例」を担う純粋関数。前方一致は採らない
    〔PoC-24 の事前登録は対応づけ (b) のみ〕。NFKC 等の正規化・大小文字の同一視も
    しない。モジュール docstring 5 番の「選択肢は NFKC 正規化しない」方針と整合させる）。

    各トークンが `_encode_choices` が使う「バイト値+1」の語彙 `1..256` の
    範囲内であることをまず確認する。PAD（0）・SEP（257）・EOS（258）・
    範囲外の値が 1 つでも混ざっていれば、デコードを試みず `None` を返す
    （例外は送出しない。「復号できない列」を単に「一致無し」として扱う）。
    範囲内であれば `token - 1` へ戻したバイト列を組み立て、`label_order` の
    各要素を UTF-8 エンコードしたバイト列と直接比較する（str へのデコード
    を経由しないため、`choice_tokens` が有効な UTF-8 でなくても例外を出さず
    「一致無し」を返せる）。
    """
    for token in choice_tokens:
        if not (1 <= token <= 256):
            return None
    decoded_bytes = bytes(token - 1 for token in choice_tokens)
    for label in label_order:
        if decoded_bytes == label.encode("utf-8"):
            return label
    return None


def resolve_generated_output(
    choice_tokens: Sequence[int], label_order: Sequence[str]
) -> str | Unmapped:
    """生成出力（トークン列）を選択肢 ID へ解決する唯一の入口（#81・TASK-19b.2）。

    一致すれば ID（`str`）、どの ID にも一致しなければ判定不能
    `Unmapped(UnmappedReason.NO_CHOICE_MATCH)` を返す。例外は送出しない（PAD・SEP・
    EOS・範囲外・不正な UTF-8 はすべて「一致なし」。`resolve_choice_id` の挙動）。
    `map_scores_to_choice` から呼ばれるが、現状渡されるのは選択肢自身のトークン列
    のみで、生成出力の判定としては使われていない（スタブ。防御的な契約検査に限る）。
    自由生成の経路（REQ-19b の拡張。未実装）を足すときは、生成トークン列をこの関数へ
    渡す。
    """
    resolved = resolve_choice_id(choice_tokens, label_order)
    if resolved is None:
        return Unmapped(UnmappedReason.NO_CHOICE_MATCH)
    return resolved


@dataclass
class ChoiceMappingTally:
    """対応づけの結果件数を別枠で数える（#81。件数のみ。id・本文は持たない）。

    学習ジョブの validation 予測（`predict.py`）が stderr へ報告する。正解率などの
    評価ロジックは持たない（評価器は TASK-24.1 に一本化）。
    """

    mapped: int = 0
    no_choice_match: int = 0
    invalid_score: int = 0

    def record(self, mapping: ChoiceMapping) -> None:
        """1 件の対応づけ結果を数える。未知の型は `TypeError`。"""
        if isinstance(mapping, Mapped):
            self.mapped += 1
        elif isinstance(mapping, Unmapped):
            if mapping.reason is UnmappedReason.NO_CHOICE_MATCH:
                self.no_choice_match += 1
            else:
                self.invalid_score += 1
        else:
            raise TypeError("unexpected choice mapping type")

    def to_log_line(self, kind: str = "autoregressive") -> str:
        """stderr 用の英語 1 行（件数のみ）。`kind` は行頭の種類名（`qwen2_lora` も共用）。"""
        return (
            f"{kind} choice mapping: mapped={self.mapped}"
            f" no_choice_match={self.no_choice_match} invalid_score={self.invalid_score}"
        )


def map_scores_to_choice(
    loglik_row: np.ndarray,
    label_order: Sequence[str],
    choice_ids_by_label: dict[str, list[int]],
) -> ChoiceMapping:
    """対応づけ (b) の最終段。`_score_choices_mlx` が返す 1 行の対数尤度合計を、事後確率つきの選択肢
    ID（`Mapped`）または対応づけ不能（`Unmapped`）へ変換する。

    1. `choice_posteriors` で事後確率を求める。非有限・不正な形なら `Unmapped(INVALID_SCORE)`
    2. 出力する `scores`（softmax 後）に対する `argmax` で選ぶ（同点は `label_order` の宣言順で先
       頭。`np.argmax` は最初の添字を返す）。生の対数尤度で取ると、丸めで同値になった僅差の
       `predicted_label` が最大スコアと食い違い、`crates/core/src/judgment.rs::JudgmentResult::new`
       （同点は宣言順・`predicted_choice_id` と最大スコアの一致を要求）に反する
    3. 選んだ選択肢のトークン列を `resolve_generated_output` で解決し、`label_order[idx]` と一致
       するか確認する。
       (b) では理論上必ず一致するが、`_encode_choices` の契約が崩れても `ok` を偽装しないよう、不一
           致は fail-closed
       に `Unmapped(NO_CHOICE_MATCH)` へ倒す（生成出力の不一致検出ではない。REQ-19b の拡張で未実装）

    `len(loglik_row)` と `len(label_order)` の不一致は呼び出し側の実装バグなので、黙って切り詰めず
    `WorkerError`（runtime_error・exit 70）で停止する。
    """
    if len(loglik_row) != len(label_order):
        raise WorkerError(
            "runtime_error",
            f"loglik row length {len(loglik_row)} does not match label_order length"
            f" {len(label_order)}",
            ExitCode.RUNTIME_ERROR,
        )

    probs = choice_posteriors(np.asarray(loglik_row))
    if probs is None:
        return Unmapped(UnmappedReason.INVALID_SCORE)

    # argmax は出力する scores（softmax 後の事後確率）に対して行う（生の対数尤度で決めると、
    # `JudgmentResult::new` の「同点は宣言順」契約に反しうる。docstring 参照）。`np.argmax` は同点
    # のとき最初の添字を返すため、宣言順のタイブレークは追加の分岐なしに満たされる。
    idx = int(np.argmax(probs))
    label = label_order[idx]
    resolved = resolve_generated_output(choice_ids_by_label[label], label_order)
    if isinstance(resolved, Unmapped):
        return resolved
    if resolved != label:
        return Unmapped(UnmappedReason.NO_CHOICE_MATCH)
    return Mapped(choice_id=resolved, index=idx, probs=tuple(float(p) for p in probs))


def build_prediction_record(
    record_id: str, mapping: ChoiceMapping, label_order: Sequence[str]
) -> dict[str, Any]:
    """1 件の予測レコード（`crates/core/src/judgment.rs` の正常系スキーマ
    `{id, status, predicted_label, scores}` に揃え、評価器が採点できる形）を組み立てる。

    - `Mapped`: `status:"ok"`・`scores` は `label_order` の宣言順の `{label: 事後確率}`
      （`judgment.rs` の「キー順は `options` の宣言順」契約。後から並べ替えない）
    - `Unmapped`: 理由（判定不能・非有限スコア）によらず `status:"error"`・`predicted_label: None`・
      `scores` なしで、評価の分母に含める（TASK-19b.2。`crates/data/src/eval_input.rs` が受理する
      値）。`abstain` は保留として分母から外れ判定不能が紛れる（fail-open）ため使わない。独立した
      status 値の追加は Rust 側（`crates/data::eval_input`・`crates/core::JudgmentStatus`）と評価契
      約の変更でオーナー承認事項。理由別の件数は `ChoiceMappingTally` が数える
    - `reason_code` 等、Rust 側スキーマに無いフィールドは追加しない（PoC-24 の `reason_code` は意図
      的に落とす。coding-python.md）
    - 前提: `id` に入力本文を入れない契約（security.md）は呼び出し側（`predict_records`）が守り、
      ここでは型・非空・バイト長（[`MAX_PREDICTION_ID_BYTES`]）だけを検証する
    """
    if not isinstance(record_id, str) or not record_id:
        raise WorkerError(
            "invalid_request", "prediction id must be a non-empty string", ExitCode.INVALID_INPUT
        )
    # UTF-8 のバイト数は文字数（コードポイント数）以上であることを利用し、まず文字数で足切りする
    # （`.encode("utf-8")` は入力全体のバイト列を確保するため、検査より先に呼ぶと巨大な `id` で
    # メモリを無制限に消費しうる。`_guarded_encode_bytes` と同じ順序で予防する。REQ-39）。
    id_char_len = len(record_id)
    if id_char_len > MAX_PREDICTION_ID_BYTES:
        raise WorkerError(
            "invalid_request",
            f"prediction id exceeds {MAX_PREDICTION_ID_BYTES} utf-8 bytes"
            f" ({id_char_len} chars, utf-8 encoding would be at least that many bytes)",
            ExitCode.INVALID_INPUT,
        )
    try:
        id_len = len(record_id.encode("utf-8"))
    except UnicodeEncodeError as exc:
        # `record_id` は呼び出し元（`predict_records`）が `rows` の `id` をそのまま渡す未検証の値
        # で、孤立サロゲートを含みうる（`_guarded_encode_bytes` と同種）。入力本文（`record_id` 自
        # 体）を
        # メッセージへ含めずに拒否する（security.md）。
        raise WorkerError(
            "invalid_request",
            "prediction id is not valid utf-8 (e.g. contains an unpaired surrogate)",
            ExitCode.INVALID_INPUT,
        ) from exc
    if id_len > MAX_PREDICTION_ID_BYTES:
        raise WorkerError(
            "invalid_request",
            f"prediction id exceeds {MAX_PREDICTION_ID_BYTES} utf-8 bytes ({id_len} bytes)",
            ExitCode.INVALID_INPUT,
        )

    if isinstance(mapping, Mapped):
        scores = {label: mapping.probs[i] for i, label in enumerate(label_order)}
        return {
            "id": record_id,
            "status": "ok",
            "predicted_label": mapping.choice_id,
            "scores": scores,
        }
    return {"id": record_id, "status": "error", "predicted_label": None}


def _guarded_encode_bytes(text: str, max_bytes: int) -> list[int]:
    """正規化前の生入力のバイト数を検査してから `encoding.encode_bytes` を呼ぶ（REQ-39）。

    - 上限: `encode_bytes` は NFKC 正規化・UTF-8 化の「後」に `max_bytes` へ切り詰めるため、検査
      なしでは 1 件の巨大な入力で正規化コスト（壁時計・メモリ）が無制限になる。上限は学習データの行
      読み込み（`contract.py`）と同じ `MAX_TRAIN_LINE_BYTES` を流用する（同じ種類の上限を別の値で持
      たない）
    - 順序: `text.encode("utf-8")` は入力全体のバイト列を確保するので、検査の前に呼ぶと上限判定より
      先にメモリを消費しうる。UTF-8 のバイト数は文字数以上であることを使い、まず `len(text)`（O(1)）
      で足切りしてから `encode` を呼び、確保量を高々 `4 * MAX_TRAIN_LINE_BYTES` に抑える
    - エラー: `str` は孤立サロゲート（U+D800-U+DFFF 単体）を保持でき（JSON の `\\ud800` 経由等）、
      `text.encode("utf-8")` と `encode_bytes` の内部呼び出しは `UnicodeEncodeError` を送出しうる。
      捕捉せず `runtime_error`（exit 70）にすると 7 種の終了コード契約（REQ-21）上「利用者の入力が悪
      い」区別が付かないため、入力本文を含めずに `invalid_request`（exit 64）へ倒す（security.md
      「データ本文をエラーメッセージへ転記しない」）
    """
    char_len = len(text)
    if char_len > MAX_TRAIN_LINE_BYTES:
        raise WorkerError(
            "limit_exceeded",
            f"prediction input {char_len} chars exceeds limit {MAX_TRAIN_LINE_BYTES} bytes"
            " (utf-8 encoding would be at least that many bytes)",
            ExitCode.LIMIT_EXCEEDED,
        )
    try:
        raw_len = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise WorkerError(
            "invalid_request",
            "prediction input is not valid utf-8 (e.g. contains an unpaired surrogate)",
            ExitCode.INVALID_INPUT,
        ) from exc
    if raw_len > MAX_TRAIN_LINE_BYTES:
        raise WorkerError(
            "limit_exceeded",
            f"prediction input {raw_len} bytes exceeds limit {MAX_TRAIN_LINE_BYTES} bytes",
            ExitCode.LIMIT_EXCEEDED,
        )
    try:
        return encode_bytes(text, max_bytes)
    except UnicodeEncodeError as exc:
        raise WorkerError(
            "invalid_request",
            "prediction input is not valid utf-8 (e.g. contains an unpaired surrogate)",
            ExitCode.INVALID_INPUT,
        ) from exc


def _default_predict_resource_budget() -> budget_mod.ResourceBudget:
    """`predict_records` が `resource_budget` を省略され、`trained.resource_budget` も無い場合の、最
    後の既定予算を作る（REQ-39）。

    `predict_records` は `trained.resource_budget`（学習ループ全体で使い回したインスタンス。`device`
    はジョブの実際の値）を優先し、それも `None`（`AutoregressiveTrainedModel` をテスト等で直接構築
    した場合）のときだけ本関数を呼ぶ。`rows` は最大 `MAX_AR_PREDICT_ROWS` まで受け付けるため、
    `_score_choices_mlx` のチャンク単位の見積もり検査だけではチャンクを跨いだ全体の壁時計時間・実測
    RSS を制限できない。未指定時も必ず有効な予算で `_predict_records_stream` の
    `resource_budget.check()` が働くよう既定値を生成する。

    値は学習側の既定（`limits.py::MAX_TRAIN_WALL_SECONDS`・`MAX_TRAIN_RSS_BYTES`）の流用（学習・予測
    で別々の既定を持たない）。`device="cpu"` 固定なのは、この経路ではジョブの `device` を知る手掛
    かりが無いため（実運用の `cli.py::run_worker_train` は常に `trained.resource_budget` を持つので
    使われない見込み）。
    """
    return budget_mod.ResourceBudget(
        wall_seconds=float(MAX_TRAIN_WALL_SECONDS),
        rss_bytes=MAX_TRAIN_RSS_BYTES,
        device="cpu",
    )


def _max_safe_predict_chunk_size(*, heads: int, layers: int, k: int, m: int, max_bytes: int) -> int:
    """`_score_choices_mlx` の 2 つの資源上限（REQ-39）を、チャンクの件数 N 側から逆算した安全な上限
    へ変換する。

    既定のチャンクサイズ（`trained.config["batch_size"]`）は学習時のミニバッチサイズの流用だが、学習
    ループは 1 系列＝1 選択肢しか展開しないのに対し、予測は `K` を掛けた `N*K` 系列を 1 回の decoder
    呼び出しへ展開する（`_score_choices_mlx`）。そのため既定の `batch_size`（例: 32）・`layers`
    （2）・`heads`（4）・`max_bytes`（512）でもラベル数が 3 以上だと `_score_choices_mlx` の見積もり
    検査（`MAX_AR_EXPORT_ATTENTION_ELEMENTS`・`MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS`）を超過
    しうる。

    `t`（チャンク内の実際の最大入力長）の最悪値として `max_bytes`（`_export_ar_onnx` 冒頭の `Slice`
    と同じ学習時の上限。モジュール docstring 6 番）を使い、2 つの上限それぞれから逆算した N のうち小
    さい方を採る。**上限の値そのものは変更しない**（資源上限は緩めず、チャンクサイズ側を縮める）。
    """
    length = max_bytes + 1 + m
    denom_attn = max(1, k * heads * layers * length * length)
    denom_logprob = max(1, k * length * VOCAB_SIZE)
    n_attn = MAX_AR_EXPORT_ATTENTION_ELEMENTS // denom_attn
    n_logprob = MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS // denom_logprob
    return max(1, min(n_attn, n_logprob))


def predict_records(
    trained: AutoregressiveTrainedModel,
    rows: Sequence[tuple[str, str]],
    *,
    chunk_size: int | None = None,
    resource_budget: budget_mod.ResourceBudget | None = None,
    tally: ChoiceMappingTally | None = None,
) -> Iterator[dict[str, Any]]:
    """学習ワーカー内で対応づけ (b) を確認するための推論経路（PoC-24 `predict` 相当）。`rows` は
    `(id, input)` の列。

    - 前提: 正解ラベル（gold）は受け取らない（REQ-27）。`id` の重複は検査しない
      （`crates/data::eval_input` の責務）
    - 戻り値: ジェネレータ。チャンクごとに逐次 `yield` し全件を蓄積しない（security.md「ガード層: 資
      源の上限」）。**必ずイテレートすること**（呼ぶだけでは本体は実行されない）
    - 件数上限（`MAX_AR_PREDICT_ROWS`）の検査だけは呼び出し直後に同期的に行う（fail-closed）
    - `chunk_size`（既定 `trained.config["batch_size"]`、上限 `MAX_AR_BATCH_SIZE`）は
      `_max_safe_predict_chunk_size` が逆算した上限へクランプする（予測は選択肢数 `K` 倍に展開するた
      め）
    - 資源検査（REQ-39）: 各チャンクで `resource_budget.check()` を `id_lists` の確保前と
      `_score_choices_mlx` の確保直後・最初の `yield` の前に呼ぶ（遅らせると途中で反復を止められたと
      き検査が行われない）。`None` なら `trained.resource_budget`、無ければ
      `_default_predict_resource_budget`
    - 呼び出し元は将来の CLI `infer --input-file`（TASK-33.1）
    """
    if chunk_size is None:
        chunk_size = int(trained.config.get("batch_size", DEFAULT_CONFIG["batch_size"]))
    chunk_size = max(1, min(int(chunk_size), MAX_AR_BATCH_SIZE))

    choice_id_list = [trained.choice_ids_by_label[label] for label in trained.label_order]

    layers_n = len(trained.model.layers)
    heads = trained.model.layers[0].heads if trained.model.layers else 0
    k = len(choice_id_list)
    safe_chunk_size = _max_safe_predict_chunk_size(
        heads=heads, layers=layers_n, k=k, m=trained.max_label_len + 1, max_bytes=trained.max_bytes
    )
    chunk_size = min(chunk_size, safe_chunk_size)

    if resource_budget is None:
        # 学習時に使ったのと同じインスタンス（`device` が実際のリクエスト値
        # 〔"cpu"/"gpu"〕を反映している）を優先する。`AutoregressiveKind.
        # train` は必ず `resource_budget` を設定して `AutoregressiveTrained
        # Model` を返すため、実運用の呼び出し元ではこちらが使われる。
        # `trained.resource_budget` も無い場合（テスト等で `Autoregressive
        # TrainedModel` を直接構築した場合）のみ `_default_predict_
        # resource_budget`（device="cpu" 固定）へ倒す（advisor 指摘・PR #234
        # フォローアップ。GPU ジョブで CPU 既定へ倒すと `ResourceBudget.
        # check` の MLX active memory 検査〔device="gpu" 分岐〕が働かず、
        # REQ-39 の資源検査が半分しか効かなくなるため）。
        resource_budget = (
            trained.resource_budget
            if trained.resource_budget is not None
            else _default_predict_resource_budget()
        )

    # `rows` は型上は `Sequence`（呼び出し元が既に全件を保持している前提）
    # だが、ここで無制限にリスト化・レコード蓄積をしないよう、件数を
    # 蓄積前に検査する（`chunk_size` は 1 チャンクの計算量しか制限しない。
    # MAX_AR_PREDICT_ROWS docstring 参照）。この検査はジェネレータの外
    # （呼び出しの時点で同期的）に置き、呼び出し元が結果をイテレートし
    # 忘れても上限超過を確実に拒否する。
    n_rows = len(rows)
    if n_rows > MAX_AR_PREDICT_ROWS:
        raise WorkerError(
            "limit_exceeded",
            f"prediction rows {n_rows} exceeds limit {MAX_AR_PREDICT_ROWS}",
            ExitCode.LIMIT_EXCEEDED,
        )

    # `list(rows)` で全件コピーしない（上限内の件数でもコピー自体が検査前に RSS を消費する）。`rows`
    # をそのまま渡し、チャンクへのスライスは `_predict_records_stream` 側でチャンクぶんだけ行う。
    return _predict_records_stream(
        trained, rows, chunk_size, choice_id_list, resource_budget, tally
    )


def _predict_records_stream(
    trained: AutoregressiveTrainedModel,
    rows: Sequence[tuple[str, str]],
    chunk_size: int,
    choice_id_list: list[list[int]],
    resource_budget: budget_mod.ResourceBudget,
    tally: ChoiceMappingTally | None = None,
) -> Iterator[dict[str, Any]]:
    """`predict_records` のチャンクごとの逐次出力本体（件数上限検査済みの
    `rows` を受け取る）。全件を `list` へ蓄積せず 1 件ずつ `yield` する。

    `resource_budget` は `predict_records` が必ず有効なインスタンス
    （呼び出し元の指定、または `_default_predict_resource_budget` の既定値）
    へ解決してから渡す契約とする（REQ-39。`None` を許容すると検査自体を
    丸ごとスキップできてしまうため）。

    `resource_budget.check()` はチャンクごとに 2 回呼ぶ: (1) そのチャンクの
    `id_lists` を確保する「前」（チャンクのスライス・エンコードより前）、
    (2) `_score_choices_mlx` の呼び出し「直後・最初の `yield` より前」
    （計算後の検査を全レコード `yield` した
    後まで遅らせると、呼び出し元が途中で反復を止めた場合に検査されず、
    継続する場合も上限超過後の結果が先に渡ってしまう）。
    """
    n_rows = len(rows)
    for start in range(0, n_rows, chunk_size):
        resource_budget.check()
        chunk = rows[start : start + chunk_size]
        id_lists = [_guarded_encode_bytes(text, trained.max_bytes) for _row_id, text in chunk]
        scores = _score_choices_mlx(trained.model, id_lists, choice_id_list)
        resource_budget.check()
        for (row_id, _text), row in zip(chunk, scores, strict=True):
            mapping = map_scores_to_choice(row, trained.label_order, trained.choice_ids_by_label)
            if tally is not None:
                tally.record(mapping)
            yield build_prediction_record(row_id, mapping, trained.label_order)


def prediction_record_to_json_line(record: dict[str, Any]) -> str:
    """予測レコードを JSON 1 行へ直列化する（#80。CLI の `infer --input-file`
    契約〔evaluation-contract.md「入出力契約」〕と同じ「1 行 1 JSON」の形）。

    鍵の順序は `id → status → predicted_label → scores`（`judgment.rs` の
    直列化順に揃える。`build_prediction_record` がこの順で dict を作り、
    `json.dumps` はその挿入順をそのまま書き出す）。`allow_nan=False` を
    指定し、NaN・Infinity が紛れ込んだレコードを `WorkerError`
    （runtime_error・exit 70）へ倒す（既定の `json.dumps` は `NaN` という
    構文上不正な JSON リテラルをそのまま出してしまうため。「ソフトウェア
    とデータの完全性」security.md）。
    """
    try:
        return json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except ValueError as exc:
        raise WorkerError(
            "runtime_error",
            f"prediction record failed to serialize to valid JSON: {exc}",
            ExitCode.RUNTIME_ERROR,
        ) from exc


def _encode_input_examples(
    examples: list[TrainExample], max_bytes: int, resource_budget: budget_mod.ResourceBudget
) -> tuple[np.ndarray, np.ndarray]:
    """学習データ全体を、あらかじめ確保した numpy int32 配列へ行ごとにエンコードする
    （`kinds/c3.py::_encode_examples` と同じ考え方）。

    戻り値は `(ids, lengths)`。`ids` は詰め物列を実際の最大長まで切り詰めた
    2 次元配列（各行の実長は `lengths[i]`。`lengths[i]` 列より後ろは 0 詰め）。
    """
    n = len(examples)
    arr = np.zeros((n, max_bytes), dtype=np.int32)
    lengths = np.zeros((n,), dtype=np.int32)
    max_len = 1
    for i, ex in enumerate(examples):
        row = encode_bytes(ex.input, max_bytes)
        length = len(row)
        arr[i, :length] = row
        lengths[i] = length
        if length > max_len:
            max_len = length
        if (i + 1) % 1024 == 0:
            resource_budget.check()
    resource_budget.check()
    return arr[:, :max_len], lengths


def _build_train_batch(
    ids_arr: np.ndarray,
    lengths: np.ndarray,
    idx: np.ndarray,
    labels: list[str],
    choice_ids_by_label: dict[str, list[int]],
    m: int,
) -> tuple[mx.array, mx.array]:
    """学習バッチ 1 つ分の `full_ids`（`[B, T_batch+1+M]`）と損失マスク
    （`[B, T_batch+M]`。`full_ids[:, 1:]` を教師とする shift 済みの座標系）を
    組み立てる。

    入力領域の幅 `T_batch` はこのバッチ内の実長の最大値（バッチ間で可変）、
    選択肢領域の幅 `M` は学習全体で固定（`AutoregressiveKind.train` が
    `label_order` 全体から求めた `max_label_len + 1`。推論時の固定選択肢
    ブロック幅と同じ値を使うことで、学習・推論で「位置 T_batch..T_batch+M-1 が
    選択肢領域」という座標系を揃える）。
    """
    t_batch = int(lengths[idx].max())
    length = t_batch + 1 + m
    full = np.zeros((len(idx), length), dtype=np.int32)
    mask = np.zeros((len(idx), length - 1), dtype=np.float32)
    for row_i, ex_i in enumerate(idx):
        real_len = int(lengths[ex_i])
        full[row_i, :real_len] = ids_arr[ex_i, :real_len]
        full[row_i, t_batch] = SEP
        choice = choice_ids_by_label[labels[ex_i]]
        full[row_i, t_batch + 1 : t_batch + 1 + len(choice)] = choice
        full[row_i, t_batch + 1 + len(choice)] = EOS
        mask[row_i, t_batch : t_batch + len(choice) + 1] = 1.0
    return mx.array(full), mx.array(mask)


@dataclass(frozen=True)
class AutoregressiveTrainedModel:
    """autoregressive の学習結果（ONNX 書き出しに要る情報一式）。

    `config`・`label_order`・`max_bytes` は `kinds/__init__.py::TrainedModel`
    プロトコルが宣言する共通フィールド。`max_label_len`・`choice_ids_by_label`
    は ONNX 書き出し（選択肢ブロックの構築）に必要な、この種類固有の情報。
    """

    model: ByteDecoder
    config: dict[str, Any] = field(default_factory=dict)
    label_order: list[str] = field(default_factory=list)
    max_bytes: int = 512
    max_label_len: int = 0
    choice_ids_by_label: dict[str, list[int]] = field(default_factory=dict)
    seed: int = 0
    epochs_run: int = 0
    resource_budget: budget_mod.ResourceBudget | None = None


class AutoregressiveKind:
    """選択口（`kinds/__init__.py`）が呼ぶ autoregressive の学習・書き出し実装。"""

    def train(
        self,
        examples: list[TrainExample],
        request: TrainRequest,
        resource_budget: budget_mod.ResourceBudget,
    ) -> AutoregressiveTrainedModel:
        cfg = {**DEFAULT_CONFIG, **request.config}
        _validate_config(cfg)

        label_order = list(request.label_order)
        choice_ids_by_label = _encode_choices(label_order)
        max_label_len = max(len(c) for c in choice_ids_by_label.values())
        m = max_label_len + 1  # 選択肢領域の幅（choice バイト列 + EOS）

        layers = int(cfg["layers"])
        dims = int(cfg["dims"])
        heads = int(cfg["heads"])
        epochs = int(cfg["epochs"])
        batch_size = int(cfg["batch_size"])
        max_len = request.max_bytes + 1 + m

        # 学習開始前の見積もりベースの資源上限検査（モデルを構築する前・
        # 1 バッチも回す前に拒否できる。`kinds/c3.py::C3Kind.train` と同じ順序）。
        budget_mod.check_model_bytes(_ar_param_count(layers, dims, heads, max_len))
        budget_mod.check_sample_steps(len(examples), epochs)
        budget_mod.check_total_tokens(len(examples), request.max_bytes)
        # `layers` を乗じる理由: `ByteDecoder.__call__` は `layers` 個の `DecoderLayer` を直列に適用
        # し、MLX の自動微分は逆伝播のため全層分の中間テンソルを 1 ステップ内で同時に保持しうる。
        # `layers` を掛けないと、`layers=32`・`heads=dims=64`・`batch_size=1`・`max_bytes≈1700`
        # のような設定が判定を素通りする（REQ-39）。`_AR_TRAIN_ATTN_RETAINED_TENSORS`（=2）の理由は
        # 同定数の docstring 参照。
        attn_elements = (
            batch_size * heads * max_len * max_len * layers * _AR_TRAIN_ATTN_RETAINED_TENSORS
        )
        if attn_elements > MAX_AR_ATTENTION_ELEMENTS:
            raise WorkerError(
                "limit_exceeded",
                f"estimated attention elements {attn_elements} exceeds limit"
                f" {MAX_AR_ATTENTION_ELEMENTS} (batch_size x heads x max_len^2 x layers x"
                f" {_AR_TRAIN_ATTN_RETAINED_TENSORS})",
                ExitCode.LIMIT_EXCEEDED,
            )

        mx.set_default_device(mx.cpu if request.device == "cpu" else mx.gpu)
        mx.random.seed(request.seed)
        rng = np.random.default_rng(request.seed)

        model = ByteDecoder(layers, dims, heads, cfg["dropout"], max_len)
        mx.eval(model.parameters())

        warmup_steps = int(cfg["warmup_steps"])
        lr = float(cfg["lr"])
        sched = optim.join_schedules(
            [optim.linear_schedule(0.0, lr, warmup_steps), optim.linear_schedule(lr, lr, 1)],
            [warmup_steps],
        )
        opt = optim.AdamW(learning_rate=sched, weight_decay=cfg["weight_decay"])

        ids_arr, lengths = _encode_input_examples(examples, request.max_bytes, resource_budget)
        labels = [ex.label for ex in examples]

        def loss_fn(mdl: ByteDecoder, full_ids: mx.array, mask: mx.array) -> mx.array:
            logits = mdl(full_ids)
            shifted_logits = logits[:, :-1, :]
            targets = full_ids[:, 1:]
            ce = nn.losses.cross_entropy(shifted_logits, targets, reduction="none")
            denom = mx.maximum(mask.sum(), 1.0)
            return (ce * mask).sum() / denom

        step = nn.value_and_grad(model, loss_fn)
        model.train()
        for _epoch in range(epochs):
            order = rng.permutation(len(examples))
            for start in range(0, len(order), batch_size):
                idx = order[start : start + batch_size]
                full_ids, mask = _build_train_batch(
                    ids_arr, lengths, idx, labels, choice_ids_by_label, m
                )
                loss, grads = step(model, full_ids, mask)
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state, loss)
                if not _is_finite_loss(float(loss.item())):
                    # `kinds/c3.py::C3Kind.train` と同じ対応づけ（PENDING=12。
                    # 「唯一の候補が発散した」状態を、複数候補からの再選定
                    # 〔TASK-18.x〕を見越した意味づけのまま踏襲する）。
                    raise WorkerError(
                        "training_diverged",
                        "training loss became non-finite",
                        ExitCode.PENDING,
                    )
                resource_budget.check()
        model.eval()

        return AutoregressiveTrainedModel(
            model=model,
            config=cfg,
            label_order=label_order,
            max_bytes=request.max_bytes,
            max_label_len=max_label_len,
            choice_ids_by_label=choice_ids_by_label,
            seed=request.seed,
            epochs_run=epochs,
            resource_budget=resource_budget,
        )

    def export_onnx(
        self,
        trained: AutoregressiveTrainedModel,
        out: IO[bytes],
        open_member: Callable[[str], IO[bytes]] | None = None,
    ) -> dict[str, Any] | None:
        if trained.resource_budget is not None:
            trained.resource_budget.check()
        _export_ar_onnx(trained, out)
        return None  # 追加欄なし（byte 入力表現。#432）


def _f32(arr: np.ndarray, name: str) -> TensorProto:
    return numpy_helper.from_array(np.ascontiguousarray(arr, dtype=np.float32), name=name)


def _i64(arr: np.ndarray, name: str) -> TensorProto:
    return numpy_helper.from_array(np.ascontiguousarray(arr, dtype=np.int64), name=name)


def _onnx_layernorm(
    nodes: list, initializers: list, x: str, weight: np.ndarray, bias: np.ndarray, prefix: str
) -> str:
    """`mx.fast.layer_norm` 相当（`y = (x-E[x])/sqrt(Var[x]+eps) * weight + bias`。
    population variance・`eps=1e-5`）を基本演算で組む（opset 13 に
    `LayerNormalization` が無いため。`trainer/.venv` の `mlx/nn/layers/
    normalization.py::LayerNorm.__call__` で eps・分散の式を確認済み）。
    `ReduceMean` は opset 13 でも `axes` が
    attribute のまま（`ReduceSum` とは異なり opset 18 まで attribute）。
    """
    eps_name = f"{prefix}_eps"
    initializers.append(_f32(np.array(1e-5), eps_name))
    w_name, b_name = f"{prefix}_w", f"{prefix}_b"
    initializers.append(_f32(weight, w_name))
    initializers.append(_f32(bias, b_name))

    mean = f"{prefix}_mean"
    nodes.append(helper.make_node("ReduceMean", [x], [mean], axes=[-1], keepdims=1))
    centered = f"{prefix}_centered"
    nodes.append(helper.make_node("Sub", [x, mean], [centered]))
    sq = f"{prefix}_sq"
    nodes.append(helper.make_node("Mul", [centered, centered], [sq]))
    var = f"{prefix}_var"
    nodes.append(helper.make_node("ReduceMean", [sq], [var], axes=[-1], keepdims=1))
    var_eps = f"{prefix}_var_eps"
    nodes.append(helper.make_node("Add", [var, eps_name], [var_eps]))
    std = f"{prefix}_std"
    nodes.append(helper.make_node("Sqrt", [var_eps], [std]))
    normed = f"{prefix}_normed"
    nodes.append(helper.make_node("Div", [centered, std], [normed]))
    scaled = f"{prefix}_scaled"
    nodes.append(helper.make_node("Mul", [normed, w_name], [scaled]))
    out_name = f"{prefix}_out"
    nodes.append(helper.make_node("Add", [scaled, b_name], [out_name]))
    return out_name


def _onnx_linear(
    nodes: list, initializers: list, x: str, weight: np.ndarray, bias: np.ndarray, prefix: str
) -> str:
    """`nn.Linear`（重み形状 `(output_dims, input_dims)`。`trainer/.venv` の
    `mlx/nn/layers/linear.py::Linear` で確認済み）を `MatMul` + `Add` で組む
    （入力が 3 次元 `[B,L,D_in]` のため `Gemm` は使わない。モジュール
    docstring 参照）。
    """
    wt_name = f"{prefix}_wT"
    initializers.append(_f32(weight.T, wt_name))
    b_name = f"{prefix}_b"
    initializers.append(_f32(bias, b_name))
    mm = f"{prefix}_mm"
    nodes.append(helper.make_node("MatMul", [x, wt_name], [mm]))
    out_name = f"{prefix}_out"
    nodes.append(helper.make_node("Add", [mm, b_name], [out_name]))
    return out_name


def _onnx_gelu(nodes: list, initializers: list, x: str, prefix: str) -> str:
    """`nn.gelu` の厳密形 `x*(1+erf(x/sqrt(2)))/2`（`trainer/.venv` の
    `mlx/nn/layers/activations.py::gelu` で確認済み。近似形〔tanh・sigmoid〕
    ではない）を `Erf` で組む（opset 20 の `Gelu` を使わない）。
    """
    inv_sqrt2_name = f"{prefix}_inv_sqrt2"
    initializers.append(_f32(np.array(1.0 / math.sqrt(2.0)), inv_sqrt2_name))
    one_name = f"{prefix}_one"
    initializers.append(_f32(np.array(1.0), one_name))
    half_name = f"{prefix}_half"
    initializers.append(_f32(np.array(0.5), half_name))

    scaled = f"{prefix}_scaled"
    nodes.append(helper.make_node("Mul", [x, inv_sqrt2_name], [scaled]))
    erf = f"{prefix}_erf"
    nodes.append(helper.make_node("Erf", [scaled], [erf]))
    one_plus_erf = f"{prefix}_one_plus_erf"
    nodes.append(helper.make_node("Add", [erf, one_name], [one_plus_erf]))
    x_times = f"{prefix}_x_times"
    nodes.append(helper.make_node("Mul", [x, one_plus_erf], [x_times]))
    out_name = f"{prefix}_out"
    nodes.append(helper.make_node("Mul", [x_times, half_name], [out_name]))
    return out_name


def _onnx_decoder_layer(
    nodes: list,
    initializers: list,
    x: str,
    mask4d: str,
    heads: int,
    head_dim: int,
    params: dict,
    prefix: str,
) -> str:
    """1 つの `DecoderLayer`（pre-LN・causal self-attention・GELU FF）を組む。

    MLX 側 `DecoderLayer.__call__`/`_attn` と同じ式（LayerNorm → q/k/v/o
    Linear → reshape してヘッド分割 → scaled dot-product attention（マスク
    加算）→ 出力 Linear → 残差加算 → LayerNorm → FF1 → GELU → FF2 →
    残差加算）を、学習は行わない（dropout は恒等写像として省略。ONNX グラフは
    推論専用）。
    """
    ln1_w = np.array(params["ln1"]["weight"], dtype=np.float32)
    ln1_b = np.array(params["ln1"]["bias"], dtype=np.float32)
    h1 = _onnx_layernorm(nodes, initializers, x, ln1_w, ln1_b, f"{prefix}_ln1")

    def _proj(name: str, key: str) -> str:
        w = np.array(params[key]["weight"], dtype=np.float32)
        b = np.array(params[key]["bias"], dtype=np.float32)
        return _onnx_linear(nodes, initializers, h1, w, b, f"{prefix}_{name}")

    q = _proj("q", "wq")
    k = _proj("k", "wk")
    v = _proj("v", "wv")

    # [N*K, L, dims] -> [N*K, L, heads, head_dim] -> [N*K, heads, L, head_dim]
    shape_name = f"{prefix}_head_shape"
    initializers.append(_i64(np.array([0, 0, heads, head_dim]), shape_name))
    perm = [0, 2, 1, 3]

    def _split_heads(name: str, src: str) -> str:
        reshaped = f"{prefix}_{name}_split"
        nodes.append(helper.make_node("Reshape", [src, shape_name], [reshaped]))
        transposed = f"{prefix}_{name}_heads"
        nodes.append(helper.make_node("Transpose", [reshaped], [transposed], perm=perm))
        return transposed

    q_h = _split_heads("q", q)
    k_h = _split_heads("k", k)
    v_h = _split_heads("v", v)

    k_t = f"{prefix}_k_t"
    nodes.append(helper.make_node("Transpose", [k_h], [k_t], perm=[0, 1, 3, 2]))
    scores_raw = f"{prefix}_scores_raw"
    nodes.append(helper.make_node("MatMul", [q_h, k_t], [scores_raw]))
    scale_name = f"{prefix}_scale"
    initializers.append(_f32(np.array(1.0 / math.sqrt(head_dim)), scale_name))
    scores_scaled = f"{prefix}_scores_scaled"
    nodes.append(helper.make_node("Mul", [scores_raw, scale_name], [scores_scaled]))
    scores_masked = f"{prefix}_scores_masked"
    nodes.append(helper.make_node("Add", [scores_scaled, mask4d], [scores_masked]))
    attn = f"{prefix}_attn"
    nodes.append(helper.make_node("Softmax", [scores_masked], [attn], axis=-1))
    ctx_heads = f"{prefix}_ctx_heads"
    nodes.append(helper.make_node("MatMul", [attn, v_h], [ctx_heads]))
    ctx_t = f"{prefix}_ctx_t"
    nodes.append(helper.make_node("Transpose", [ctx_heads], [ctx_t], perm=[0, 2, 1, 3]))
    merge_shape = f"{prefix}_merge_shape"
    initializers.append(_i64(np.array([0, 0, heads * head_dim]), merge_shape))
    ctx = f"{prefix}_ctx"
    nodes.append(helper.make_node("Reshape", [ctx_t, merge_shape], [ctx]))

    wo_w = np.array(params["wo"]["weight"], dtype=np.float32)
    wo_b = np.array(params["wo"]["bias"], dtype=np.float32)
    attn_out = _onnx_linear(nodes, initializers, ctx, wo_w, wo_b, f"{prefix}_wo")

    resid1 = f"{prefix}_resid1"
    nodes.append(helper.make_node("Add", [x, attn_out], [resid1]))

    ln2_w = np.array(params["ln2"]["weight"], dtype=np.float32)
    ln2_b = np.array(params["ln2"]["bias"], dtype=np.float32)
    h2 = _onnx_layernorm(nodes, initializers, resid1, ln2_w, ln2_b, f"{prefix}_ln2")

    ff1_w = np.array(params["ff1"]["weight"], dtype=np.float32)
    ff1_b = np.array(params["ff1"]["bias"], dtype=np.float32)
    ff1_out = _onnx_linear(nodes, initializers, h2, ff1_w, ff1_b, f"{prefix}_ff1")
    gelu_out = _onnx_gelu(nodes, initializers, ff1_out, f"{prefix}_gelu")
    ff2_w = np.array(params["ff2"]["weight"], dtype=np.float32)
    ff2_b = np.array(params["ff2"]["bias"], dtype=np.float32)
    ff2_out = _onnx_linear(nodes, initializers, gelu_out, ff2_w, ff2_b, f"{prefix}_ff2")

    resid2 = f"{prefix}_resid2"
    nodes.append(helper.make_node("Add", [resid1, ff2_out], [resid2]))
    return resid2


def _ar_export_attention_elements(
    n: int, k_classes: int, t_bound: int, m: int, layers: int, heads: int
) -> int:
    """decoder attention が確保しうる要素数の見積もり（`N × K × heads × layers × L^2`。
    `L = T + 1 + M`）を返す（REQ-39）。

    - 推論ランタイム側で `N`・`T` の実測値をそのまま検査できるよう、固定値に決め打ちしない式にして
      ある（本ワーカーは実際の推論時の `N`・`T` を観測できないため、書き出し時は
      `_check_ar_export_resources` が `N=1` を渡す）
    - decoder は選択肢展開後の `[N*K, L, L]` で attention を計算するため `N`・`K` を乗じ、各層で同形
      状のテンソルを確保しうるため `layers` を乗じる（層ごとに解放される実装でも上限側は保守的に見積
      もる）
    - 前提: 引数はすべて 0 以上の整数（学習時に確定する固定値、または呼び出し側が検証済みの `N`・
      `T`）。負数・非整数は呼び出し側のバグで、ここでは検査しない
    - 学習側（`AutoregressiveKind.train` の `attn_elements`）との違い: 学習側は逆伝播のため
      `_AR_TRAIN_ATTN_RETAINED_TENSORS`（=2）を追加で乗じる。推論（ONNX 書き出し）には逆伝播が無く、
      ONNX ランタイムは各層の attention 出力を次の層へ渡した後に解放できるので、この乗数は持ち込
      まない
    """
    length = t_bound + 1 + m
    return n * k_classes * heads * layers * length * length


def _check_ar_export_resources(
    k_classes: int, t_bound: int, m: int, layers: int, heads: int
) -> None:
    """`_ar_export_attention_elements` の `N=1`・`T=t_bound` での見積もりが
    `MAX_AR_EXPORT_ATTENTION_ELEMENTS` を超えるとき `limit_exceeded` で
    fail-closed に拒否する（REQ-39）。グラフ構築前に
    呼ぶことで、過大な attention テンソルを実際に確保する前に停止する。

    `t_bound`（`= trained.max_bytes`）は、`_export_ar_onnx` が組み込む
    `Slice(ids, 0, max_bytes, axis=1)` により、推論時に渡される `T` が
    どのような値（PAD を多く含む場合を含む）であっても、グラフ内部で
    実際に計算に使われる長さの**厳密な上限**になる（モジュール docstring
    6 番参照。PAD の有無に関わらず保証される）。
    `N`（バッチ件数）についてのみ、本ワーカーは実測値を観測できないため
    `N=1` の最小ケースを検査する。`N > 1` 分の上限は、この関数が返す
    N=1 相当の見積もり（`elements`）を使って `_ar_export_max_batch_n` が
    算出する `n_max` を ONNX グラフ内の固定長テーブル `Gather` へ埋め込み、
    グラフの内側で fail-closed に検査する（オーナー判断 2026-09-28。
    `_export_ar_onnx` 参照）。
    """
    elements = _ar_export_attention_elements(1, k_classes, t_bound, m, layers, heads)
    if elements > MAX_AR_EXPORT_ATTENTION_ELEMENTS:
        raise WorkerError(
            "limit_exceeded",
            f"estimated per-example attention elements {elements} (at N=1, T={t_bound})"
            f" exceeds limit {MAX_AR_EXPORT_ATTENTION_ELEMENTS}"
            " (n x k_classes x heads x layers x (t_bound+1+m)^2, n=1)",
            ExitCode.LIMIT_EXCEEDED,
        )


def _ar_export_max_batch_n(
    per_n_attention_elements: int, per_n_choice_logprob_elements: int
) -> int:
    """このモデル構成での推論バッチ件数 `N` の上限（`n_max`）を返す（REQ-39・オーナー判断
    2026-09-28）。

    `_export_ar_onnx` が ONNX グラフ内へ埋め込む固定長テーブル `Gather` の長さ（`n_max + 1`）を決
    める。次の 3 値の最小値:

    1. `MAX_AR_INFER_BATCH_N`（モデル構成に依らない固定シーリング。`limits.py` 参照）
    2. `MAX_AR_EXPORT_ATTENTION_ELEMENTS // per_n_attention_elements`（attention が `N` に比例して膨
       らむことから逆算した上限）
    3. `MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS // per_n_choice_logprob_elements`（選択肢対数確率
       テンソルが `N` に比例して膨らむことから逆算した上限）

    呼び出し側は `_check_ar_export_resources`・`choice_logprob_elements` の検査で `per_n_*` が各上限
    以下であることを確認済みなので、2・3 の商は 1 以上になる（`max(..., 1)` は n_max=0 を避ける防御
    で、通常経路では発動しない）。
    """
    n_from_attention = MAX_AR_EXPORT_ATTENTION_ELEMENTS // max(per_n_attention_elements, 1)
    n_from_choice = MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS // max(per_n_choice_logprob_elements, 1)
    return max(1, min(MAX_AR_INFER_BATCH_N, n_from_attention, n_from_choice))


def _export_ar_onnx(trained: AutoregressiveTrainedModel, out: IO[bytes]) -> None:
    """§2.1〜2.3 のグラフを手組みし、`out` へ ONNX protobuf を書き出す
    （`kinds/c3.py::_export_c3_onnx` と同じ「経路は一切扱わない」契約。
    `kinds/__init__.py::Kind.export_onnx` docstring 参照）。

    入出力契約は C1・C3 と同じ（`ids: INT64 ["N","T"]` → `probs: FLOAT
    ["N", K]`）。opset 13・`ir_version=8`。LayerNorm・GELU・multi-head attention は opset 13 に
    無いため基本演算で手組みする。opset 13 の `Unsqueeze`/`Squeeze`/
    `ReduceSum` は `axes` が第 2 入力（属性ではない）である点に注意（opset 18 で
    属性へ統一される前の過渡期の仕様。`ReduceMean`/`ReduceMax` は opset 13 でも
    引き続き `axes` 属性のまま。`onnx.checker.check_model` で機械的に検証する）。
    書き出しの各段（テンソル抽出・展開用テンソルの構築・グラフ構築・
    `check_model` 後・保存後）で資源上限（REQ-39）を検査する。
    """
    budget_check = trained.resource_budget.check if trained.resource_budget is not None else None

    cfg = trained.config
    dims = int(cfg["dims"])
    heads = int(cfg["heads"])
    head_dim = dims // heads
    layers = int(cfg["layers"])
    label_order = trained.label_order
    k_classes = len(label_order)
    choice_id_list = [trained.choice_ids_by_label[label] for label in label_order]
    choice_tokens, choice_valid = _build_choice_block(choice_id_list)
    m = choice_tokens.shape[1]

    # 推論 1 件（N=1）あたりの選択肢対数確率抽出テンソル（`choice_logp`・`choice_onehot`・
    # `masked_vocab`。いずれも [K,M,VOCAB_SIZE]）の要素数をグラフ構築前に検査する
    # （`limits.py::MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS` 参照）。K・M は学習時に固定される値
    # なので、ここで拒否すれば N=1 でも過大な書き出しを fail-closed にできる。N 分の上限は、この N=1
    # 相当の値から `_ar_export_max_batch_n` が算出する `n_max` を、後述のグラフ内固定長テーブル
    # `Gather` で検査する。
    choice_logprob_elements = k_classes * m * VOCAB_SIZE
    if choice_logprob_elements > MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS:
        raise WorkerError(
            "limit_exceeded",
            f"estimated per-example choice log-prob elements {choice_logprob_elements}"
            f" exceeds limit {MAX_AR_EXPORT_CHOICE_LOGPROB_ELEMENTS} (k_classes x m x"
            " vocab_size)",
            ExitCode.LIMIT_EXCEEDED,
        )

    # 推論時に渡されうる T（動的軸）は、グラフ内の `Slice(ids, 0, max_bytes, axis=1)`（後述）により
    # 学習時の `max_bytes` が厳密な上限になる（モジュール docstring 6 番）。よって N=1・T=t_bound
    # （`= trained.max_bytes`）での decoder attention 要素数を見積もって検査すれば、書き出し可能な最
    # 大構成を確実に拒否できる（`limits.py::MAX_AR_EXPORT_ATTENTION_ELEMENTS`・
    # `_ar_export_attention_elements` 参照。REQ-39）。
    t_bound = trained.max_bytes
    _check_ar_export_resources(k_classes, t_bound, m, layers, heads)

    # このモデル構成での推論バッチ件数 N の上限（`n_max`）を算出し、後述のグラフ内固定長テーブル
    # `Gather`（`n_guard_table`）の長さとして使う（`_ar_export_max_batch_n` 参照。REQ-39）。
    per_n_attention_elements = _ar_export_attention_elements(
        1, k_classes, t_bound, m, layers, heads
    )
    n_max = _ar_export_max_batch_n(per_n_attention_elements, choice_logprob_elements)

    params = trained.model.parameters()
    embed = np.array(params["embed"]["weight"], dtype=np.float32)  # [VOCAB, dims]
    pos_table = np.array(params["pos"]["weight"], dtype=np.float32)  # [max_len, dims]
    ln_w = np.array(params["ln"]["weight"], dtype=np.float32)
    ln_b = np.array(params["ln"]["bias"], dtype=np.float32)
    out_w = np.array(params["out"]["weight"], dtype=np.float32)  # [VOCAB, dims]
    out_b = np.array(params["out"]["bias"], dtype=np.float32)
    if budget_check is not None:
        budget_check()  # 段 1: 重みの抽出後

    ids = helper.make_tensor_value_info("ids", TensorProto.INT64, ["N", "T"])
    probs_out = helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["N", k_classes])

    initializers = [
        _i64(choice_tokens, "choice_tokens"),  # [K, M]
        _f32(choice_valid, "choice_valid"),  # [K, M]
        numpy_helper.from_array(np.array([[[SEP]]], dtype=np.int64), name="sep_block"),  # [1,1,1]
        numpy_helper.from_array(np.array(0, dtype=np.int64), name="zero_scalar"),  # 0-d
        numpy_helper.from_array(np.array(1, dtype=np.int64), name="one_scalar"),  # 0-d
        # `ids` 値域ガード用（`MAX_INPUT_ID` docstring・下記コメント参照。REQ-39）。
        numpy_helper.from_array(
            np.array(MAX_INPUT_ID + 1, dtype=np.int64), name="max_input_id_plus_1"
        ),  # 0-d
        # `N` 上限ガード用の固定長テーブル（`n_max + 1` 要素の 0 埋め。`_ar_export_max_batch_n` が
        # 算出した `n_max` を書き出し時に固定する。REQ-39）。
        _i64(np.zeros(n_max + 1, dtype=np.int64), "n_guard_table"),
        _i64(np.array([0]), "idx0"),
        _i64(np.array([1]), "idx1"),
        _i64(np.array([2]), "idx2"),
        _i64(np.array([-1]), "negidx"),
        _i64(np.array([1]), "one_vec"),
        _i64(np.array([k_classes]), "k_vec"),
        _i64(np.array([m]), "m_vec"),
        _i64(np.array([trained.max_bytes]), "max_bytes_vec"),
        _f32(np.array(1.0), "one_f32"),
        _f32(np.array(_MASK_NEG_VALUE), "neg_big_f32"),
        numpy_helper.from_array(np.array(VOCAB_SIZE, dtype=np.int64), name="vocab_depth"),  # 0-d
        _f32(np.array([0.0, 1.0]), "onehot_values"),  # [2]（off_value, on_value）
        _f32(embed, "embed_table"),
        _f32(pos_table, "pos_table"),
    ]
    nodes: list = []

    # --- T 軸（動的軸）を max_bytes へ Slice で切り詰める（モジュール docstring 6 番・REQ-39）。以
    # 降のグラフが参照する `ids_trunc` の T は PAD の有無に関わらず常に `max_bytes` 以下になる。
    # opset 13 の `Slice` は data・starts・ends・axes を入力で受ける。`ends` が次元数を超えれば次元
    # 数へ丸められる（onnx.reference で実測）ので `T ≤ max_bytes` の入力には影響せず、先頭
    # `max_bytes` バイトを残す方向（`starts=[0]`）は `encoding.encode_bytes` の切り詰め規則と一致
    # する。
    nodes.append(helper.make_node("Slice", ["ids", "idx0", "max_bytes_vec", "idx1"], ["ids_trunc"]))

    # --- `ids` の値域ガード（REQ-39。Slice の直後・選択肢展開より前）。外部入力 `ids` に許可するの
    # は `encode_bytes` の語彙 `[0, MAX_INPUT_ID]`（PAD=0・バイト値+1=1..256）だけで、SEP（257）・
    # EOS（258）はグラフが内部で挿入する特殊トークンのため許可しない。範囲外（負数・SEP・EOS・
    # `VOCAB_SIZE` 以上）は `Where` で `vocab_depth`（=VOCAB_SIZE=259。`embed_table` の行数と同
    # じなので `Gather` が必ず範囲外参照で失敗する）へ書き換えてから `ids_exp3` へ渡す。Slice の後に
    # 検査する理由: `max_bytes` 超の部分は捨てられ以降の演算に使われないので、切り詰め後の短い列
    # だけを検査すればグラフに効く全ての値を検査でき、計算量も小さい。負値を `Where` の前に弾く理由:
    # ONNX の `Gather` は `[-VOCAB_SIZE, -1]` の負インデックスを末尾から黙って wrap する（`-1` は
    # EOS 行。
    # `tests/test_ar_ids_range.py:: test_ar_ids_negative_one_silently_wraps_to_last_vocab_row` で実
    # 測）。`Where` で範囲外をすべて正の VOCAB_SIZE へ統一し、同じ fail-closed な `Gather` 失敗に帰
    # 着させる。このガードは「範囲外 Gather はエラーになる」前提に依存する（根拠は embed_table への
    # `Gather` 直前のコメント）。
    nodes.append(helper.make_node("GreaterOrEqual", ["ids_trunc", "zero_scalar"], ["id_ge_zero"]))
    nodes.append(helper.make_node("Less", ["ids_trunc", "max_input_id_plus_1"], ["id_lt_sep"]))
    nodes.append(helper.make_node("And", ["id_ge_zero", "id_lt_sep"], ["id_in_range"]))
    nodes.append(
        helper.make_node("Where", ["id_in_range", "ids_trunc", "vocab_depth"], ["ids_guarded"])
    )

    # --- N・T の取得（動的軸。T は Slice 後の値） ---
    nodes.append(helper.make_node("Shape", ["ids_trunc"], ["shape_ids"]))
    nodes.append(helper.make_node("Gather", ["shape_ids", "idx0"], ["n_vec"], axis=0))
    nodes.append(helper.make_node("Gather", ["shape_ids", "idx1"], ["t_vec"], axis=0))

    # --- `N`（バッチ件数）上限ガード（REQ-39）。`n_guard_table`（長さ `n_max + 1`）を実際の `N`
    # （`n_vec`）で `Gather` する。`N` は `Shape` 由来の非負値で、`n_max` を超えると範囲外参照で失敗
    # する（負の wrap の懸念は無い）。ガード結果（常に 0）を `n_vec` へ加算した `n_vec_checked` を以
    # 降の形状計算すべての経路にし、最終出力 `probs` の形状計算へ直結させることで、グラフ最適化の
    # デッドコード除去でガードが消えないようにする。「範囲外 Gather はエラーになる」前提の根拠は
    # embed_table への `Gather` 直前のコメント。
    nodes.append(helper.make_node("Gather", ["n_guard_table", "n_vec"], ["n_guard_zero"], axis=0))
    nodes.append(helper.make_node("Add", ["n_vec", "n_guard_zero"], ["n_vec_checked"]))

    # --- 派生する形状ベクトル（いずれも 1 要素以上の 1 次元 int64 配列） ---
    nodes.append(helper.make_node("Add", ["t_vec", "m_vec"], ["t_plus_m_vec"]))  # T+M
    nodes.append(helper.make_node("Add", ["t_vec", "one_vec"], ["t_plus_1_vec"]))  # T+1
    nodes.append(helper.make_node("Add", ["t_plus_1_vec", "m_vec"], ["l_vec"]))  # L=T+1+M
    nodes.append(helper.make_node("Squeeze", ["l_vec", "idx0"], ["l_scalar"]))
    nodes.append(
        helper.make_node("Concat", ["n_vec_checked", "k_vec", "t_vec"], ["shape_nkt"], axis=0)
    )
    nodes.append(
        helper.make_node("Concat", ["n_vec_checked", "k_vec", "m_vec"], ["shape_nkm"], axis=0)
    )
    nodes.append(
        helper.make_node("Concat", ["n_vec_checked", "k_vec", "one_vec"], ["shape_nk1"], axis=0)
    )
    nodes.append(helper.make_node("Concat", ["negidx", "l_vec"], ["shape_flat_l"], axis=0))
    nodes.append(helper.make_node("Concat", ["negidx", "m_vec"], ["shape_flat_m"], axis=0))
    nodes.append(helper.make_node("Concat", ["n_vec_checked", "k_vec"], ["shape_nk"], axis=0))

    # --- K 個の選択肢へ展開してから [N*K, L] へ reshape する（§2.3） ---
    nodes.append(helper.make_node("Unsqueeze", ["ids_guarded", "idx1"], ["ids_exp3"]))  # [N,1,T]
    nodes.append(helper.make_node("Expand", ["ids_exp3", "shape_nkt"], ["ids_exp"]))  # [N,K,T]

    nodes.append(helper.make_node("Unsqueeze", ["choice_tokens", "idx0"], ["choice_exp3"]))
    nodes.append(helper.make_node("Expand", ["choice_exp3", "shape_nkm"], ["choice_exp"]))
    nodes.append(helper.make_node("Unsqueeze", ["choice_valid", "idx0"], ["choice_valid_exp3"]))
    nodes.append(
        helper.make_node("Expand", ["choice_valid_exp3", "shape_nkm"], ["choice_valid_exp"])
    )
    nodes.append(helper.make_node("Expand", ["sep_block", "shape_nk1"], ["sep_exp"]))  # [N,K,1]

    nodes.append(
        helper.make_node("Concat", ["ids_exp", "sep_exp", "choice_exp"], ["full_ids_3d"], axis=2)
    )
    nodes.append(helper.make_node("Reshape", ["full_ids_3d", "shape_flat_l"], ["full_ids_2d"]))
    nodes.append(helper.make_node("Reshape", ["choice_exp", "shape_flat_m"], ["choice_flat"]))
    nodes.append(
        helper.make_node("Reshape", ["choice_valid_exp", "shape_flat_m"], ["choice_valid_flat"])
    )
    if budget_check is not None:
        budget_check()  # 段 2: 展開・reshape 用テンソルの構築後

    # --- key の詰め物マスク・causal マスク（クラス docstring 3 番 (a)） ---
    nodes.append(helper.make_node("Greater", ["full_ids_2d", "zero_scalar"], ["valid_key_bool"]))
    nodes.append(
        helper.make_node("Cast", ["valid_key_bool"], ["valid_key_f"], to=TensorProto.FLOAT)
    )
    nodes.append(helper.make_node("Sub", ["one_f32", "valid_key_f"], ["inv_valid_key"]))
    nodes.append(helper.make_node("Mul", ["inv_valid_key", "neg_big_f32"], ["pad_pen"]))  # [N*K,L]

    nodes.append(
        helper.make_node("Range", ["zero_scalar", "l_scalar", "one_scalar"], ["range_l"])
    )  # [L] int64
    nodes.append(helper.make_node("Unsqueeze", ["range_l", "idx1"], ["row_idx"]))  # [L,1]
    nodes.append(helper.make_node("Unsqueeze", ["range_l", "idx0"], ["col_idx"]))  # [1,L]
    nodes.append(helper.make_node("Greater", ["col_idx", "row_idx"], ["causal_bool"]))  # [L,L]
    nodes.append(helper.make_node("Cast", ["causal_bool"], ["causal_bool_f"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Mul", ["causal_bool_f", "neg_big_f32"], ["causal_f"]))
    nodes.append(helper.make_node("Equal", ["row_idx", "col_idx"], ["diag_bool"]))  # [L,L]
    nodes.append(helper.make_node("Cast", ["diag_bool"], ["diag_f"], to=TensorProto.FLOAT))

    nodes.append(helper.make_node("Unsqueeze", ["causal_f", "idx0"], ["causal_f_3d"]))  # [1,L,L]
    nodes.append(helper.make_node("Unsqueeze", ["pad_pen", "idx1"], ["pad_pen_3d"]))  # [N*K,1,L]
    nodes.append(helper.make_node("Add", ["causal_f_3d", "pad_pen_3d"], ["mask_base"]))  # [N*K,L,L]
    nodes.append(helper.make_node("Unsqueeze", ["diag_f", "idx0"], ["diag_f_3d"]))  # [1,L,L]
    nodes.append(helper.make_node("Sub", ["one_f32", "diag_f_3d"], ["diag_keep"]))
    nodes.append(helper.make_node("Mul", ["mask_base", "diag_keep"], ["mask_final"]))  # [N*K,L,L]
    nodes.append(helper.make_node("Unsqueeze", ["mask_final", "idx1"], ["mask4d"]))  # [N*K,1,L,L]

    # --- 位置 id（クラス docstring 3 番 (b)） ---
    nodes.append(helper.make_node("CumSum", ["valid_key_f", "one_scalar"], ["cumsum_valid"]))
    nodes.append(helper.make_node("Sub", ["cumsum_valid", "one_f32"], ["pos_f"]))
    nodes.append(helper.make_node("Relu", ["pos_f"], ["pos_f_clamped"]))
    nodes.append(helper.make_node("Cast", ["pos_f_clamped"], ["pos_i64"], to=TensorProto.INT64))

    # --- 埋め込み ---
    # `full_ids_2d` の外部入力由来の値は、上流の `ids` 値域ガードで `[0, MAX_INPUT_ID]` へ矯正済み
    # （範囲外は `vocab_depth` へ書き換え済みで、この `Gather` が範囲外参照で fail-closed に失敗
    # する）。グラフが内部で挿入する SEP（257）・選択肢トークン（`choice_flat` 由来の学習時に固定
    # した語彙内の値）は外部入力ではないので検査対象外でよい（REQ-39）。
    #
    # `ids` 値域ガードと `N` 上限ガードは「範囲外インデックスの `Gather` はエラーになる」前提に立つ:
    # (a) 根拠: ONNX の `Gather` 仕様（opset 13。opset 1 以来不変）は "It is an error if any of the
    #     index values are out of bounds" と定め、範囲外は実装依存ではなく仕様違反。onnx.reference
    #     は `IndexError` を送出する（`tests/test_ar_ids_range.py` で実測）。
    # (b) 適用範囲: 配布先は CPU 上の ONNX Runtime（`ort` crate）が前提で、CPU EP は仕様どおりエラー
    #     を返す（本ワーカーは `ort` を持たず、onnx.reference までが実機未検証の範囲。証拠種別:
    #     テストハーネス）。範囲外を clamp・wrap しうる Execution Provider（一部の GPU EP 等）は本
    #     ガードの前提外。
    # (c) 位置づけ: 本ガードはグラフ内の fail-closed な多層防御の一層。推論ランタイム・ガード層
    #     （REQ-39。パス未確定）も入口で `ids` の値域（`[0, MAX_INPUT_ID]` 外）と `N`（`n_max`
    #     超過）を `invalid_input` として事前検査する必要がある（`Gather` 失敗は `runtime_error`・
    #     exit 70 にしかならないため）。
    nodes.append(helper.make_node("Gather", ["embed_table", "full_ids_2d"], ["token_emb"], axis=0))
    nodes.append(helper.make_node("Gather", ["pos_table", "pos_i64"], ["pos_emb"], axis=0))
    nodes.append(helper.make_node("Add", ["token_emb", "pos_emb"], ["h0"]))
    if budget_check is not None:
        budget_check()  # 段 3: マスク・位置・埋め込みの構築後

    # --- decoder 層 ---
    h = "h0"
    for layer_i in range(layers):
        layer_params = params["layers"][layer_i]
        h = _onnx_decoder_layer(
            nodes, initializers, h, "mask4d", heads, head_dim, layer_params, f"layer{layer_i}"
        )
        if budget_check is not None:
            budget_check()  # 段 4-n: 各 decoder 層のテンソル抽出後

    ln_out = _onnx_layernorm(nodes, initializers, h, ln_w, ln_b, "final_ln")
    logits = _onnx_linear(nodes, initializers, ln_out, out_w, out_b, "out_proj")
    nodes.append(helper.make_node("LogSoftmax", [logits], ["logp"], axis=-1))  # [N*K,L,VOCAB]

    # --- 選択肢領域の対数尤度を取り出して合計する（§2.3） ---
    nodes.append(
        helper.make_node(
            "Slice", ["logp", "t_vec", "t_plus_m_vec", "idx1", "one_vec"], ["choice_logp"]
        )
    )  # [N*K, M, VOCAB]
    # `GatherElements`（onnx.reference の実装は `numpy.choose` に依存し、
    # gather 対象の軸の要素数が 64 を超えると `ValueError` になる。VOCAB_SIZE=259
    # がこれを超えるため使えない）の代わりに one-hot + 積 + 総和で同じ「対象
    # トークンの対数確率だけを取り出す」計算を行う（`onnx.reference` の
    # `ReferenceEvaluator` を使うテスト〔`tests/test_ar_*.py`〕を実機なしで
    # 通すための、実装系の制約を避けた書き方。数学的には `GatherElements` と
    # 同値）。
    nodes.append(
        helper.make_node(
            "OneHot", ["choice_flat", "vocab_depth", "onehot_values"], ["choice_onehot"], axis=-1
        )
    )  # [N*K, M, VOCAB]
    nodes.append(helper.make_node("Mul", ["choice_logp", "choice_onehot"], ["masked_vocab"]))
    nodes.append(
        helper.make_node("ReduceSum", ["masked_vocab", "idx2"], ["gathered"], keepdims=0)
    )  # [N*K, M]
    nodes.append(helper.make_node("Mul", ["gathered", "choice_valid_flat"], ["masked_logp"]))
    nodes.append(
        helper.make_node("ReduceSum", ["masked_logp", "idx1"], ["summed"], keepdims=0)
    )  # [N*K]（opset13: ReduceSum の axes は第 2 入力）
    nodes.append(helper.make_node("Reshape", ["summed", "shape_nk"], ["probs_pre"]))  # [N,K]
    nodes.append(helper.make_node("Softmax", ["probs_pre"], ["probs"], axis=1))
    if budget_check is not None:
        budget_check()  # 段 5: グラフ構築後（check_model の前）

    graph = helper.make_graph(
        nodes, "autoregressive_decoder", [ids], [probs_out], initializer=initializers
    )
    model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model_proto.ir_version = 8
    onnx.checker.check_model(model_proto)
    if budget_check is not None:
        budget_check()  # 段 6: check_model 後（save の前）
    out.write(model_proto.SerializeToString())
    if budget_check is not None:
        budget_check()  # 段 7: save 後
