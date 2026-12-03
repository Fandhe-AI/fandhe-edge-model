"""バイト入力へのエンコード（C1・C3 共通のトークン化）。

Rust 側 `preprocess.rs`（PoC-16。`docs/spec/03-poc/core-cli-vertical-slice/core/src/preprocess.rs`）
の `normalize_input` + `encode_bytes` と byte-identical になるよう Python 側で独立に実装する。二重実
装は意図的な暫定措置で、一元化が望ましい（REQ-15 は共通コアのハッシュ正準化が対象で、本エンコードは
別の推論前処理）が、学習ワーカーと推論ランタイムは別プロセス・別言語で REQ-32 により学習側を import
できない。乖離は本リポ内 SSOT（`fixtures/preprocess/byte_encoding_vectors.json`）に対するテスト
（`trainer/tests/test_encoding.py`）で検出する。

Rust 側の照合（TASK-15.2 以降・Chore #10）は `crates/runtime/tests/preprocess_golden.rs` が同じベク
タで実施済み。`unicode-normalization` 依存は承認済み（2026-09-28・dependency-policy.md）。

正規化: Unicode NFKC → 前後の空白除去 → 内部の連続空白を半角スペース 1 つへ圧縮。
Python の `str.split()` は U+001C-U+001F も空白として扱い、Rust 側 `is_py_whitespace`
もこれに合わせてあるため、素朴な `str.split()` で同じ挙動になる。

トークン化: 正規化後の文字列を UTF-8 バイト列にし、各バイトに 1 を足す（0 は詰め物用）。
先頭 max_bytes バイトで切り詰める。空文字列は `[0]`（ref_predict.py predict_c3・
preprocess.rs と同じ）。
"""

from __future__ import annotations

import unicodedata


def normalize_input(text: str) -> str:
    """NFKC 正規化 → 前後空白除去 → 内部の連続空白を半角スペース 1 つへ圧縮する。

    Rust 側 `preprocess::normalize_input` と同じ規則（テスト側で確認する）。
    """
    nfkc = unicodedata.normalize("NFKC", text)
    return " ".join(nfkc.split())


def encode_bytes(text: str, max_bytes: int) -> list[int]:
    """正規化済みでない生の入力文字列を、C3 モデルへ渡すトークン列（バイト+1・0=詰め物）へ変換する。

    Rust 側 `ort_backend::predict` が `normalize_input` → `encode_bytes` の順で
    呼ぶのと同じ経路を、学習側では 1 関数にまとめている（学習・推論の双方で
    同じ経路を通ることが REQ-28 の一致契約の前提になる）。
    """
    normalized = normalize_input(text)
    raw = normalized.encode("utf-8")
    take = raw[:max_bytes]
    ids = [b + 1 for b in take]
    if not ids:
        ids = [0]
    return ids
