//! 学習リクエスト・結果 JSON の資源上限（REQ-39）。
//!
//! 値は学習ワーカー側の単一真実源（`trainer/src/fandhe_edge_trainer/limits.py`・`contract.py`・`supervisor.py`）を写したもので、
//! オーナー確認済み。本ファイルは値を緩めず、変更する場合は Python 側・共有 fixture（`fixtures/train_contract/limits.json`）と同時に見直す
//! （`crates/train/tests/train_contract_fixture.rs` が一致を機械照合する）。
//!
//! 例外（Python 側に単一真実源を持たない。根拠は各定数の doc）:
//! - [`MAX_WORKER_STDERR_BYTES`]・[`SUPERVISOR_SHUTDOWN_GRACE_SECONDS`]・[`COOPERATIVE_CANCEL_GRACE_SECONDS`]: Rust 側（子プロセスの起動・監視）固有の値。
//! - [`MAX_VALIDATION_INPUT_TOTAL_BYTES`]: `crate::search::SearchInput` は Rust 内部でのみ使う型で、学習ワーカーとの JSON 境界に現れないため fixture 照合の対象外。
//!
//! 本ファイルの定数は `fandhe_edge_core::judgment` の `MAX_OPTIONS`・`MAX_CHOICE_ID_BYTES` と値が同じでも別契約で結合しない
//! （学習リクエストの `label_order` は学習ワーカー固有の契約で、推論 1 件あたりの判定結果契約とは独立に変更されうる）。

/// 学習リクエスト JSON の `schema_version`（`contract.py::SCHEMA_VERSION`）。
pub const REQUEST_SCHEMA_VERSION: u32 = 1;

/// 学習リクエスト JSON ファイルの読み込み上限（バイト）。
/// `contract.py::limits.MAX_REQUEST_BYTES`。
pub const MAX_REQUEST_BYTES: usize = 1024 * 1024;

/// `label_order` の最小・最大件数。`limits.py::MIN_LABELS`・`MAX_LABELS`。
pub const MIN_LABELS: usize = 2;
pub const MAX_LABELS: usize = 1024;

/// 1 ラベルあたりの最大 UTF-8 バイト数。`limits.py::MAX_LABEL_BYTES`。
pub const MAX_LABEL_BYTES: usize = 256;

/// `max_bytes`（バイト入力の最大長）の許容範囲。
/// `limits.py::MIN_MAX_BYTES`・`MAX_MAX_BYTES`。
pub const MIN_MAX_BYTES: u32 = 1;
pub const MAX_MAX_BYTES: u32 = 4096;

/// `seed` の許容範囲。`limits.py::MIN_SEED`・`MAX_SEED`
/// （`mx.random.seed`・`numpy.random.default_rng` が受け付ける非負 32bit
/// 符号なし整数の範囲）。
pub const MIN_SEED: u32 = 0;
pub const MAX_SEED: u32 = u32::MAX;

/// 1 学習ジョブあたりの壁時計上限（秒）。`limits.py::MAX_TRAIN_WALL_SECONDS`。
pub const MAX_TRAIN_WALL_SECONDS: u32 = 3600;

/// 書き出しモデル上限の既定（40 MiB）。`limits.py::MAX_MODEL_BYTES`。表に無い kind もこの値に落とす。
pub const MAX_MODEL_BYTES: u64 = 40 * 1024 * 1024;

/// `qwen2_lora` の書き出しモデル上限（20 GiB。REQ-39・REQ-41・TASK-41.6-6・#582・#654）。
/// `limits.py::MAX_QWEN2_LORA_MODEL_BYTES` を写した値。7B（bf16 15,231 MB）の約 1.4 倍で、
/// ガード層 `MAX_PACKAGE_TOTAL_BYTES` と同値（オーナー判断 2026-10-25。証拠種別: 推定）。
pub const MAX_QWEN2_LORA_MODEL_BYTES: u64 = 20 * 1024 * 1024 * 1024;

/// 書き出しモデル上限の種類ごとの表。`limits.py::MAX_MODEL_BYTES_BY_KIND` と
/// 共有 fixture（`limits.json` の `max_model_bytes_by_kind`）で照合する。
pub const MAX_MODEL_BYTES_BY_KIND: [(&str, u64); 4] = [
    ("c1", MAX_MODEL_BYTES),
    ("c3", MAX_MODEL_BYTES),
    ("autoregressive", MAX_MODEL_BYTES),
    ("qwen2_lora", MAX_QWEN2_LORA_MODEL_BYTES),
];

/// `kind` の書き出しモデル上限。表に無い kind は最も厳しい [`MAX_MODEL_BYTES`]（fail-safe）。
pub fn max_model_bytes_for_kind(kind: &str) -> u64 {
    MAX_MODEL_BYTES_BY_KIND
        .iter()
        .find(|(k, _)| *k == kind)
        .map_or(MAX_MODEL_BYTES, |(_, v)| *v)
}

/// 1 学習ジョブあたりの RSS 上限（バイト）。`limits.py::MAX_TRAIN_RSS_BYTES`。
pub const MAX_TRAIN_RSS_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// qwen2_lora の学習 RSS の既定・上限（24 GiB）。`limits.py::MAX_QWEN2_LORA_TRAIN_RSS_BYTES`。
/// 根拠: 7B（Qwen2.5-7B-Instruct）の実機 PoC のピークは学習約 18.3 GB・書き出し 24.44 GB。
/// 24 GiB は Metal の推奨ワーキングセット 24.96 GiB を下回り、PoC 追補 2 で 7B に固定した値で、
/// 推論側 `FINETUNE_INFER_RSS_LIMIT_BYTES` と同じ。証拠種別: 実機（Apple M5・32 GiB の PoC）。
/// 上限緩和はオーナー判断 2026-11-04・#689。REQ-39・REQ-41。
pub const MAX_QWEN2_LORA_TRAIN_RSS_BYTES: u64 = 24 * 1024 * 1024 * 1024;

/// qwen2_lora の `config.batch_size` の上限。`limits.py::MAX_LORA_BATCH_SIZE`（CLI の `train --batch-size` の
/// 範囲 `1..=64` もこの値を使う。一致は `fixtures/train_contract/limits.json` で照合）。REQ-39・REQ-41・#689。
pub const MAX_QWEN2_LORA_BATCH_SIZE: u32 = 64;

/// `kind` ごとの学習 RSS の既定・上限。qwen2_lora のみ 24 GiB、他は [`MAX_TRAIN_RSS_BYTES`]。
/// `limits.py::max_train_rss_bytes_for_kind`。
pub fn max_train_rss_bytes_for_kind(kind: &str) -> u64 {
    if kind == "qwen2_lora" {
        MAX_QWEN2_LORA_TRAIN_RSS_BYTES
    } else {
        MAX_TRAIN_RSS_BYTES
    }
}

/// 学習結果（ワーカーの標準出力）の読み込み上限（バイト）。
/// `supervisor.py::_MAX_WORKER_STDOUT_BYTES`。
pub const MAX_RESULT_BYTES: usize = 1024 * 1024;

/// `device` に許可される値。`contract.py::_ALLOWED_DEVICES`。
pub const ALLOWED_DEVICES: [&str; 2] = ["cpu", "gpu"];

/// 成果物の `selector_version` に許可される値（`artifact.py::SELECTOR_VERSION`）。
/// 空文字列・未対応版の成功結果を検証済みとして受理しないための許可リスト
/// （REQ-39「完全性と版」）。値を追加する場合は
/// `artifact.py::SELECTOR_VERSION` の版付け方針と合わせて見直す。
pub const ALLOWED_SELECTOR_VERSIONS: [&str; 1] = ["0.1"];

/// [`crate::search::SearchInput::validation_inputs`]（validation 入力 1 件分）の合計バイト数の上限（REQ-39「資源の上限」）。
///
/// `SearchInput` は公開 API で、データ契約層（`crates/data`）を経由しない呼び出し元が直接値を渡せるため、`validate_input`（`crate::search`）が
/// 学習を始める前に（採点は学習ジョブの中で行うため。[`crate::search`] モジュール doc 参照）合計を検証する。
/// 1 件あたりの上限は `fandhe_edge_core::infer_input::MAX_INFER_INPUT_BYTES`（train・infer 共有）を使い、合計の上限は既存の定数が無いため本ファイルに新設した（承認事項）。
/// 値は `crates/data::leak::MAX_LEAK_CHECK_TOTAL_BYTES`（64 MiB）に揃える（`crates/train` は `crates/data` に依存しないため値のみ重複定義。crate 間依存の追加はユーザー承認事項）。
/// 64 MiB の妥当性（1 件 1 MiB の上限・[`fandhe_edge_eval::significance::MAX_EVAL_RECORDS`]〔100 万件〕との両立）は未検証で、承認事項として報告する。
///
/// `validation_record_ids`（1 件あたりの上限は [`fandhe_edge_core::judgment::MAX_INPUT_ID_BYTES`]）の合計上限にも流用する
/// （「1 つの `SearchInput` フィールドが保持できる合計バイト数」の共通の目安）。
///
/// 学習リクエスト JSON の `validation_inputs`（[`crate::request::ValidationInput`]）の合計（`id`＋`input`）上限にも同じ定数を使う。
/// ただしリクエスト JSON の内側を通るため実効上限は [`MAX_REQUEST_BYTES`]（1 MiB）で、本定数（64 MiB）より厳しい。
/// 1 リクエストで運べる validation 入力はおよそ 1 MiB 以内（短いレコードで数千件規模）で、1 件が 1 MiB ちょうどでも拒否される。
/// この差はオーナー判断で据え置いた（上限を緩めるなら `MAX_REQUEST_BYTES` の見直しが別途必要）。
pub const MAX_VALIDATION_INPUT_TOTAL_BYTES: usize = 64 * 1024 * 1024;

/// `validation_inputs` を含むリクエストの結果 JSON（`validation_predictions` を含む）の読み取り上限の**天井**（バイト）。
/// 実際の上限はリクエストごとに [`crate::request::validation_result_bytes_bound`] で正確に計算し（`TrainRequest::max_result_bytes`。許可するラベル・id から求める）、
/// 計算値が天井を超えるリクエストは学習を始める前に `limit_exceeded` で拒否する（固定の見積もりでは、エスケープで大きくなる許可済みラベルの結果を収容できない）。
/// したがって受理されたリクエストの正常な結果が上限で弾かれることはない。
/// `validation_inputs` を持たないリクエストの結果には [`MAX_RESULT_BYTES`]（1 MiB）を使う。Python 側の対応は `limits.py::MAX_RESULT_BYTES_WITH_VALIDATION`。
///
/// 値 64 MiB は [`MAX_VALIDATION_INPUT_TOTAL_BYTES`] と同じで、新しい桁を増やさない
/// （根拠: 仮置き。実用上の validation 件数・ラベル長は、この天井の内側に収まる
/// ことをテストで確認している。ただし制御文字だけの最長ラベルと多数の短い入力の
/// 組み合わせは拒否されうる）。
pub const MAX_RESULT_BYTES_WITH_VALIDATION: usize = 64 * 1024 * 1024;
/// 学習ワーカーの標準エラー出力（stderr）の保持上限（バイト）。REQ-39
/// 「資源の上限」（#178）。`_worker` は supervisor の stderr を継承する
/// （`supervisor.py::_spawn_worker_and_finalize`）ため、Rust 側 stderr
/// パイプの書き手は supervisor 自身と `_worker` の両方になりうる。stdout
/// （[`MAX_RESULT_BYTES`]。契約上の結果 JSON）とは別に、診断用途の stderr
/// にも無制限の保持を許さないための独立した上限を設ける。先頭から保持し、
/// 超過分は読み捨てる（`crates/train/src/process.rs`）。
pub const MAX_WORKER_STDERR_BYTES: usize = 64 * 1024;

/// Rust 側の壁時計締め切りに足す猶予（秒）。REQ-34・REQ-39。
///
/// `supervisor.py`（内側監視者）は `_worker` を別セッション・別プロセスグループ（W）で起動し（`start_new_session=True`）、内側の壁時計・RSS
/// タイムアウトでは自身が `killpg(W)` で掃除する。外側締め切りは、supervisor が `time_limit_seconds` 超過を検出してから内側の後始末
/// （`killpg`・`ps` 呼び出し・reader スレッドの回収等）を終えるまでの時間を確実に上回る必要がある（さもないと後始末中の supervisor を早期に打ち切る）。
///
/// 外側締め切りで supervisor を `SIGKILL` しても `_worker` は孤児として残らない: `_worker` は起動直後から「lifeline」（supervisor が握る pipe の書き込み端）を
/// 監視し、supervisor の終了時にカーネルが書き込み端を閉じるため必ず EOF を観測して自己終了する（`supervisor.py` モジュール docstring「lifeline」節。
/// Rust 側のプロセスグループ管理は採らない）。
///
/// 内訳（`supervisor.py` の定数から算出し、緩めない）: 内側の猶予 `_TIME_LIMIT_GRACE_SECONDS`（5 秒）＋ `ps` 呼び出しのタイムアウト（5 秒。
/// macOS は libproc を直接呼ぶため実際には生じないが、macOS 以外の経路のため見積もりは変えない）＋ kill 後の `proc.wait()` 上限（10 秒）
/// ＋ reader スレッドの join 上限（10 秒＋5 秒）＝ 35 秒に、起動・OS の後始末の余裕を加えて 60 秒とする。
///
/// 既定値（`time_limit_seconds` = [`MAX_TRAIN_WALL_SECONDS`] = 3600 秒）では外側締め切りは 3660 秒となり、字義どおりの
/// 「3600 秒を超えない」から猶予分だけ外れる（孤児プロセスを残さないことを優先する設計判断）。
pub const SUPERVISOR_SHUTDOWN_GRACE_SECONDS: u32 = 60;

/// 協調キャンセルで、supervisor が自ら後始末して終了するのを待つ猶予（秒）。
/// REQ-34・REQ-39（TASK-34.1-2・#145）。
///
/// キャンセル時、Rust 側は supervisor の `stdin`（キャンセル用パイプ）を閉じ、
/// supervisor が worker の停止（`killpg` → 回収。`wait` の上限 10 秒）と予約の
/// 解放・結果 JSON の出力を終えて自ら終了するのを、この猶予まで待つ。上限は
/// `supervisor.py::_terminate_and_reap` の `wait(timeout=10)` に、予約解放と JSON
/// 出力の時間を加えた値を上回る 15 秒とする。猶予を超えたら従来どおり `SIGKILL`
/// にフォールバックする（無限待ちを作らない）。壁時計の期限は常にこの猶予より
/// 優先し、`SIGKILL` 経路の回収待ち（5 秒）が壁時計の内側に収まるよう、待ちを
/// 壁時計の期限から遡って切り詰める（`crates/train/src/process.rs`）。
///
/// Rust 側固有の値で、学習ワーカー側に対応する定数は無い（共有 fixture の対象外）。
/// 暫定値で、実機での測定に基づく見直しは別途。
pub const COOPERATIVE_CANCEL_GRACE_SECONDS: u32 = 15;

/// ジョブ記録（`job.json`）の読み込み上限（バイト。REQ-34・REQ-39・TASK-34.2）。
/// 記録は状態・時刻・失敗内訳だけの数百バイトの JSON（データ本文を含まない）で、
/// 想定の 100 倍以上の余裕を持たせつつ、状態確認が巨大ファイルを読まないための上限。
/// Rust 側固有の値で、学習ワーカー側に対応する単一真実源を持たない。
pub const MAX_JOB_RECORD_BYTES: usize = 64 * 1024;
