//! JSONL 形式の学習・評価データを検査する（REQ-16・TASK-16.1-1・TASK-16.1-2）。
//! CLI の `inspect` 工程（`stages::inspect`）が、ガード層を通過済みの JSONL 本文を渡して呼ぶ。
//! [`inspect_records`] は型・必須項目・ラベル enum の検査と妥当なレコードの抽出を行い、件数集計は
//! [`crate::report`] が行って [`InspectOutcome::report`] に格納する（TASK-16.1-2）。
//! - データ本文・識別子を転記しない: [`RecordAnomaly`] は `id`・`input`・`output` の値を保持せず、位置は
//!   行番号・フィールド名・JSON 型名だけで示す（`.claude/rules/security.md`）。`id`・`output.intent` には個人情報・
//!   機密情報が混入しうるため、検証に失敗した値もその一部も [`RecordAnomaly`]・[`AnomalyCode`] へ格納しない
//!   （CLI/MCP がそのままログ・Issue へ出す用途を想定）。同一 `id` は行番号（[`AnomalyCode::DuplicateId`] の
//!   `first_line`）で対応づける。検証を通過した [`ValidRecord`] は対象外。
//! - 重複 JSON キー（REQ-16）: `serde_json::Value` は同一キーを後勝ちで潰すため、パース成功後に生テキストの
//!   key/value ペア数とパース後の木のエントリ数を突き合わせ（[`crate::json_keys`]。[`crate::eval_input`]（REQ-23）と共有。
//!   任意の深さを検出）、食い違えば [`AnomalyCode::DuplicateKey`] を記録して `valid_records` から除外する。
//!   検出後の扱いはモジュールごとに異なる（本モジュールは除外して継続、[`crate::eval_input`] は全体停止）。
//! - 残存リスク（ガード層の責務）: `serde_json` の既定再帰上限（128）により深いネストは [`AnomalyCode::MalformedJson`]
//!   で止まる（`deeply_nested_json_is_rejected_before_stack_overflow` が 200 段で実測。証拠種別: テストハーネス）が、この上限は実装詳細で
//!   本 crate は保証しない。サイズ・ネスト深さの上限（REQ-39）はガード層が担う。

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::json_keys::has_duplicate_key;
use crate::report::{self, InspectReport};

/// `inspect_records` の異常種別（本 crate の内部語彙）。
///
/// CLI が最終的に出力する `code`/`message`（REQ-21・TASK-21.1・TASK-33.2）とは
/// 別に決まる、検査ロジック内部の分類である。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnomalyCode {
    /// 行が JSON として解釈できなかった（PoC-9 `evaluator/records.py` の
    /// `InputFileError("malformed_json", ...)` を踏襲）。
    MalformedJson,
    /// JSON としては解釈できたが object（レコード）ではなかった
    /// （PoC-9 `InputFileError("malformed_record", ...)` を踏襲）。
    MalformedRecord,
    /// 必須フィールドが存在しない。
    MissingField,
    /// フィールドは存在するが期待した JSON 型と異なる。
    TypeMismatch {
        expected: &'static str,
        actual: &'static str,
    },
    /// 文字列フィールドが空文字列（`""`）だった（`id`・`input`・`group_id`
    /// （存在する場合）が対象。空文字列は分割・ハッシュ・突き合わせの
    /// キーとして機能しないため、型は正しくても不正な値として扱う。
    /// 空文字列の `id` はこのレコード自体を無効にする（`valid_records` から
    /// 除外し、`id` の重複検出（[`AnomalyCode::DuplicateId`]）の対象にも
    /// しない。空 `id` はそもそも突き合わせのキーになり得ないため）。
    EmptyValue,
    /// `output.intent` が有効なラベル ID 集合に含まれない。
    /// 未知のラベル値そのものは保持しない（上記モジュール doc の
    /// 「データ本文・識別子を転記しない」参照）。位置特定は [`RecordAnomaly::line`]・[`RecordAnomaly::field`]
    /// （`"output.intent"`）で行う。
    UnknownLabel,
    /// `id` が既出の行と重複している。初出行（`first_line`）は `valid_records`
    /// に残る場合があるが、2 回目以降の出現は `valid_records` から除外される
    /// （`id` の一意性は分割・ハッシュ・突き合わせのキーとしての契約のため）。
    DuplicateId { first_line: usize },
    /// レコード内（トップレベルまたは `output` 等のネスト先）に同一キーが
    /// 複数回出現した（例: `{"id":1,"id":"r1",...}`）。`serde_json::Value` への
    /// パースはオブジェクトを `Map` へ挿入する際に後勝ちで上書きするため、
    /// 重複キー自体は検出せず素通りする。これを個別に検出しないと、
    /// 不正な重複キーを持つ行が型・enum 検査をすり抜けて `valid_records` へ
    /// 混入する（REQ-16）。
    DuplicateKey,
}

impl AnomalyCode {
    /// CLI 等の上位層が機械判定に使う内部コード文字列を返す。
    pub fn code(&self) -> &'static str {
        match self {
            AnomalyCode::MalformedJson => "malformed_json",
            AnomalyCode::MalformedRecord => "malformed_record",
            AnomalyCode::MissingField => "missing_field",
            AnomalyCode::TypeMismatch { .. } => "type_mismatch",
            AnomalyCode::EmptyValue => "empty_value",
            AnomalyCode::UnknownLabel => "unknown_label",
            AnomalyCode::DuplicateId { .. } => "duplicate_id",
            AnomalyCode::DuplicateKey => "duplicate_key",
        }
    }
}

/// 1 レコードで検出された 1 件の異常。
///
/// レコード本文（`input`・`output` の実値）は保持しない（上記モジュール doc 参照）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordAnomaly {
    /// 1 始まりの行番号。異常のあったレコードの特定はこの行番号のみで行う
    /// （`id` 等の生値は保持しない。上記モジュール doc 参照）。
    pub line: usize,
    /// 異常が生じたフィールド名（`"id"`・`"input"`・`"output"`・`"output.intent"`・
    /// `"tags"`・`"tags[]"`・`"group_id"`・レコード自体を指す `"<record>"`）。
    pub field: &'static str,
    pub code: AnomalyCode,
}

/// 型・必須項目・ラベル enum の検査を通過した 1 レコード。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidRecord {
    /// 1 始まりの行番号。
    pub line: usize,
    pub id: String,
    pub input: String,
    /// `output.intent` の値。
    pub label_id: String,
    /// `output` オブジェクト全体を、キーを整列した JSON 文字列にしたもの
    /// （[`crate::report`] の `unique_outputs` 集計専用。PoC-9
    /// `evaluator/inspect.py` の `_record_output_str`〔`json.dumps(out,
    /// sort_keys=True)`〕に相当。workspace の `serde_json` は
    /// `preserve_order` feature を有効にしていない〔`Cargo.lock` に
    /// `indexmap` が無い〕ため、`Value::to_string()` はオブジェクトの
    /// キーを整列済みで出力する。この前提が崩れると
    /// `output_key_is_independent_of_raw_json_key_order` が検知する）。
    pub output_key: String,
    /// `output` を元のキー順のまま compact JSON にしたもの。キー順違いで input に混入した
    /// 正解 JSON の検出に使う（REQ-16・PoC-9 A-10。[`crate::consistency::gold_serializations`]）。
    pub output_original: String,
    pub tags: Option<Vec<String>>,
    pub group_id: Option<String>,
}

/// [`inspect_records`] の結果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectOutcome {
    /// 行番号順（入力順）に並んだ異常一覧。
    pub anomalies: Vec<RecordAnomaly>,
    /// 行番号順（入力順）に並んだ妥当なレコード一覧。
    pub valid_records: Vec<ValidRecord>,
    /// 件数・ラベル別集計レポート（REQ-16・TASK-16.1-2）。
    /// `valid_records` のみを集計対象とし、異常を出した行は含めない
    /// （[`crate::report`] モジュール doc 参照）。
    pub report: InspectReport,
}

/// 有効なラベル ID の集合が空であることを示すエラー。
///
/// ラベル定義が欠けている場合の `missing_labels` の扱いは TASK-15.4（#35）が
/// 定義するため、本関数はここでは判定せず、空集合が渡された場合は
/// 検査自体を行わずに呼び出し側へエラーとして返す。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmptyLabelSet;

/// JSON の値の型名（`"null"`|`"bool"`|`"number"`|`"string"`|`"array"`|`"object"`）を返す。
fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// 1 行 1 JSON（JSONL）の本文を検査する。
///
/// ファイル読み込み・サイズ上限（REQ-39）はガード層／CLI 側の責務であり、
/// 本関数は既に読み込み済みの本文だけを受け取る（モジュール doc 参照）。
///
/// # 挙動
///
/// - `valid_label_ids` が空集合なら検査せず [`EmptyLabelSet`] を返す
/// - 前後空白を除去して空の行は異常にせず読み飛ばす（行番号は空行も含めて進める）
/// - JSON パース失敗は [`AnomalyCode::MalformedJson`]、object でなければ
///   [`AnomalyCode::MalformedRecord`] を記録して次の行へ進む
/// - トップレベルまたはネスト先に同一キーが複数回出現した行は [`AnomalyCode::DuplicateKey`]
///   を記録し、個々のフィールド検査をせず次の行へ進む（モジュール doc 参照。REQ-16）
/// - `id`・`input`・`group_id`（存在する場合）が空文字列なら [`AnomalyCode::EmptyValue`]。
///   空の `id` は突き合わせのキーになり得ないため [`AnomalyCode::DuplicateId`] の対象にしない
/// - 1 レコードの複数の異常はまとめて報告する（先頭の異常で打ち切らない）
/// - 同一 `id`（空文字列を除く）の 2 回目以降は [`AnomalyCode::DuplicateId`] を記録して
///   `valid_records` から除外し、`id` の一意性を保つ（初出は他に異常が無ければ残る）
/// - `anomalies`・`valid_records` は入力の行順（`HashMap`/`HashSet` を使わず決定的）
pub fn inspect_records(
    content: &str,
    valid_label_ids: &BTreeSet<String>,
) -> Result<InspectOutcome, EmptyLabelSet> {
    if valid_label_ids.is_empty() {
        return Err(EmptyLabelSet);
    }

    let mut anomalies = Vec::new();
    let mut valid_records = Vec::new();
    // id の初出行を記録する。並列化されないため BTreeMap で決定的な順序を保つ。
    let mut seen_ids: BTreeMap<String, usize> = BTreeMap::new();
    // 件数集計（TASK-16.1-2）向け。空行を除く行数をループ内で数える。
    // 「1 件以上の異常を出した行の数」（`InspectReport::anomalous_rows`）は
    // ここでは数えない。非空行は本ループの末尾で必ず `valid_records` に残る
    // （異常 0 件）か 1 件以上の異常を出すかのいずれか一方に分類されるため、
    // `total_rows - valid_records.len()` として [`crate::report::summarize`]
    // 側で導出できる（1 行が複数の異常を出しても行数としては 1 回だけ数える
    // 導出になる）。
    let mut total_rows = 0usize;

    for (idx, raw_line) in content.lines().enumerate() {
        let line = idx + 1;
        if raw_line.trim().is_empty() {
            continue;
        }
        total_rows += 1;

        let value: Value = match serde_json::from_str(raw_line) {
            Ok(value) => value,
            Err(_) => {
                anomalies.push(RecordAnomaly {
                    line,
                    field: "<record>",
                    code: AnomalyCode::MalformedJson,
                });
                continue;
            }
        };

        let Some(record) = value.as_object() else {
            anomalies.push(RecordAnomaly {
                line,
                field: "<record>",
                code: AnomalyCode::MalformedRecord,
            });
            continue;
        };

        // 重複 JSON キーの検出（モジュール doc の「重複 JSON キー」参照）。
        // パース後の木では後勝ちで潰れているため、生テキストの key/value 区切り数と
        // 突き合わせて初めて検出できる。検出した行は個々のフィールド検査に進まず、
        // レコード全体を無効として次の行へ進む（MalformedRecord と同じ扱い）。
        if has_duplicate_key(raw_line, &value) {
            anomalies.push(RecordAnomaly {
                line,
                field: "<record>",
                code: AnomalyCode::DuplicateKey,
            });
            continue;
        }

        let mut record_has_error = false;

        // id: 必須・string。
        let id_opt: Option<String> = match record.get("id") {
            None => {
                anomalies.push(RecordAnomaly {
                    line,
                    field: "id",
                    code: AnomalyCode::MissingField,
                });
                record_has_error = true;
                None
            }
            Some(v) => match v.as_str() {
                Some("") => {
                    anomalies.push(RecordAnomaly {
                        line,
                        field: "id",
                        code: AnomalyCode::EmptyValue,
                    });
                    record_has_error = true;
                    None
                }
                Some(s) => Some(s.to_string()),
                None => {
                    anomalies.push(RecordAnomaly {
                        line,
                        field: "id",
                        code: AnomalyCode::TypeMismatch {
                            expected: "string",
                            actual: json_type_name(v),
                        },
                    });
                    record_has_error = true;
                    None
                }
            },
        };

        // input: 必須・string（本文＝データそのもの。ログ等へ転記しない）。
        let input_opt: Option<String> = match record.get("input") {
            None => {
                anomalies.push(RecordAnomaly {
                    line,
                    field: "input",
                    code: AnomalyCode::MissingField,
                });
                record_has_error = true;
                None
            }
            Some(v) => match v.as_str() {
                Some("") => {
                    anomalies.push(RecordAnomaly {
                        line,
                        field: "input",
                        code: AnomalyCode::EmptyValue,
                    });
                    record_has_error = true;
                    None
                }
                Some(s) => Some(s.to_string()),
                None => {
                    anomalies.push(RecordAnomaly {
                        line,
                        field: "input",
                        code: AnomalyCode::TypeMismatch {
                            expected: "string",
                            actual: json_type_name(v),
                        },
                    });
                    record_has_error = true;
                    None
                }
            },
        };

        // output: 必須・object。output.intent: 必須・string・有効ラベル集合に含まれること。
        // `output_key` は `output` オブジェクト全体の正準化文字列
        // （[`ValidRecord::output_key`] doc を参照。`unique_outputs` 集計専用で、
        // ここで `v.to_string()` を先取りしておく（`intent` の検証に成功した
        // ときのみ `label_id_opt` へ載せる）。
        let label_id_opt: Option<(String, String)> = match record.get("output") {
            None => {
                anomalies.push(RecordAnomaly {
                    line,
                    field: "output",
                    code: AnomalyCode::MissingField,
                });
                record_has_error = true;
                None
            }
            Some(v) => match v.as_object() {
                None => {
                    anomalies.push(RecordAnomaly {
                        line,
                        field: "output",
                        code: AnomalyCode::TypeMismatch {
                            expected: "object",
                            actual: json_type_name(v),
                        },
                    });
                    record_has_error = true;
                    None
                }
                Some(output) => match output.get("intent") {
                    None => {
                        anomalies.push(RecordAnomaly {
                            line,
                            field: "output.intent",
                            code: AnomalyCode::MissingField,
                        });
                        record_has_error = true;
                        None
                    }
                    Some(intent_value) => match intent_value.as_str() {
                        None => {
                            anomalies.push(RecordAnomaly {
                                line,
                                field: "output.intent",
                                code: AnomalyCode::TypeMismatch {
                                    expected: "string",
                                    actual: json_type_name(intent_value),
                                },
                            });
                            record_has_error = true;
                            None
                        }
                        Some(intent) => {
                            if valid_label_ids.contains(intent) {
                                Some((intent.to_string(), v.to_string()))
                            } else {
                                anomalies.push(RecordAnomaly {
                                    line,
                                    field: "output.intent",
                                    code: AnomalyCode::UnknownLabel,
                                });
                                record_has_error = true;
                                None
                            }
                        }
                    },
                },
            },
        };

        // tags: 任意。存在する場合のみ array であること・各要素が string であることを検査する。
        let tags_opt: Option<Vec<String>> = match record.get("tags") {
            None => None,
            Some(v) => match v.as_array() {
                None => {
                    anomalies.push(RecordAnomaly {
                        line,
                        field: "tags",
                        code: AnomalyCode::TypeMismatch {
                            expected: "array",
                            actual: json_type_name(v),
                        },
                    });
                    record_has_error = true;
                    None
                }
                Some(arr) => {
                    let mut tags = Vec::with_capacity(arr.len());
                    let mut ok = true;
                    for element in arr {
                        match element.as_str() {
                            Some(s) => tags.push(s.to_string()),
                            None => {
                                anomalies.push(RecordAnomaly {
                                    line,
                                    field: "tags[]",
                                    code: AnomalyCode::TypeMismatch {
                                        expected: "string",
                                        actual: json_type_name(element),
                                    },
                                });
                                ok = false;
                            }
                        }
                    }
                    record_has_error = record_has_error || !ok;
                    if ok { Some(tags) } else { None }
                }
            },
        };

        // group_id: 任意。存在する場合のみ string であることを検査する。
        // 欠如を異常としない根拠は PoC-9 evaluator/inspect.py の find_cross_group
        // （group_id が無い行を素通りする）。必須化・自動算出は TASK-17.1 の検討事項。
        let group_id_opt: Option<String> = match record.get("group_id") {
            None => None,
            Some(v) => match v.as_str() {
                Some("") => {
                    anomalies.push(RecordAnomaly {
                        line,
                        field: "group_id",
                        code: AnomalyCode::EmptyValue,
                    });
                    record_has_error = true;
                    None
                }
                Some(s) => Some(s.to_string()),
                None => {
                    anomalies.push(RecordAnomaly {
                        line,
                        field: "group_id",
                        code: AnomalyCode::TypeMismatch {
                            expected: "string",
                            actual: json_type_name(v),
                        },
                    });
                    record_has_error = true;
                    None
                }
            },
        };

        // 重複 id の検出。id の一意性は後続処理（分割・ハッシュ・突き合わせ）の
        // キーとしての契約の一部であるため、2 回目以降の出現は record_has_error を
        // 立てて valid_records から除外する（初出の行は他に異常が無ければ残る）。
        // これにより valid_records 内で id が重複することはない。
        //
        // seen_ids へ登録するのはこの時点まで他に異常が無いレコード（other_fields_ok）
        // に限る。無効な初出レコード（input 欠落等で record_has_error が既に立っている）
        // の id を登録すると、後続の同一 id を持つ妥当なレコードまで DuplicateId として
        // valid_records から誤って除外してしまうため（REQ-16）。
        let other_fields_ok = !record_has_error;
        if let Some(ref id) = id_opt {
            match seen_ids.get(id) {
                Some(&first_line) => {
                    anomalies.push(RecordAnomaly {
                        line,
                        field: "id",
                        code: AnomalyCode::DuplicateId { first_line },
                    });
                    record_has_error = true;
                }
                None => {
                    if other_fields_ok {
                        seen_ids.insert(id.clone(), line);
                    }
                }
            }
        }

        if !record_has_error
            && let (Some(id), Some(input), Some((label_id, output_key))) =
                (id_opt, input_opt, label_id_opt)
        {
            // 検査済みの行から `output` だけを元のキー順で読み直す（上限は上のパースと同じ深さ）。
            #[derive(serde::Deserialize)]
            struct OutputOnly {
                output: crate::consistency::OrderedJson,
            }
            let output_original = serde_json::from_str::<OutputOnly>(raw_line)
                .map(|o| o.output.compact())
                .unwrap_or_else(|_| output_key.clone());
            valid_records.push(ValidRecord {
                line,
                id,
                input,
                label_id,
                output_key,
                output_original,
                tags: tags_opt,
                group_id: group_id_opt,
            });
        }
    }

    let report = report::summarize(total_rows, &valid_records, valid_label_ids);

    Ok(InspectOutcome {
        anomalies,
        valid_records,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(values: &[&str]) -> BTreeSet<String> {
        values.iter().map(|s| s.to_string()).collect()
    }

    /// REQ-16 正常系: clean データで誤検出が 0 件であること。
    #[test]
    fn clean_records_produce_no_anomalies() {
        let content = "\
{\"id\":\"r1\",\"input\":\"hello\",\"output\":{\"intent\":\"tier-s__low\"}}
{\"id\":\"r2\",\"input\":\"world\",\"output\":{\"intent\":\"tier-s__high\"},\"tags\":[\"a\",\"b\"],\"group_id\":\"g1\"}";
        let valid = labels(&["tier-s__low", "tier-s__high"]);

        let outcome = inspect_records(content, &valid).expect("valid_label_ids は空でない");

        assert!(outcome.anomalies.is_empty());
        assert_eq!(outcome.valid_records.len(), 2);
        assert_eq!(
            outcome.valid_records[0],
            ValidRecord {
                line: 1,
                id: "r1".to_string(),
                input: "hello".to_string(),
                label_id: "tier-s__low".to_string(),
                output_key: "{\"intent\":\"tier-s__low\"}".to_string(),
                output_original: "{\"intent\":\"tier-s__low\"}".to_string(),
                tags: None,
                group_id: None,
            }
        );
        assert_eq!(
            outcome.valid_records[1],
            ValidRecord {
                line: 2,
                id: "r2".to_string(),
                input: "world".to_string(),
                label_id: "tier-s__high".to_string(),
                output_key: "{\"intent\":\"tier-s__high\"}".to_string(),
                output_original: "{\"intent\":\"tier-s__high\"}".to_string(),
                tags: Some(vec!["a".to_string(), "b".to_string()]),
                group_id: Some("g1".to_string()),
            }
        );
    }

    /// REQ-16・TASK-16.1-2: `output` オブジェクトのキー出現順が生 JSON 上で
    /// 異なっていても、`output_key` は同じ正準化文字列になること
    /// （[`ValidRecord::output_key`] doc「`preserve_order` feature 未使用の
    /// 前提が崩れるとこのテストが検知する」の実体）。`summarize` へ
    /// 直接ハードコードした `output_key` を渡すのではなく、
    /// `record.get("output")`（生テキストの `serde_json::Value`）から
    /// `output_key` を生成する `inspect_records` を通すことで、実際のキー順
    /// 依存が回帰した場合に検知できるようにしている。
    #[test]
    fn output_key_is_independent_of_raw_json_key_order() {
        let content = "\
{\"id\":\"r1\",\"input\":\"in1\",\"output\":{\"intent\":\"x\",\"arguments\":{\"p\":1}}}
{\"id\":\"r2\",\"input\":\"in2\",\"output\":{\"arguments\":{\"p\":1},\"intent\":\"x\"}}";
        let valid = labels(&["x"]);

        let outcome = inspect_records(content, &valid).expect("valid_label_ids は空でない");

        assert!(outcome.anomalies.is_empty());
        assert_eq!(outcome.valid_records.len(), 2);
        assert_eq!(
            outcome.valid_records[0].output_key, outcome.valid_records[1].output_key,
            "output オブジェクトのキー出現順が異なるだけで output_key が食い違ってはならない"
        );
        assert_eq!(
            outcome.report.unique_outputs, 1,
            "同じ output を意味の同じキー順違いは 1 件として集計されること"
        );
    }

    /// REQ-16・PoC-9 A-10: `output_original` は元のキー順を保ち、`output_key` は整列される。
    #[test]
    fn output_original_keeps_raw_key_order() {
        let raw = r#"{"id":"r1","input":"x","output":{"intent":"tier-s__low","arguments":{"z":1,"a":[2,{"y":"s","b":null}]}}}"#;
        let outcome = inspect_records(raw, &labels(&["tier-s__low"])).expect("labels");
        let r = &outcome.valid_records[0];
        assert_eq!(
            r.output_original,
            r#"{"intent":"tier-s__low","arguments":{"z":1,"a":[2,{"y":"s","b":null}]}}"#
        );
        assert_eq!(
            r.output_key,
            r#"{"arguments":{"a":[2,{"b":null,"y":"s"}],"z":1},"intent":"tier-s__low"}"#
        );
    }

    #[test]
    fn missing_id_is_reported() {
        let content = "{\"input\":\"x\",\"output\":{\"intent\":\"ok\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "id",
                code: AnomalyCode::MissingField,
            }]
        );
        assert!(outcome.valid_records.is_empty());
    }

    #[test]
    fn numeric_id_is_type_mismatch() {
        let content = "{\"id\":1,\"input\":\"x\",\"output\":{\"intent\":\"ok\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "id",
                code: AnomalyCode::TypeMismatch {
                    expected: "string",
                    actual: "number",
                },
            }]
        );
    }

    #[test]
    fn missing_input_is_reported() {
        let content = "{\"id\":\"r1\",\"output\":{\"intent\":\"ok\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "input",
                code: AnomalyCode::MissingField,
            }]
        );
    }

    #[test]
    fn output_not_object_skips_intent_check() {
        let content = "{\"id\":\"r1\",\"input\":\"x\",\"output\":\"not-an-object\"}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        // output.intent 由来の異常が重複して出ないこと（1 件のみ）。
        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "output",
                code: AnomalyCode::TypeMismatch {
                    expected: "object",
                    actual: "string",
                },
            }]
        );
    }

    #[test]
    fn missing_intent_is_reported() {
        let content = "{\"id\":\"r1\",\"input\":\"x\",\"output\":{}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "output.intent",
                code: AnomalyCode::MissingField,
            }]
        );
    }

    /// 回帰確認: 未知のラベル値そのものは
    /// `RecordAnomaly`/`AnomalyCode` のどこにも保持されないこと。
    #[test]
    fn unknown_label_is_reported_without_raw_value() {
        let content = "{\"id\":\"r1\",\"input\":\"x\",\"output\":{\"intent\":\"nope\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "output.intent",
                code: AnomalyCode::UnknownLabel,
            }]
        );
        assert!(outcome.valid_records.is_empty());
    }

    #[test]
    fn tags_not_array_is_type_mismatch() {
        let content =
            "{\"id\":\"r1\",\"input\":\"x\",\"output\":{\"intent\":\"ok\"},\"tags\":\"x\"}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "tags",
                code: AnomalyCode::TypeMismatch {
                    expected: "array",
                    actual: "string",
                },
            }]
        );
    }

    #[test]
    fn tags_element_type_mismatch() {
        let content =
            "{\"id\":\"r1\",\"input\":\"x\",\"output\":{\"intent\":\"ok\"},\"tags\":[\"a\",1]}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "tags[]",
                code: AnomalyCode::TypeMismatch {
                    expected: "string",
                    actual: "number",
                },
            }]
        );
        assert!(outcome.valid_records.is_empty());
    }

    #[test]
    fn group_id_type_mismatch() {
        let content =
            "{\"id\":\"r1\",\"input\":\"x\",\"output\":{\"intent\":\"ok\"},\"group_id\":1}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "group_id",
                code: AnomalyCode::TypeMismatch {
                    expected: "string",
                    actual: "number",
                },
            }]
        );
    }

    #[test]
    fn missing_group_id_is_not_an_anomaly() {
        let content = "{\"id\":\"r1\",\"input\":\"x\",\"output\":{\"intent\":\"ok\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert!(outcome.anomalies.is_empty());
        assert_eq!(outcome.valid_records.len(), 1);
        assert_eq!(outcome.valid_records[0].group_id, None);
    }

    /// 回帰確認: 重複 `id` の 2 回目以降の出現は
    /// `valid_records` から除外され、`id` の一意性が保たれること。
    #[test]
    fn duplicate_id_is_reported_and_excluded_from_valid_records() {
        let content = "\
{\"id\":\"r1\",\"input\":\"a\",\"output\":{\"intent\":\"ok\"}}
{\"id\":\"r1\",\"input\":\"b\",\"output\":{\"intent\":\"ok\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 2,
                field: "id",
                code: AnomalyCode::DuplicateId { first_line: 1 },
            }]
        );
        // 初出（1 行目）のみ valid_records に残り、重複（2 行目）は除外される。
        assert_eq!(outcome.valid_records.len(), 1);
        assert_eq!(outcome.valid_records[0].line, 1);
        assert_eq!(outcome.valid_records[0].input, "a".to_string());
    }

    /// 回帰確認: `input` 欠落等で
    /// 無効な初出レコードの `id` を `seen_ids` へ登録してはならない。登録すると
    /// 後続の同一 `id` を持つ妥当なレコードまで `DuplicateId` として誤って
    /// `valid_records` から除外され、REQ-16 の妥当なレコード抽出を壊す。
    #[test]
    fn invalid_first_record_id_does_not_block_later_valid_record_with_same_id() {
        let content = "\
{\"id\":\"r1\",\"output\":{\"intent\":\"ok\"}}
{\"id\":\"r1\",\"input\":\"b\",\"output\":{\"intent\":\"ok\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        // 1 行目は input 欠落で無効（MissingField 相当）であり、DuplicateId は
        // 発生しない（2 行目は妥当なレコードとして残るべきである）。
        assert!(
            outcome
                .anomalies
                .iter()
                .all(|a| !matches!(a.code, AnomalyCode::DuplicateId { .. })),
            "無効な初出レコードの id が重複判定に使われてはならない: {:?}",
            outcome.anomalies
        );
        assert_eq!(outcome.valid_records.len(), 1);
        assert_eq!(outcome.valid_records[0].line, 2);
        assert_eq!(outcome.valid_records[0].id, "r1".to_string());
        assert_eq!(outcome.valid_records[0].input, "b".to_string());
    }

    #[test]
    fn malformed_json_line_is_reported() {
        let content = "{not json";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "<record>",
                code: AnomalyCode::MalformedJson,
            }]
        );
    }

    #[test]
    fn malformed_record_non_object_is_reported() {
        let content = "[1,2,3]";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "<record>",
                code: AnomalyCode::MalformedRecord,
            }]
        );
    }

    #[test]
    fn blank_lines_are_skipped_silently() {
        let content = "\n   \n{\"id\":\"r1\",\"input\":\"x\",\"output\":{\"intent\":\"ok\"}}\n\n";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert!(outcome.anomalies.is_empty());
        assert_eq!(outcome.valid_records.len(), 1);
        // 行番号のカウントは空行も含めて進む（3 行目が有効レコード）。
        assert_eq!(outcome.valid_records[0].line, 3);
    }

    #[test]
    fn empty_label_set_is_rejected() {
        let content = "{\"id\":\"r1\",\"input\":\"x\",\"output\":{\"intent\":\"ok\"}}";
        let empty: BTreeSet<String> = BTreeSet::new();

        let result = inspect_records(content, &empty);

        assert_eq!(result, Err(EmptyLabelSet));
    }

    /// 検証に失敗した `output.intent` の生値（極端に長い文字列）が
    /// `RecordAnomaly`/`AnomalyCode` のどこにも伝播しないこと（P0 修正の回帰確認）。
    #[test]
    fn unknown_label_raw_value_never_reaches_diagnostics() {
        let long_label = "x".repeat(500);
        let content =
            format!("{{\"id\":\"r1\",\"input\":\"x\",\"output\":{{\"intent\":\"{long_label}\"}}}}");
        let valid = labels(&["ok"]);

        let outcome = inspect_records(&content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "output.intent",
                code: AnomalyCode::UnknownLabel,
            }]
        );
    }

    /// 長い `id`（学習・評価データ利用者が自由に設定する値）が重複しても、
    /// その生値が `RecordAnomaly` に伝播しないこと（P0 修正の回帰確認）。
    /// `ValidRecord` 側は検証を通過した実値をそのまま保持する。
    #[test]
    fn duplicate_id_raw_value_never_reaches_diagnostics() {
        let long_id = "y".repeat(500);
        let content = format!(
            "{{\"id\":\"{long_id}\",\"input\":\"a\",\"output\":{{\"intent\":\"ok\"}}}}\n\
             {{\"id\":\"{long_id}\",\"input\":\"b\",\"output\":{{\"intent\":\"ok\"}}}}"
        );
        let valid = labels(&["ok"]);

        let outcome = inspect_records(&content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 2,
                field: "id",
                code: AnomalyCode::DuplicateId { first_line: 1 },
            }]
        );
        // 初出のみ valid_records に残り、実値（分割・突き合わせのキー）を保持する。
        assert_eq!(outcome.valid_records.len(), 1);
        assert_eq!(outcome.valid_records[0].id, long_id);
    }

    /// 200 段ネストした JSON は、スタックオーバーフローより先に
    /// serde_json のパースエラーとして `MalformedJson` になること
    /// （証拠種別: テストハーネス。モジュール doc の「残存リスク」参照）。
    #[test]
    fn deeply_nested_json_is_rejected_before_stack_overflow() {
        const DEPTH: usize = 200;
        let opens: String = "[".repeat(DEPTH);
        let closes: String = "]".repeat(DEPTH);
        let content = format!("{opens}1{closes}");
        let valid = labels(&["ok"]);

        let outcome = inspect_records(&content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "<record>",
                code: AnomalyCode::MalformedJson,
            }]
        );
    }

    /// REQ-16: 1 レコードで複数フィールドが同時に不正な場合、先頭の異常で
    /// 打ち切らずすべて報告すること（`inspect_records` の doc の「挙動」節）。
    #[test]
    fn multiple_anomalies_in_one_record_are_all_reported() {
        let content = "{\"id\":1,\"output\":{\"intent\":\"nope\"},\"group_id\":2}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![
                RecordAnomaly {
                    line: 1,
                    field: "id",
                    code: AnomalyCode::TypeMismatch {
                        expected: "string",
                        actual: "number",
                    },
                },
                RecordAnomaly {
                    line: 1,
                    field: "input",
                    code: AnomalyCode::MissingField,
                },
                RecordAnomaly {
                    line: 1,
                    field: "output.intent",
                    code: AnomalyCode::UnknownLabel,
                },
                RecordAnomaly {
                    line: 1,
                    field: "group_id",
                    code: AnomalyCode::TypeMismatch {
                        expected: "string",
                        actual: "number",
                    },
                },
            ]
        );
        assert!(outcome.valid_records.is_empty());
    }

    #[test]
    fn anomaly_code_strings_match_internal_vocabulary() {
        assert_eq!(AnomalyCode::MalformedJson.code(), "malformed_json");
        assert_eq!(AnomalyCode::MalformedRecord.code(), "malformed_record");
        assert_eq!(AnomalyCode::MissingField.code(), "missing_field");
        assert_eq!(
            AnomalyCode::TypeMismatch {
                expected: "string",
                actual: "number"
            }
            .code(),
            "type_mismatch"
        );
        assert_eq!(AnomalyCode::EmptyValue.code(), "empty_value");
        assert_eq!(AnomalyCode::UnknownLabel.code(), "unknown_label");
        assert_eq!(
            AnomalyCode::DuplicateId { first_line: 1 }.code(),
            "duplicate_id"
        );
        assert_eq!(AnomalyCode::DuplicateKey.code(), "duplicate_key");
    }

    /// REQ-16・TASK-16.1-1: `id`・`input`・`group_id` が空文字列の場合は
    /// それぞれ `EmptyValue` として検出され、`valid_records` から除外される。
    #[test]
    fn empty_id_input_group_id_are_reported() {
        let valid = labels(&["ok"]);

        let id_outcome = inspect_records(
            "{\"id\":\"\",\"input\":\"x\",\"output\":{\"intent\":\"ok\"}}",
            &valid,
        )
        .unwrap();
        assert_eq!(
            id_outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "id",
                code: AnomalyCode::EmptyValue,
            }]
        );
        assert!(id_outcome.valid_records.is_empty());

        let input_outcome = inspect_records(
            "{\"id\":\"r1\",\"input\":\"\",\"output\":{\"intent\":\"ok\"}}",
            &valid,
        )
        .unwrap();
        assert_eq!(
            input_outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "input",
                code: AnomalyCode::EmptyValue,
            }]
        );
        assert!(input_outcome.valid_records.is_empty());

        let group_id_outcome = inspect_records(
            "{\"id\":\"r1\",\"input\":\"x\",\"output\":{\"intent\":\"ok\"},\"group_id\":\"\"}",
            &valid,
        )
        .unwrap();
        assert_eq!(
            group_id_outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "group_id",
                code: AnomalyCode::EmptyValue,
            }]
        );
        assert!(group_id_outcome.valid_records.is_empty());
    }

    /// REQ-16・TASK-16.1-1: 空文字列の `id` は突き合わせのキーになり得ないため、
    /// 複数行に現れても `DuplicateId` にはせず、行ごとに独立して `EmptyValue`
    /// を報告する（挙動節の規則そのものの確認）。
    #[test]
    fn empty_id_across_multiple_lines_is_not_duplicate_id() {
        let content = "\
{\"id\":\"\",\"input\":\"a\",\"output\":{\"intent\":\"ok\"}}
{\"id\":\"\",\"input\":\"b\",\"output\":{\"intent\":\"ok\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![
                RecordAnomaly {
                    line: 1,
                    field: "id",
                    code: AnomalyCode::EmptyValue,
                },
                RecordAnomaly {
                    line: 2,
                    field: "id",
                    code: AnomalyCode::EmptyValue,
                },
            ]
        );
        assert!(outcome.valid_records.is_empty());
    }

    /// 回帰確認: トップレベルの `id` が
    /// 重複しているレコードは、`serde_json::Value` パース時点の後勝ちで
    /// 妥当なレコードとして混入せず、`DuplicateKey` として検出されること。
    #[test]
    fn duplicate_top_level_key_is_reported_and_excluded_from_valid_records() {
        let content = "{\"id\":1,\"id\":\"r1\",\"input\":\"x\",\"output\":{\"intent\":\"ok\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "<record>",
                code: AnomalyCode::DuplicateKey,
            }]
        );
        assert!(outcome.valid_records.is_empty());
    }

    /// P1 修正の回帰確認: ネスト先（`output.intent`）の重複キーも検出されること。
    #[test]
    fn duplicate_nested_key_is_reported_and_excluded_from_valid_records() {
        let content =
            "{\"id\":\"r1\",\"input\":\"x\",\"output\":{\"intent\":\"nope\",\"intent\":\"ok\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "<record>",
                code: AnomalyCode::DuplicateKey,
            }]
        );
        assert!(outcome.valid_records.is_empty());
    }

    /// P1 修正の回帰確認: Unicode エスケープで書かれた重複キー
    /// （`"id"` と `"\u0069d"` はいずれも文字列としては `"id"`）も検出されること。
    #[test]
    fn duplicate_key_via_unicode_escape_is_reported() {
        let content =
            "{\"id\":\"a\",\"\\u0069d\":\"b\",\"input\":\"x\",\"output\":{\"intent\":\"ok\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert_eq!(
            outcome.anomalies,
            vec![RecordAnomaly {
                line: 1,
                field: "<record>",
                code: AnomalyCode::DuplicateKey,
            }]
        );
        assert!(outcome.valid_records.is_empty());
    }

    /// 誤検出防止の対照実験: 文字列値の中に `:`・`"` を含むレコードは
    /// （重複キーが実際には無いため）異常として検出されないこと
    /// （`count_raw_key_value_separators` の文字列スキップが正しく働く確認）。
    #[test]
    fn colon_inside_string_values_is_not_a_false_positive() {
        let content =
            "{\"id\":\"a:b\\\"c:d\",\"input\":\"{\\\"x\\\":1}\",\"output\":{\"intent\":\"ok\"}}";
        let valid = labels(&["ok"]);

        let outcome = inspect_records(content, &valid).unwrap();

        assert!(outcome.anomalies.is_empty());
        assert_eq!(outcome.valid_records.len(), 1);
        assert_eq!(outcome.valid_records[0].id, "a:b\"c:d");
        assert_eq!(outcome.valid_records[0].input, "{\"x\":1}");
    }
}
