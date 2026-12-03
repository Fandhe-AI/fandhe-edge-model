//! `infer` の `--package` と `onnx_file` を経路の閉じ込めへ通す統合（REQ-39・PoC-20 ケース 1・TASK-39.4-2・TASK-39.2-4・TASK-39.6-1）。
//!
//! `main.rs` が引数解析の直後に [`check_infer_path_and_format`] を呼ぶ。拒否は [`ErrorReport`]（`invalid_input`=64 等。message は
//! `path rejected: <reason_code>` の固定語彙で、パス・`onnx_file` の値・`artifact.json` の本文を含めない）として呼び出し側が出力する。
//!
//! 検査の順序（fail-closed。2〜4 はモデルのバイト列（ONNX）に触れる前で、5 で初めて読む）:
//!
//! 1. `--package` を workspace（カレントディレクトリ）配下へ閉じ込め、ディレクトリであることを確認する。
//! 2. パッケージ配下の `artifact.json` を、開いた fd から上限付きで読み、`onnx_file`・`kind`・`kind_version` を取り出す（`onnx_file`・`kind`
//!    の欠落・型違い、`kind_version` の型違いは `artifact metadata is invalid`・64。`kind_version` の欠落は版 1）。
//! 3. `kind` と `kind` ごとの `kind_version` を許可リスト（`KindAllowlist` / `KindVersionAllowlist`）で検査する（`kind rejected: <reason_code>` / `kind_version rejected: <reason_code>`・64）。
//! 4. `--version-ledger L` があるときだけ、`artifact.json` のバイト列の sha256 を台帳の `(model, V)`（`V` は `--version-id`、省略時は最新 model 版）と
//!    照合する（[`verify_against_ledger`]。前版復帰）。`L` は cwd 配下へ閉じ込め `MAX_VERSION_LEDGER_BYTES` 上限つきで読む。未記録は `version is not recorded`、
//!    不一致は `package does not match version ledger`（64）。
//! 5. `onnx_file` をパッケージ配下（かつ workspace 配下）で開き、拡張子 `.onnx` を確認し、保持した fd を `MAX_MODEL_FILE_BYTES` 上限付きで読み切って許可制の形式検査
//!    （ONNX のみ。外部データを持つ `qwen2_lora` だけ外部参照付きも許す〔`format_allowlist_for`〕）を通す（形式不許可は 64、超過は `limit_exceeded`=20）。
//!
//! 未検証: 戻り値を「完全性まで検証済み」と扱ってはならない。sha256 照合は `--version-ledger` 指定時の `artifact.json` と台帳の照合だけ（台帳照合は TASK-39.6 で実装済み。ONNX・語彙・校正は `stages::infer` が `artifact.json` の記録との一致を確認するので台帳の 1 件で束縛される）で、指定しなければ外部台帳による照合は行わず、台帳ファイル自体の改変も検出しない。
//! 未確定: パッケージ形式（sha256 の欄。TASK-28・TASK-32）、読み込み前のサイズ上限の正式値（TASK-39.5-3）、`train`・`register` への `kind` 検査の統合（#136。両工程は下位層へ接続済みだがガードの `KindAllowlist` は通しておらず、候補の `artifact.json` の `kind` 検査は `stages::candidate_artifact` が担う。統合時は学習ワーカー起動前に通す）。`--input-file`・`--out` の閉じ込めは範囲外（`stages::infer` が個別に行う）。
//! [`PathFormatCheckedInputs::kind`] は `ModelKind::parse` へ写す（ガードの許可集合 `c1`・`c3`・`autoregressive`・`qwen2_lora` とは別の層の検査で将来ずれうる）。[`PathFormatCheckedInputs::onnx`] は閉じ込めつきで開いて形式検査のみを通した [`CheckedFile`] で、このバイト列（`as_bytes`・`Read`）をランタイムへ渡し、パスから開き直さない（検証後の差し替え〔TOCTOU〕が残るため）。

use std::path::Path;

use fandhe_edge_core::artifact_meta::{ArtifactOnnxRef, MAX_ARTIFACT_META_BYTES};
use fandhe_edge_core::exitcode::{ErrorReport, ExitCode};
use fandhe_edge_core::fs::read_bounded_open_file;
use fandhe_edge_core::hash::Sha256Digest;
use fandhe_edge_core::version_ledger_record::MAX_VERSION_LEDGER_BYTES;
use fandhe_edge_guard::format::{CheckedFile, FormatAllowlist, FormatRejection, check_open_file};
use fandhe_edge_guard::kind::{CheckedKind, KindAllowlist};
use fandhe_edge_guard::kind_version::{CheckedKindVersion, KindVersionAllowlist};
use fandhe_edge_guard::model_file::MODEL_FILE_EXTENSION;
use fandhe_edge_guard::package::{ConfinedPackage, confine_package};
use fandhe_edge_guard::path::{ConfinedPath, open_confined};
use fandhe_edge_guard::version_ledger::{ArtifactKind, VersionId, VersionLedger};
use fandhe_edge_runtime::onnx::MAX_MODEL_FILE_BYTES;

use crate::args::{InferArgs, InferVersion};
use crate::error_report::ToErrorReport;
use crate::serve_layout::FileStat;

/// パッケージ内のメタデータのファイル名（パッケージ形式の確定は TASK-28/32）。
const ARTIFACT_META_FILE: &str = "artifact.json";

/// 経路の閉じ込めと形式の許可制のみを通過した `infer` の入力。
///
/// **完全性（sha256）は `--version-ledger` 指定時の `artifact.json` の照合のみ**（#491。モジュール doc 参照）。
/// 台帳を指定しなければ、改変されたモデルでも経路・形式・版が正しければ返る。`kind_version` は許可リスト検査済み。
#[derive(Debug)]
pub struct PathFormatCheckedInputs {
    /// 許可リストで検査済みの `kind`（`&'static str`。入力の文字列は流れない）。
    pub kind: CheckedKind,
    /// 許可リストで検査済みの `kind_version`（`kind` との組で合格した証明。TASK-39.6-1・#174）。
    pub kind_version: CheckedKindVersion,
    /// workspace 配下へ閉じ込め済みのパッケージ。
    pub package: ConfinedPackage,
    /// 閉じ込めつきで開き、形式検査のみを通した ONNX のバイト列（sha256 未照合）。読むときはこれだけを使う。
    pub onnx: CheckedFile,
    /// `onnx` の実パス（表示・診断用。開き直さない）。
    pub onnx_path: ConfinedPath,
    /// 検査に使った `artifact.json` のバイト列（台帳と照合済みならその内容。`stages::infer` は開き直さず
    /// これを解析する。#491）。
    pub meta_bytes: Vec<u8>,
    /// 読んだ `artifact.json` の fd の識別情報（配置の指紋用。#708）。
    pub meta_stat: FileStat,
    /// 読んだ ONNX の fd の識別情報（配置の指紋用。#708）。
    pub onnx_stat: FileStat,
}

/// 閉じ込め → `artifact.json` の上限付き読み → 解析 → `kind` 許可リスト検査。`kind_version` の検査は含まない（`check_infer_path_and_format` が続けて行う）。
/// モデルのバイト列に触れる前の共通部分で、`infer` の監督層（[`peek_checked_kind`]）と共有する。
fn read_meta_and_kind(
    workspace: &Path,
    package: &Path,
) -> Result<
    (
        ConfinedPackage,
        Vec<u8>,
        ArtifactOnnxRef,
        CheckedKind,
        FileStat,
    ),
    ErrorReport,
> {
    let package = confine_package(workspace, package).map_err(|e| e.to_error_report())?;
    let (meta_file, _) = package
        .open_member(Path::new(ARTIFACT_META_FILE))
        .map_err(|e| e.to_error_report())?;
    let meta_stat = FileStat::of(ARTIFACT_META_FILE, &meta_file)
        .map_err(|_| crate::project::runtime("cannot inspect package file"))?;
    let bytes = read_bounded_open_file(
        meta_file,
        Path::new(ARTIFACT_META_FILE),
        MAX_ARTIFACT_META_BYTES,
    )
    .map_err(|e| e.to_error_report())?;
    let onnx_ref = ArtifactOnnxRef::parse(&bytes).map_err(|e| e.to_error_report())?;
    // モデルのバイト列を開く前に kind を拒否する（REQ-39・PoC-20）。
    let kind = KindAllowlist::supported()
        .check(onnx_ref.kind())
        .map_err(|e| e.to_error_report())?;
    Ok((package, bytes, onnx_ref, kind, meta_stat))
}

/// 親（監督層）が種類別の安全上限を選ぶために `kind` だけを読む（REQ-39・TASK-41.8・#435）。
/// 閉じ込め・上限・許可リストは [`check_infer_path_and_format`] と同じ経路。失敗は `None`
/// （呼び出し側は厳しい上限に落とす。本来のエラーは worker が出す）。
#[must_use]
pub fn peek_checked_kind(workspace: &Path, package: &Path) -> Option<CheckedKind> {
    read_meta_and_kind(workspace, package)
        .ok()
        .map(|(_, _, _, k, _)| k)
}

/// `args.package` と `artifact.json` の `onnx_file` の経路を閉じ込め、ONNX ファイルを開いて形式を検査する。
/// `kind_version` は許可リストで検査する（#174）。`args.version`（`--version-ledger`）があるときだけ、ONNX を
/// 開く前に `artifact.json` のバイト列の sha256 を版管理台帳と照合する（#491）。ONNX・定義などパッケージ内の
/// sha256 の自己整合は `stages::infer` が `artifact.json` の記録と照合する。
///
/// `workspace` はカレントディレクトリ（CLI の規約。容量計測 example と同じ）。
///
/// # Errors
/// 経路の拒否は `invalid_input`（64）、`artifact.json` の上限超過は `limit_exceeded`（20）、
/// 不正な内容は `invalid_input`、I/O 起因・非対応 OS は `runtime_error`（70）。
pub fn check_infer_path_and_format(
    workspace: &Path,
    args: &InferArgs,
) -> Result<PathFormatCheckedInputs, ErrorReport> {
    let (package, bytes, onnx_ref, kind, meta_stat) = read_meta_and_kind(workspace, &args.package)?;
    // 版の検査も同様にモデルのバイト列を開く前に行う（REQ-39・PoC-20 ケース 7・TASK-39.6-1）。
    let kind_version = KindVersionAllowlist::supported()
        .check(kind, onnx_ref.kind_version())
        .map_err(|e| e.to_error_report())?;
    // 前版復帰の照合も ONNX を開く前に行う（REQ-39・TASK-39.6・#491）。
    if let Some(version) = &args.version {
        verify_against_ledger(workspace, version, &bytes)?;
    }
    let (onnx, onnx_path) = package
        .open_member(Path::new(onnx_ref.onnx_file()))
        .map_err(|e| e.to_error_report())?;
    let onnx_stat = FileStat::of(onnx_ref.onnx_file(), &onnx)
        .map_err(|_| crate::project::runtime("cannot inspect package file"))?;
    // 実体パスの拡張子を確認してから、保持した fd を上限付きで読み切り形式を検査する
    // （パスから開き直さない。読み込み前の上限確認は check_open_file 内。REQ-39）。
    if onnx_path
        .as_path()
        .extension()
        .is_none_or(|e| e != MODEL_FILE_EXTENSION)
    {
        return Err(FormatRejection::ExtensionNotAllowed {
            expected: MODEL_FILE_EXTENSION,
        }
        .to_error_report());
    }
    // 外部データ（重みの shard）を持つ種類だけ、外部参照付き ONNX を許す（REQ-41・REQ-39・#626）。
    // 参照先の閉じ込め・sha256 は `stages::infer` が開く shard とランタイムの照合で担保する。
    let allowlist = format_allowlist_for(kind.as_str());
    let onnx = check_open_file(onnx, onnx_path.as_path(), &allowlist, MAX_MODEL_FILE_BYTES)
        .map_err(|e| e.to_error_report())?;
    Ok(PathFormatCheckedInputs {
        kind,
        kind_version,
        package,
        onnx,
        onnx_path,
        meta_bytes: bytes,
        meta_stat,
        onnx_stat,
    })
}

/// ONNX 本体に許す形式の許可リスト。外部データ（重みの shard）を持つ `qwen2_lora` だけ、外部参照付き ONNX を
/// 許す（REQ-41・REQ-39・#626）。`infer`・`select`・`evaluate` が同じ規則で形式を検査する。
pub(crate) fn format_allowlist_for(kind: &str) -> FormatAllowlist {
    if kind == "qwen2_lora" {
        FormatAllowlist::onnx_with_external_data()
    } else {
        FormatAllowlist::onnx_only()
    }
}

/// `artifact.json` のバイト列（`meta_bytes`）の sha256 が、版管理台帳の `(model, V)` の記録と一致するか確認する
/// （REQ-39・TASK-39.6・#491）。`V` は `--version-id`、省略時は台帳の最新 model 版。`package/` には何も書かない。
///
/// # Errors
/// 台帳の経路の拒否（cwd 外・cwd 外を指す symlink 等）は経路の写像、上限超過は `limit_exceeded`、形の不正は
/// `version ledger is invalid`（[`fandhe_edge_guard::version_ledger::LedgerError::exit_code`] の写像）、
/// 不正な版 ID はその検証の固定文、未記録は `version is not recorded`、不一致は
/// `package does not match version ledger`（いずれも 64）。メッセージはパスを含めない。
fn verify_against_ledger(
    workspace: &Path,
    version: &InferVersion,
    meta_bytes: &[u8],
) -> Result<(), ErrorReport> {
    let (file, path) =
        open_confined(workspace, &version.ledger).map_err(|e| e.to_error_report())?;
    let bytes = read_bounded_open_file(file, path.as_path(), MAX_VERSION_LEDGER_BYTES)
        .map_err(|e| crate::project::fs_report(&e))?;
    let ledger = VersionLedger::from_file(&bytes)
        .map_err(|e| ErrorReport::new(e.exit_code(), "version ledger is invalid"))?;
    let entry = match &version.id {
        Some(raw) => {
            let id =
                VersionId::new(raw).map_err(|e| ErrorReport::new(e.exit_code(), e.to_string()))?;
            ledger.get(ArtifactKind::Model, &id)
        }
        None => ledger.versions_of(ArtifactKind::Model).last(),
    }
    .ok_or_else(|| ErrorReport::new(ExitCode::InvalidInput, "version is not recorded"))?;
    if *entry.sha256() != Sha256Digest::of_bytes(meta_bytes) {
        return Err(ErrorReport::new(
            ExitCode::InvalidInput,
            "package does not match version ledger",
        ));
    }
    Ok(())
}
