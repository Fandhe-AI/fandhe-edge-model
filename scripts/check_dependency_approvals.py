"""依存の承認台帳（dependency-approvals.json）と manifest・lock を照合し、未承認の依存変更を止める。

REQ-38・TASK-38.3・#165。依存の追加・更新・削除は通信を伴う操作（crates.io・PyPI からの取得）で、
ユーザーの明示承認が要る（`.claude/rules/dependency-policy.md`）。承認を口頭や PR 本文だけに
任せると記録の欠落に気付けないため、承認記録を機械可読な台帳に残し、manifest・lock との差分が
あれば fail-closed で失敗させる。手順は `docs/design/dependency-approval-flow.md`。

呼び出し元: `make check-dependency-approvals`（`make ci` の前提）・lefthook の pre-commit・
`trainer/tests/test_dependency_approvals.py`（python-ci の `make py-ci` 経由で全 PR に効く）。
製品（CLI・推論経路・配布物）には入らない検証用スクリプトで、標準ライブラリだけを使う
（依存の追加なし）。通信・子プロセス起動・書き込みは一切しない。`python3 -I` で起動する想定
（tomllib は Python 3.11 以上が必要なため、Makefile は trainer の Python を `uv run` で使う）。

入力（引数 `--root` のみ。環境変数は読まない）: ルート相対の固定パス
`Cargo.toml`・各メンバー crate の `Cargo.toml`・`Cargo.lock`・`trainer/pyproject.toml`・
`trainer/uv.lock`・`dependency-approvals.json`・`tools/` 配下の Cargo.toml・Cargo.lock。
読み込む前に `lstat` で通常ファイルであること
（symlink を拒否）とサイズ上限（REQ-39 と同じ方針）を確認する。

出力: stdout に JSON 1 行（キーは英語）。終了コードは 7 種のうち 4 つを使う（REQ-21）。
0=全件承認済み（ok）・10=未承認・固定違反・余分な記録（judged_fail）・
64=台帳・manifest の形式不正や欠落（invalid_input）・70=予期しない例外（runtime_error）。

照合規則の要点:
- Rust: ルートの `[workspace.dependencies]` は `=x.y.z` の完全固定（git・registry・範囲指定は
  拒否）で、
  台帳の `cargo.direct` に記録があること。メンバー crate は `workspace = true` のみ（依存の集約を
  機械で担保）。`Cargo.lock` の registry パッケージは台帳（direct ∪ locked）に (name, version) が
  あること。source の無いパッケージはワークスペースメンバー名に限る（内部 crate の追加は台帳不要）。
- Python: `pyproject.toml` の依存は `name[extras]==x.y.z` のみで、extras は台帳 `extras`
  （PEP 685 正規化）と一致すること（`extras_mismatch`）。配置層は manifest のディレクトリ名
  （trainer 層）が台帳 layers に含まれること。dev（groups・dev-dependencies）は `trainer(dev)`、
  build-system は `trainer(build)` でも可（`unapproved_layer`）。`uv.lock` の registry パッケージも
  台帳に (name, version) があること。
- ルート manifest 自身の `[dependencies]` 等もメンバーと同じ規則（`workspace = true` のみ）で
  検査する。
  ワークスペース依存の `path` は、実在するメンバーのパスで、依存名がその package 名と一致すること。
- 配置層・機能: メンバー crate の依存は、台帳 `direct[].layers` に crate の層（`crates/<層>`。
  dev-dependencies のみなら `<層>(dev)` も可）が含まれること。ルートの features・
  default-features は台帳の `features`・`default_features` と一致すること。メンバー側の
  features・default-features・optional による上書きは拒否する。
- Python: `[build-system].requires` も固定と台帳記録を照合する（uv.lock には現れないので
  lock 照合は対象外）。
- 逆方向: manifest の直接依存が lock に同じ版で現れること（`missing_in_lock`）。
- 台帳の余分な記録（manifest・lock に無い記録）も失敗（削除にも承認記録の更新が要る）。
- 計測用の独立 crate（`tools/` 配下で独自の `[workspace]` を持つ manifest）: 直接依存は
  fandhe-ai 系 crate の同じ版の `=x.y.z` だけで、台帳 `cargo_tools` に (tool, name, version) が
  あること。推移的依存（lock の crates.io の行）は、その版のタグの fandhe-ai の Cargo.lock から
  抜いた一覧 `fandhe-ai-lock.json` と name・version・checksum が全件一致し、一覧の sha256 が
  台帳の `transitive_sha256` と一致すること。`publish = false`・`Cargo.lock`・道具専用の
  `deny.toml` を要求する（`.claude/rules/dependency-policy.md`「計測用の独立 crate」）。

限界: 台帳を同じ PR で書き換えれば機械照合は通る。承認が本物かは誰も確かめない
（2026-12-08 利用者の決定。自動開発を優先してリスクを受容。AGENTS.md「依存の追加・更新」）。
証拠種別: テストハーネス（合成リポジトリでの陰性対照）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tomllib
from datetime import date
from pathlib import Path
from typing import Any, NoReturn

# 各入力ファイルの読み込み上限。現行の最大は Cargo.lock・uv.lock の数十 KB 程度。
MAX_FILE_BYTES = 4 * 1024 * 1024
# 出力の肥大化を防ぐ違反の列挙上限。
MAX_VIOLATIONS = 200

LEDGER_NAME = "dependency-approvals.json"
SCHEMA_VERSION = 1
CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
PYPI_SOURCE = "https://pypi.org/simple"

EXIT_OK = 0
EXIT_JUDGED_FAIL = 10
EXIT_INVALID_INPUT = 64
EXIT_RUNTIME_ERROR = 70

# `=x.y.z` のみ受理する（dependency-policy の完全固定。pre-release・build metadata は不可）。
CARGO_PIN_RE = re.compile(r"=([0-9]+\.[0-9]+\.[0-9]+)")
_EXTRA = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
PY_REQ_RE = re.compile(
    r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"(?:\[\s*(" + _EXTRA + r"(?:\s*,\s*" + _EXTRA + r")*)\s*\])?"
    r"==([0-9]+\.[0-9]+\.[0-9]+)"
    # PEP 508 の環境マーカー（`; sys_platform == 'linux'` 等）。名前・版・extras の照合には
    # 影響させないが、構文として受理する（マーカーだけで承認照合を迂回させない）。
    r"(?:\s*;\s*[^;\s][^;]*)?$"
)
DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
CARGO_DEP_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")
# tools/ は lock の全件照合が無いため、edition 2021 以前の旧表記の表も見る
TOOL_DEP_TABLES = (*CARGO_DEP_TABLES, "dev_dependencies", "build_dependencies")

DIRECT_FIELDS = {"name", "version", "approved_on", "approved_by", "record", "purpose", "layers"}
# cargo の直接依存は、承認した機能構成（features・default-features）も台帳に持つ。
CARGO_DIRECT_FIELDS = DIRECT_FIELDS | {"features", "default_features"}
# pypi の直接依存は、承認した extras（`mlx[cpu]` の `cpu` 等）も台帳に持つ（REQ-38）。
PYPI_DIRECT_FIELDS = DIRECT_FIELDS | {"extras"}
LOCKED_FIELDS = {"name", "version", "basis"}
TOOL_FIELDS = {"tool", "name", "version", "approved_on", "approved_by", "record", "purpose"}
TOOL_FIELDS |= {"transitive_basis", "transitive_sha256"}
TOOLS_DIR = "tools"
# 道具の直接依存は自社の fandhe-ai 系 crate だけ（推移的依存をそのタグの lock に揃えるため）
TOOL_DEP_RE = re.compile(r"fandhe-ai(?:-[a-z0-9]+)*")
# 推移的依存の出典: 直接依存の版のタグの fandhe-ai の Cargo.lock。そこから抜いた一覧を道具の中に置く
FANDHE_AI_LOCK_URL = "https://github.com/Fandhe-AI/fandhe-ai/blob/v{version}/Cargo.lock"
TOOL_TRANSITIVE_LIST = "fandhe-ai-lock.json"
SHA256_RE = re.compile(r"[0-9a-f]{64}")


class InputError(Exception):
    """台帳・manifest・lock の形式不正・欠落・上限超過（終了コード 64）。"""


class Violation:
    """照合で見つけた 1 件の違反（JSON へ直列化する固定の語彙）。"""

    def __init__(self, kind: str, ecosystem: str, name: str, version: str, file: str) -> None:
        """違反の種別・対象の生態系・名前・版・検出したファイルを保持する。"""
        self.kind = kind
        self.ecosystem = ecosystem
        self.name = name
        self.version = version
        self.file = file

    def as_dict(self) -> dict[str, str]:
        """JSON 出力用の辞書へ変換する。"""
        return {
            "kind": self.kind,
            "ecosystem": self.ecosystem,
            "name": self.name,
            "version": self.version,
            "file": self.file,
        }


def read_bytes_limited(root: Path, rel: str) -> bytes:
    """ルート相対の固定パスを、通常ファイル・サイズ上限を確認してから読む（REQ-39）。"""
    path = root / rel
    try:
        st = path.lstat()
    except OSError as exc:
        raise InputError(f"cannot stat {rel}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise InputError(f"{rel} is not a regular file")
    if st.st_size > MAX_FILE_BYTES:
        raise InputError(f"{rel} exceeds the size limit")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise InputError(f"cannot read {rel}") from exc


def load_toml(root: Path, rel: str) -> dict[str, Any]:
    """TOML を読み込む。構文エラーは入力不正として扱う。"""
    try:
        return tomllib.loads(read_bytes_limited(root, rel).decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise InputError(f"{rel} is not valid TOML") from exc


def norm_py(name: str) -> str:
    """PyPI のパッケージ名を PEP 503 で正規化する。"""
    return re.sub(r"[-_.]+", "-", name).lower()


def norm_extras(raw: str | None) -> list[str]:
    """extras を PEP 685 で正規化（小文字化・`-_.` を `-`・空白除去）し、重複除去して整列する。"""
    if not raw:
        return []
    items = {re.sub(r"[-_.]+", "-", x.strip()).lower() for x in raw.split(",")}
    return sorted(x for x in items if x)


def _nonempty_str(value: Any, what: str) -> str:
    """空でない文字列であることを検証する。"""
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"ledger field {what} must be a non-empty string")
    return value


def _approved_on(entry: dict[str, Any]) -> None:
    """approved_on が YYYY-MM-DD の実在する日付であることを検証する。"""
    on = _nonempty_str(entry["approved_on"], "approved_on")
    try:
        if not DATE_RE.match(on):
            raise ValueError
        date.fromisoformat(on)
    except ValueError as exc:
        raise InputError("ledger approved_on must be YYYY-MM-DD") from exc


def load_tool_ledger(raw: Any) -> dict[tuple[str, str, str], dict[str, Any]]:
    """台帳の `cargo_tools` を検証し、{(tool, name, version): entry} で返す。"""
    if not isinstance(raw, list):
        raise InputError("ledger cargo_tools must be a list")
    table: dict[tuple[str, str, str], dict[str, Any]] = {}
    for entry in raw:
        if not isinstance(entry, dict) or set(entry) != TOOL_FIELDS:
            raise InputError("ledger cargo_tools entry has invalid fields")
        for f in TOOL_FIELDS - {"approved_on"}:
            _nonempty_str(entry[f], f)
        _approved_on(entry)
        tool, name, version = entry["tool"], entry["name"], entry["version"]
        parts = Path(tool).parts
        if parts[:1] != (TOOLS_DIR,) or len(parts) < 2 or ".." in parts or tool.endswith("/"):
            raise InputError("ledger cargo_tools tool must be a plain path under tools/")
        if not TOOL_DEP_RE.fullmatch(name):
            raise InputError("ledger cargo_tools name must be a fandhe-ai crate")
        if entry["transitive_basis"] != FANDHE_AI_LOCK_URL.format(version=version):
            raise InputError("ledger cargo_tools transitive_basis must pin the fandhe-ai tag")
        if not SHA256_RE.fullmatch(entry["transitive_sha256"]):
            raise InputError("ledger cargo_tools transitive_sha256 must be a sha256 hex digest")
        key = (tool, name, version)
        if key in table:
            raise InputError("ledger has a duplicate entry in cargo_tools")
        table[key] = entry
    return table


def load_ledger(root: Path) -> dict[str, Any]:
    """台帳を読み込んで検証する。

    戻り値は {生態系: {direct|locked: {(name, version): entry}}} に、`cargo_tools`
    （{(tool, name, version): entry}。台帳に無ければ空）を加えたもの。
    """
    try:
        raw = json.loads(read_bytes_limited(root, LEDGER_NAME).decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputError(f"{LEDGER_NAME} is not valid JSON") from exc
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise InputError("ledger schema_version is unknown")
    if set(raw) - {"cargo_tools"} != {"schema_version", "cargo", "pypi"}:
        raise InputError("ledger top-level keys are invalid")
    out: dict[str, Any] = {"cargo_tools": load_tool_ledger(raw.get("cargo_tools", []))}
    for eco in ("cargo", "pypi"):
        section = raw[eco]
        if not isinstance(section, dict) or set(section) != {"direct", "locked"}:
            raise InputError(f"ledger {eco} section is invalid")
        out[eco] = {}
        direct_fields = CARGO_DIRECT_FIELDS if eco == "cargo" else PYPI_DIRECT_FIELDS
        for kind, fields in (("direct", direct_fields), ("locked", LOCKED_FIELDS)):
            entries = section[kind]
            if not isinstance(entries, list):
                raise InputError(f"ledger {eco}.{kind} must be a list")
            table: dict[tuple[str, str], dict[str, Any]] = {}
            for entry in entries:
                if not isinstance(entry, dict) or set(entry) != fields:
                    raise InputError(f"ledger {eco}.{kind} entry has invalid fields")
                name = _nonempty_str(entry["name"], "name")
                version = _nonempty_str(entry["version"], "version")
                if kind == "direct":
                    for f in ("approved_by", "record", "purpose"):
                        _nonempty_str(entry[f], f)
                    _approved_on(entry)
                    layers = entry["layers"]
                    if not isinstance(layers, list) or not layers:
                        raise InputError("ledger layers must be a non-empty list")
                    for layer in layers:
                        _nonempty_str(layer, "layers")
                    if eco == "cargo":
                        feats = entry["features"]
                        if not isinstance(feats, list) or not all(
                            isinstance(f, str) and f for f in feats
                        ):
                            raise InputError("ledger features must be a list of strings")
                        if not isinstance(entry["default_features"], bool):
                            raise InputError("ledger default_features must be a boolean")
                    else:
                        extras = entry["extras"]
                        if (
                            not isinstance(extras, list)
                            or not all(isinstance(x, str) and x for x in extras)
                            or extras != norm_extras(",".join(extras))
                        ):
                            raise InputError("ledger extras must be a sorted normalized list")
                else:
                    basis = _nonempty_str(entry["basis"], "basis")
                    # 承認記録が未確認と明記された basis を承認済みとして通さない（fail-closed）
                    if "未確認" in basis or "要オーナー確認" in basis:
                        raise InputError("ledger basis states the approval record is unconfirmed")
                key = (norm_py(name) if eco == "pypi" else name, version)
                if key in table:
                    raise InputError(f"ledger has a duplicate entry in {eco}.{kind}")
                table[key] = entry
            out[eco][kind] = table
        overlap = set(out[eco]["direct"]) & set(out[eco]["locked"])
        if overlap:
            raise InputError(f"ledger {eco} has entries in both direct and locked")
    return out


def _toml_table(value: Any, what: str) -> dict[str, Any]:
    """テーブルであることを検証する。型が違う値を空扱いで読み飛ばさない（fail-closed）。"""
    if not isinstance(value, dict):
        raise InputError(f"{what} must be a table")
    return value


def _cargo_workspace_dep(
    name: str, spec: Any, v: list[Violation], member_paths: dict[str, str]
) -> str | None:
    """ルートの 1 依存を検査し、registry 依存なら固定版（`=` なし）を返す。

    path 依存は、ワークスペースメンバーの実在するパスで、かつ依存名がそのメンバーの
    package 名と一致するものに限る（任意の crates/ 配下を内部 crate と装えない）。
    """
    rel = "Cargo.toml"
    if isinstance(spec, str):
        spec = {"version": spec}
    if not isinstance(spec, dict):
        v.append(Violation("pin_violation", "cargo", name, "", rel))
        return None
    if "path" in spec:
        path = spec["path"]
        ok = (
            isinstance(path, str)
            and path.startswith("crates/")
            and ".." not in Path(path).parts
            and not any(k in spec for k in ("git", "registry", "version", "package"))
            and member_paths.get(Path(path).as_posix().rstrip("/")) == name
        )
        if not ok:
            v.append(Violation("forbidden_source", "cargo", name, "", rel))
        return None
    if any(k in spec for k in ("git", "registry", "registry-index", "package")):
        v.append(Violation("forbidden_source", "cargo", name, "", rel))
        return None
    version = spec.get("version")
    m = CARGO_PIN_RE.fullmatch(version) if isinstance(version, str) else None
    if m is None:
        v.append(Violation("pin_violation", "cargo", name, str(version or ""), rel))
        return None
    return m.group(1)


def _lock_version(pkg: dict[str, Any], rel: str) -> str:
    """lock のパッケージの version を返す。存在しない・文字列でない場合は入力不正（64）。"""
    version = pkg.get("version")
    if not isinstance(version, str) or not version:
        raise InputError(f"{rel} package has no valid version")
    return version


def _cargo_feature_config(spec: Any) -> tuple[list[str], bool]:
    """registry 依存の (ソート済み features, default-features) を返す（REQ-38・#165）。

    省略時の既定は features=[]・default-features=true（Cargo の仕様）。キーがあるのに型が
    不正な場合（features がリストでない・文字列以外の要素・default-features が真偽値でない・
    `default-features` と `default_features` の併記）は黙って読み替えず InputError にする。
    """
    if isinstance(spec, str):
        return [], True
    if not isinstance(spec, dict):
        raise InputError("workspace dependency spec has an unexpected type")
    feats = spec.get("features", [])
    if not isinstance(feats, list) or not all(isinstance(f, str) for f in feats):
        raise InputError("workspace dependency features must be a list of strings")
    if "default-features" in spec and "default_features" in spec:
        raise InputError("workspace dependency has both default-features spellings")
    default = spec.get("default-features", spec.get("default_features", True))
    if not isinstance(default, bool):
        raise InputError("workspace dependency default-features must be a boolean")
    return sorted(set(feats)), default


def _member_deps(
    rel: str,
    manifest: dict[str, Any],
    v: list[Violation],
    layer: str,
    usages: list[tuple[str, str, str, bool]],
) -> None:
    """crate の全依存表が `workspace = true` だけであることを検査し、利用先を集める。

    メンバー crate に加え、ルート manifest 自身の `[dependencies]` 等にも適用する。
    機能（features・default-features・optional）のメンバー側での上書きも拒否する（機能構成は
    ルートの宣言と台帳でだけ決める）。利用先は (依存名, manifest, 層, dev のみか) で `usages` へ
    追記し、台帳の layers との照合は呼び出し側が行う（REQ-38・#165）。
    """
    tables: list[tuple[str, dict[str, Any]]] = []
    for t in CARGO_DEP_TABLES:
        if t in manifest:
            tables.append((t, _toml_table(manifest[t], f"{rel} {t}")))
    if "target" in manifest:
        for tname, cfg in _toml_table(manifest["target"], f"{rel} target").items():
            cfg = _toml_table(cfg, f"{rel} target.{tname}")
            for t in CARGO_DEP_TABLES:
                if t in cfg:
                    tables.append((t, _toml_table(cfg[t], f"{rel} target.{tname}.{t}")))
    forbidden = (
        "version",
        "git",
        "path",
        "registry",
        "package",
        "features",
        "default-features",
        "default_features",
        "optional",
    )
    for table_name, table in tables:
        for dep, spec in table.items():
            if not (isinstance(spec, dict) and spec.get("workspace") is True):
                v.append(Violation("member_dependency_not_workspace", "cargo", dep, "", rel))
            elif any(k in spec for k in forbidden):
                v.append(Violation("member_dependency_not_workspace", "cargo", dep, "", rel))
            else:
                usages.append((dep, rel, layer, table_name == "dev-dependencies"))


def check_cargo(
    root: Path, ledger: dict[str, dict[tuple[str, str], dict[str, Any]]], v: list[Violation]
) -> None:
    """Rust 側（ルート・メンバー・Cargo.lock）を台帳と照合する。"""
    top = load_toml(root, "Cargo.toml")
    ws = top.get("workspace")
    if not isinstance(ws, dict):
        raise InputError("Cargo.toml has no [workspace]")
    for forbidden in ("patch", "replace"):
        if forbidden in top:
            v.append(Violation("forbidden_source", "cargo", forbidden, "", "Cargo.toml"))
    members = ws.get("members")
    if not isinstance(members, list):
        raise InputError("workspace members must be a list")
    usages: list[tuple[str, str, str, bool]] = []
    _member_deps("Cargo.toml", top, v, "root", usages)
    member_names: set[str] = set()
    member_paths: dict[str, str] = {}
    for m in members:
        if not isinstance(m, str) or not m.startswith("crates/") or ".." in Path(m).parts:
            raise InputError("workspace members must be plain paths under crates/")
        rel = f"{m}/Cargo.toml"
        manifest = load_toml(root, rel)
        pkg = manifest.get("package")
        if not isinstance(pkg, dict) or not isinstance(pkg.get("name"), str):
            raise InputError(f"{rel} has no package name")
        member_names.add(pkg["name"])
        member_paths[Path(m).as_posix().rstrip("/")] = pkg["name"]
        _member_deps(rel, manifest, v, Path(m).name, usages)

    manifest_direct: set[tuple[str, str]] = set()
    ext_versions: dict[str, str] = {}
    wdeps = ws.get("dependencies", {})
    if not isinstance(wdeps, dict):
        raise InputError("workspace.dependencies must be a table")
    for name, spec in wdeps.items():
        ver = _cargo_workspace_dep(name, spec, v, member_paths)
        if ver is None:
            continue
        manifest_direct.add((name, ver))
        ext_versions[name] = ver
        config = _cargo_feature_config(spec)  # 未承認でも型不正は先に 64 で止める
        entry = ledger["direct"].get((name, ver))
        if entry is None:
            v.append(Violation("unapproved_dependency", "cargo", name, ver, "Cargo.toml"))
        elif config != (
            sorted(set(entry["features"])),
            entry["default_features"],
        ):
            # 同じ版のまま機能を有効化・無効化しても承認記録の更新を要求する
            v.append(Violation("feature_mismatch", "cargo", name, ver, "Cargo.toml"))
    for dep, rel, layer, dev_only in usages:
        ver = ext_versions.get(dep)
        entry = ledger["direct"].get((dep, ver)) if ver is not None else None
        if entry is None:
            continue  # 内部 crate、または台帳未記録（unapproved_dependency で別途報告済み）
        allowed = set(entry["layers"])
        if layer not in allowed and not (dev_only and f"{layer}(dev)" in allowed):
            v.append(Violation("unapproved_layer", "cargo", dep, ver or "", rel))
    for key in ledger["direct"]:
        if key not in manifest_direct:
            v.append(Violation("stale_record", "cargo", key[0], key[1], LEDGER_NAME))

    lock = load_toml(root, "Cargo.lock")
    packages = lock.get("package")
    if not isinstance(packages, list):
        raise InputError("Cargo.lock package list is invalid")
    locked_seen: set[tuple[str, str]] = set()
    for p in packages:
        if not isinstance(p, dict) or not isinstance(p.get("name"), str):
            raise InputError("Cargo.lock has an invalid package entry")
        name, version, source = p["name"], _lock_version(p, "Cargo.lock"), p.get("source")
        if source is None:
            if name not in member_names:
                v.append(Violation("forbidden_source", "cargo", name, version, "Cargo.lock"))
        elif source != CRATES_IO_SOURCE:
            v.append(Violation("forbidden_source", "cargo", name, version, "Cargo.lock"))
        else:
            key = (name, version)
            locked_seen.add(key)
            if key not in ledger["direct"] and key not in ledger["locked"]:
                v.append(
                    Violation("unapproved_locked_package", "cargo", name, version, "Cargo.lock")
                )
    for key in ledger["locked"]:
        if key not in locked_seen:
            v.append(Violation("stale_record", "cargo", key[0], key[1], LEDGER_NAME))
    # 逆方向: manifest にある承認済みの直接依存が、lock に同じ版で現れること
    for key in sorted(manifest_direct):
        if key not in locked_seen:
            v.append(Violation("missing_in_lock", "cargo", key[0], key[1], "Cargo.lock"))


def _tool_manifests(root: Path) -> list[str]:
    """`tools/` 配下の Cargo.toml をルート相対で返す。

    crate の隣の `target`（ビルド出力）だけは辿らない。symlink は照合を迂回できるため拒否する。
    """
    base = root / TOOLS_DIR
    if base.is_symlink():
        raise InputError(f"{TOOLS_DIR} must not be a symlink")
    if not base.is_dir():
        return []
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        here = Path(dirpath)
        for d in dirnames:
            if (here / d).is_symlink():
                raise InputError(f"{(here / d).relative_to(root).as_posix()} must not be a symlink")
        skip_target = "Cargo.toml" in filenames
        dirnames[:] = sorted(d for d in dirnames if not (skip_target and d == "target"))
        if "Cargo.toml" in filenames:
            found.append((Path(dirpath) / "Cargo.toml").relative_to(root).as_posix())
    return sorted(found)


def _transitive_list(root: Path, rel: str) -> tuple[bytes, str, set[tuple[str, str, str]]]:
    """推移的依存の一覧（出典の URL と name・version・checksum の組）を読んで検証する。"""
    raw = read_bytes_limited(root, rel)
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputError(f"{rel} is not valid JSON") from exc
    if not isinstance(doc, dict) or set(doc) != {"source", "packages"}:
        raise InputError(f"{rel} must have exactly source and packages")
    if not isinstance(doc["source"], str) or not isinstance(doc["packages"], list):
        raise InputError(f"{rel} source or packages is invalid")
    rows: set[tuple[str, str, str]] = set()
    for p in doc["packages"]:
        if not isinstance(p, dict) or set(p) != {"name", "version", "checksum"}:
            raise InputError(f"{rel} has an invalid package entry")
        if not all(isinstance(p[k], str) and p[k] for k in ("name", "version")):
            raise InputError(f"{rel} has an invalid package entry")
        if not isinstance(p["checksum"], str) or not SHA256_RE.fullmatch(p["checksum"]):
            raise InputError(f"{rel} has an invalid checksum")
        row = (p["name"], p["version"], p["checksum"])
        if row in rows:
            raise InputError(f"{rel} has a duplicate package entry")
        rows.add(row)
    return raw, doc["source"], rows


def check_cargo_tools(
    root: Path, ledger: dict[tuple[str, str, str], dict[str, Any]], v: list[Violation]
) -> None:
    """計測用の独立 crate（`tools/`）の直接依存・lock・deny.toml を台帳と照合する。"""
    declared: set[tuple[str, str, str]] = set()
    for rel in _tool_manifests(root):
        tool = rel.removesuffix("/Cargo.toml")
        manifest = load_toml(root, rel)
        pkg = manifest.get("package")
        if not isinstance(pkg, dict) or not isinstance(pkg.get("name"), str):
            raise InputError(f"{rel} has no package name")
        # 製品の workspace の外・非公開であること（配布物に入らない前提）
        if not isinstance(manifest.get("workspace"), dict) or pkg.get("publish") is not False:
            v.append(Violation("tool_not_isolated", "cargo", pkg["name"], "", rel))
        for forbidden in ("patch", "replace"):
            if forbidden in manifest:
                v.append(Violation("forbidden_source", "cargo", forbidden, "", rel))
        tables: list[dict[str, Any]] = []
        for t in TOOL_DEP_TABLES:
            if t in manifest:
                tables.append(_toml_table(manifest[t], f"{rel} {t}"))
        for tname, cfg in _toml_table(manifest.get("target", {}), f"{rel} target").items():
            cfg = _toml_table(cfg, f"{rel} target.{tname}")
            tables += [
                _toml_table(cfg[t], f"{rel} target.{tname}.{t}")
                for t in TOOL_DEP_TABLES
                if t in cfg
            ]
        direct: set[tuple[str, str]] = set()
        for table in tables:
            for name, spec in table.items():
                if isinstance(spec, dict) and set(spec) == {"version"}:
                    spec = spec["version"]
                m = CARGO_PIN_RE.fullmatch(spec) if isinstance(spec, str) else None
                if not TOOL_DEP_RE.fullmatch(name):
                    v.append(Violation("tool_dependency_not_allowed", "cargo", name, "", rel))
                elif m is None:
                    v.append(Violation("pin_violation", "cargo", name, "", rel))
                else:
                    direct.add((name, m.group(1)))
        for name, ver in sorted(direct):
            declared.add((tool, name, ver))
            if (tool, name, ver) not in ledger:
                v.append(Violation("unapproved_dependency", "cargo", name, ver, rel))
        rel_deny = f"{tool}/deny.toml"
        if not (root / rel_deny).is_file() or (root / rel_deny).is_symlink():
            v.append(Violation("tool_missing_deny_config", "cargo", pkg["name"], "", rel_deny))
        # 推移的依存は、タグの fandhe-ai の Cargo.lock から抜いた一覧と全件一致させる。
        # 一覧を変えたら台帳の transitive_sha256 も変わるため、承認の記録なしでは通らない
        versions = {ver for _name, ver in direct}
        tag = next(iter(versions)) if len(versions) == 1 else None
        if len(versions) > 1:
            v.append(Violation("tool_version_mismatch", "cargo", pkg["name"], "", rel))
        rel_list = f"{tool}/{TOOL_TRANSITIVE_LIST}"
        allowed: set[tuple[str, str, str]] = set()
        if not (root / rel_list).exists():
            v.append(Violation("tool_missing_transitive_list", "cargo", pkg["name"], "", rel_list))
        else:
            raw_list, list_source, allowed = _transitive_list(root, rel_list)
            if tag is not None and list_source != FANDHE_AI_LOCK_URL.format(version=tag):
                v.append(Violation("transitive_list_source_mismatch", "cargo", "", "", rel_list))
            digest = hashlib.sha256(raw_list).hexdigest()
            for (t, name, ver), entry in ledger.items():
                if t == tool and (name, ver) in direct and entry["transitive_sha256"] != digest:
                    v.append(Violation("unapproved_transitive_list", "cargo", name, ver, rel_list))
        rel_lock = f"{tool}/Cargo.lock"
        packages = load_toml(root, rel_lock).get("package")
        if not isinstance(packages, list):
            raise InputError(f"{rel_lock} package list is invalid")
        locked: set[tuple[str, str]] = set()
        for p in packages:
            if not isinstance(p, dict) or not isinstance(p.get("name"), str):
                raise InputError(f"{rel_lock} has an invalid package entry")
            name, version, source = p["name"], _lock_version(p, rel_lock), p.get("source")
            if source == CRATES_IO_SOURCE:
                locked.add((name, version))
                # fandhe-ai 系は fandhe-ai の lock では path 依存で checksum を持たないため、
                # タグと同じ版であることだけを見る（crates.io の公開版は版ごとに不変）。
                # タグが決まらない（直接依存が 0 件・版が混在）と一覧の出典を照合できないため、
                # 何も許さない
                if TOOL_DEP_RE.fullmatch(name):
                    ok = version == tag
                else:
                    ok = tag is not None and (name, version, p.get("checksum")) in allowed
                if not ok:
                    v.append(Violation("unapproved_transitive", "cargo", name, version, rel_lock))
            elif source is not None or name != pkg["name"]:
                v.append(Violation("forbidden_source", "cargo", name, version, rel_lock))
        for name, ver in sorted(direct - locked):
            v.append(Violation("missing_in_lock", "cargo", name, ver, rel_lock))
    for _tool, name, ver in sorted(set(ledger) - declared):
        v.append(Violation("stale_record", "cargo", name, ver, LEDGER_NAME))


# `[tool.uv]` で読み飛ばしてよいキー（依存・ソース・索引を変えないもの）。それ以外の未知のキー
# （sources・index・override-dependencies 等）は依存の解決を変えうるため fail-closed にする。
UV_SAFE_KEYS = {"required-version", "package", "environments", "default-groups"}
PROJECT_DEP_KEYS = {"dependencies", "optional-dependencies"}


def _str_list(value: Any, what: str) -> list[Any]:
    """依存宣言のリストであることを検証する（形式不正は入力不正として 64）。"""
    if value is None:
        return []
    if not isinstance(value, list):
        raise InputError(f"pyproject {what} must be a list")
    return list(value)


def _py_requirements(pyproject: dict[str, Any]) -> list[tuple[Any, str]]:
    """pyproject の全依存宣言を平坦化する（REQ-38・#165）。

    対象は `[project].dependencies`・`[project.optional-dependencies]`・PEP 735 の
    `[dependency-groups]`（`include-group` は参照先の実在だけ確認）・`[tool.uv].dev-dependencies`。
    各要求は (要求, 区分) で返す。区分は本番（dependencies・optional）か dev（groups・
    tool.uv.dev-dependencies）で、台帳の layers との照合に使う。
    型が不正なセクション・未知の `[tool.uv]` キー・`dynamic` の依存は InputError（fail-closed）。
    """
    reqs: list[tuple[Any, str]] = []
    project = _toml_table(pyproject.get("project", {}), "pyproject [project]")
    dynamic = project.get("dynamic", [])
    if not isinstance(dynamic, list) or not all(isinstance(d, str) for d in dynamic):
        raise InputError("pyproject dynamic must be a list of strings")
    if PROJECT_DEP_KEYS & set(dynamic):
        raise InputError("pyproject dynamic dependencies cannot be verified")
    reqs.extend((r, "prod") for r in _str_list(project.get("dependencies"), "project.dependencies"))
    opt = _toml_table(project.get("optional-dependencies", {}), "pyproject optional-dependencies")
    for name, items in opt.items():
        reqs.extend((r, "prod") for r in _str_list(items, f"optional-dependencies.{name}"))
    groups = _toml_table(pyproject.get("dependency-groups", {}), "pyproject dependency-groups")
    group_names = {norm_py(g) for g in groups}
    for gname, items in groups.items():
        for item in _str_list(items, f"dependency-groups.{gname}"):
            if isinstance(item, dict):
                target = item.get("include-group")
                if set(item) != {"include-group"} or not isinstance(target, str):
                    raise InputError("pyproject dependency-groups entry is not understood")
                if norm_py(target) not in group_names:
                    raise InputError("pyproject include-group references an unknown group")
            else:
                reqs.append((item, "dev"))
    tool = _toml_table(pyproject.get("tool", {}), "pyproject [tool]")
    if "uv" in tool:
        uv = _toml_table(tool["uv"], "pyproject [tool.uv]")
        for key in uv:
            if key != "dev-dependencies" and key not in UV_SAFE_KEYS:
                raise InputError("pyproject [tool.uv] has an unverifiable key")
        reqs.extend(
            (r, "dev") for r in _str_list(uv.get("dev-dependencies"), "tool.uv.dev-dependencies")
        )
    return reqs


def _py_build_requirements(pyproject: dict[str, Any]) -> list[Any]:
    """`[build-system].requires`（ビルド時依存）を返す。uv.lock には現れない。

    `[build-system]` の省略は許す（PEP 518 の既定）。あるのに表でない・`requires` が無い・
    リストでない場合は入力不正（64）。黙って空扱いにしない（REQ-38・#165）。
    """
    if "build-system" not in pyproject:
        return []
    bs = _toml_table(pyproject["build-system"], "pyproject [build-system]")
    req = bs.get("requires")
    if not isinstance(req, list):
        raise InputError("pyproject [build-system].requires must be a list")
    return list(req)


def check_pypi(
    root: Path, ledger: dict[str, dict[tuple[str, str], dict[str, Any]]], v: list[Violation]
) -> None:
    """Python 側（pyproject・uv.lock）を台帳と照合する。"""
    rel_py, rel_lock = "trainer/pyproject.toml", "trainer/uv.lock"
    pyproject = load_toml(root, rel_py)
    project = pyproject.get("project")
    if not isinstance(project, dict) or not isinstance(project.get("name"), str):
        raise InputError("pyproject.toml has no project name")
    own = norm_py(project["name"])

    # 配置先の層は manifest のあるディレクトリ名（`trainer/pyproject.toml` なら trainer 層）。
    layer = rel_py.split("/", 1)[0]
    manifest_direct: set[tuple[str, str]] = set()
    # ビルド時依存（build）は uv.lock に載らないため、固定と承認記録だけを照合する
    build_direct: set[tuple[str, str]] = set()
    declared = _py_requirements(pyproject) + [
        (r, "build") for r in _py_build_requirements(pyproject)
    ]
    for req, cat in declared:
        m = PY_REQ_RE.fullmatch(req) if isinstance(req, str) else None
        if m is None:
            v.append(Violation("pin_violation", "pypi", str(req)[:80], "", rel_py))
            continue
        key = (norm_py(m.group(1)), m.group(3))
        (build_direct if cat == "build" else manifest_direct).add(key)
        entry = ledger["direct"].get(key)
        if entry is None:
            v.append(Violation("unapproved_dependency", "pypi", key[0], key[1], rel_py))
            continue
        if norm_extras(m.group(2)) != entry["extras"]:
            v.append(Violation("extras_mismatch", "pypi", key[0], key[1], rel_py))
        # 区分ごとの配置層（Cargo 側と同じ表現）。dev は `<層>(dev)`・build は `<層>(build)` でも可
        allowed = set(entry["layers"])
        if layer not in allowed and not (cat != "prod" and f"{layer}({cat})" in allowed):
            v.append(Violation("unapproved_layer", "pypi", key[0], key[1], rel_py))
    for key in ledger["direct"]:
        if key not in manifest_direct and key not in build_direct:
            v.append(Violation("stale_record", "pypi", key[0], key[1], LEDGER_NAME))

    lock = load_toml(root, rel_lock)
    packages = lock.get("package")
    if not isinstance(packages, list):
        raise InputError("uv.lock package list is invalid")
    locked_seen: set[tuple[str, str]] = set()
    for p in packages:
        if not isinstance(p, dict) or not isinstance(p.get("name"), str):
            raise InputError("uv.lock has an invalid package entry")
        name, version = norm_py(p["name"]), _lock_version(p, "uv.lock")
        source = p.get("source")
        if not isinstance(source, dict):
            raise InputError("uv.lock package has no source")
        if set(source) == {"registry"} and source["registry"] == PYPI_SOURCE:
            key = (name, version)
            locked_seen.add(key)
            if key not in ledger["direct"] and key not in ledger["locked"]:
                v.append(Violation("unapproved_locked_package", "pypi", name, version, rel_lock))
        elif set(source) == {"virtual"} and source["virtual"] == "." and name == own:
            continue
        else:
            v.append(Violation("forbidden_source", "pypi", name, version, rel_lock))
    for key in ledger["locked"]:
        if key not in locked_seen:
            v.append(Violation("stale_record", "pypi", key[0], key[1], LEDGER_NAME))
    # 逆方向: manifest にある承認済みの直接依存が、lock に同じ版で現れること
    for key in sorted(manifest_direct):
        if key not in locked_seen:
            v.append(Violation("missing_in_lock", "pypi", key[0], key[1], rel_lock))


def run(root: Path) -> tuple[int, dict[str, Any]]:
    """照合を実行し、(終了コード, 出力 JSON の辞書) を返す。"""
    try:
        ledger = load_ledger(root)
        violations: list[Violation] = []
        check_cargo(root, ledger["cargo"], violations)
        check_pypi(root, ledger["pypi"], violations)
        check_cargo_tools(root, ledger["cargo_tools"], violations)
    except InputError as exc:
        return EXIT_INVALID_INPUT, {
            "status": "invalid_input",
            "code": EXIT_INVALID_INPUT,
            "message": str(exc),
            "violation_count": 0,
            "violations": [],
        }
    shown = [x.as_dict() for x in violations[:MAX_VIOLATIONS]]
    if violations:
        return EXIT_JUDGED_FAIL, {
            "status": "judged_fail",
            "code": EXIT_JUDGED_FAIL,
            "message": "dependency changes without an approval record",
            "violation_count": len(violations),
            "violations_truncated": len(violations) > MAX_VIOLATIONS,
            "violations": shown,
        }
    return EXIT_OK, {
        "status": "ok",
        "code": EXIT_OK,
        "violation_count": 0,
        "violations": [],
    }


class _ArgumentError(Exception):
    """コマンドライン引数の不正（argparse の usage 出力・SystemExit を避けるための例外）。"""


class _JsonArgumentParser(argparse.ArgumentParser):
    """引数エラーで stderr へ usage を出さず `_ArgumentError` を送出する parser。"""

    def error(self, message: str) -> NoReturn:
        raise _ArgumentError(message)


def main(argv: list[str]) -> int:
    """エントリポイント。例外は最後に runtime_error(70) へ写す（REQ-21）。"""
    try:
        parser = _JsonArgumentParser(description=__doc__.splitlines()[0])
        parser.add_argument("--root", required=True, type=Path, help="repository root")
        try:
            args = parser.parse_args(argv)
        except _ArgumentError as exc:
            # 引数不正も「stdout に JSON 1 つ」の契約に揃え、invalid_input(64) で返す
            payload = {
                "status": "invalid_input",
                "code": EXIT_INVALID_INPUT,
                "message": f"invalid arguments: {exc}",
                "violation_count": 0,
                "violations": [],
            }
            sys.stdout.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")
            return EXIT_INVALID_INPUT
        except SystemExit as exc:  # --help（終了コード 0）のみ。usage は argparse が出力済み
            return EXIT_OK if exc.code in (0, None) else EXIT_INVALID_INPUT
        code, payload = run(args.root)
    except Exception:  # 予期しない例外も JSON 1 つと終了コード 70 に揃える
        code, payload = (
            EXIT_RUNTIME_ERROR,
            {
                "status": "runtime_error",
                "code": EXIT_RUNTIME_ERROR,
                "message": "unexpected error",
                "violation_count": 0,
                "violations": [],
            },
        )
    sys.stdout.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
