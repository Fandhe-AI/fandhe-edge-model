//! `infer --text` の判定履歴（issue #711。REQ-33・REQ-38・REQ-39。証拠種別: テストハーネス〔実バイナリ・合成パッケージ〕）。
//!
//! 共有 fixture の C1 で組んだパッケージを使う。置き場所は `FANDHE_EDGE_SERVE_DIR` で `/tmp` 直下の短い
//! 一時ディレクトリへ向ける（macOS の `sun_path` は 104 バイトまで）。

#![cfg(any(target_os = "linux", target_os = "macos"))]

#[path = "support/cli_env.rs"]
mod cli_env;

use std::collections::hash_map::RandomState;
use std::ffi::OsStr;
use std::fs;
use std::hash::BuildHasher;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt, symlink};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const C1_DEFINITION: &str = r#"{"schema":"fandhe-edge-model-definition/v1","name":"kv","version":1,"judgment_type":"single_select","options":[{"id":"alpha","display_name":"a","description":"d"},{"id":"beta","display_name":"b","description":"d"},{"id":"gamma","display_name":"g","description":"d"}],"io":{"input":"bytes"}}"#;

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn workspace(tag: &str) -> PathBuf {
    let ws = fresh_root(&std::env::temp_dir(), &format!("fe-hist-ws-{tag}"));
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let c = ws.join("c");
    fs::create_dir_all(&c).expect("mkdir");
    let onnx = fs::read(root.join("onnx_parity/c1.onnx")).expect("fixture onnx");
    let sha = fandhe_edge_core::hash::Sha256Digest::of_bytes(&onnx).to_hex();
    fs::write(c.join("model.onnx"), &onnx).expect("write onnx");
    fs::write(
        c.join("artifact.json"),
        format!(
            r#"{{"kind":"c1","kind_version":1,"max_bytes":48,"label_order":["alpha","beta","gamma"],"onnx_file":"model.onnx","onnx_sha256":"{sha}"}}"#
        ),
    )
    .expect("write meta");
    fs::write(c.join("definition.json"), C1_DEFINITION).expect("write definition");
    ws
}

/// `/tmp` 直下の短い置き場所（ディレクトリ自体は作らない）。
/// 実行ごとに推測できない名前の root を、作成時から 0700 で排他的に作る（既にあれば失敗し、残った同名の
/// ディレクトリを使い回さない。AGENTS.md「テストの一時ディレクトリ」・#794）。消すのはこの root だけ。
fn fresh_root(parent: &Path, prefix: &str) -> PathBuf {
    let key = RandomState::new().hash_one(SEQ.fetch_add(1, Ordering::SeqCst));
    let root = parent.join(format!("{prefix}-{key:016x}"));
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .expect("fresh root");
    root
}

/// [`dir_for`] などが返す置き場所の root（このテストが作った親）を消す。
fn remove_root(dir: &Path) {
    if let Some(root) = dir.parent() {
        let _ = fs::remove_dir_all(root);
    }
}

fn dir_for(tag: &str) -> PathBuf {
    // 置き場所そのものは作らず、排他的に作った root の下の未作成の経路を返す（CLI が 0700 で作る）。
    fresh_root(Path::new("/tmp"), &format!("fe-hs-{tag}")).join("d")
}

/// 持つディレクトリを Drop で消す（アサーションが失敗しても残さない）。中身はこのテストが作ったものに限る。
struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `child` の終了を `limit` まで待つ。待つ間は `tick` を繰り返し呼ぶ。
/// - 戻り値: 終了した状態。期限を超えたら kill・wait で回収して `None`
fn wait_until(child: &mut Child, limit: Duration, mut tick: impl FnMut()) -> Option<ExitStatus> {
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        tick();
        if let Some(status) = child.try_wait().expect("wait") {
            return Some(status);
        }
        thread::sleep(Duration::from_millis(10));
    }
    let _ = child.kill();
    let _ = child.wait();
    None
}

/// #808: 期限を超えた子プロセスは `None` で返り、回収済みになる。止まる `infer` の代わりに `sleep` を使う。
#[test]
fn issue808_wait_until_kills_and_reaps_on_timeout() {
    let mut child = Command::new("sleep")
        .arg("60")
        .spawn()
        .expect("spawn sleep");
    let mut ticks = 0;
    let started = Instant::now();
    assert_eq!(
        wait_until(&mut child, Duration::from_millis(200), || ticks += 1),
        None
    );
    assert!(started.elapsed() < Duration::from_secs(30));
    assert!(ticks > 0);
    // 回収済みなら終了状態（kill のシグナル 9）が手元に残る。
    let status = child.try_wait().expect("try_wait").expect("reaped");
    assert_eq!(
        std::os::unix::process::ExitStatusExt::signal(&status),
        Some(9)
    );
}

struct Server {
    child: Option<Child>,
    dir: PathBuf,
}

impl Server {
    fn start(ws: &Path, dir: &Path) -> Self {
        let child = crate::cli_env::fandhe_edge()
            .args(["serve", "--package", "c"])
            .current_dir(ws)
            .env("FANDHE_EDGE_SERVE_DIR", dir)
            .env_remove("FANDHE_EDGE_NO_SERVE")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn serve");
        let server = Self {
            child: Some(child),
            dir: dir.to_path_buf(),
        };
        let sock = dir.join(fandhe_edge_cli::serve::SOCKET_FILE);
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if fs::metadata(&sock).is_ok_and(|m| m.permissions().mode() & 0o777 == 0o600)
                && UnixStream::connect(&sock).is_ok()
            {
                return server;
            }
            thread::sleep(Duration::from_millis(20));
        }
        panic!("serve did not become ready");
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        remove_root(&self.dir);
    }
}

struct Run {
    code: Option<i32>,
    stdout: Vec<u8>,
    stderr: String,
}

fn infer_args(ws: &Path, dir: &Path, history: Option<&str>, no_serve: bool, args: &[&str]) -> Run {
    let mut cmd = crate::cli_env::fandhe_edge();
    cmd.arg("infer")
        .args(args)
        .current_dir(ws)
        .env("FANDHE_EDGE_SERVE_DIR", dir)
        .env_remove("FANDHE_EDGE_HISTORY")
        .stdin(Stdio::null());
    if let Some(h) = history {
        cmd.env("FANDHE_EDGE_HISTORY", h);
    }
    if no_serve {
        cmd.env("FANDHE_EDGE_NO_SERVE", "1");
    } else {
        cmd.env_remove("FANDHE_EDGE_NO_SERVE");
    }
    let out = cmd.output().expect("run");
    Run {
        code: out.status.code(),
        stdout: out.stdout,
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn infer(ws: &Path, dir: &Path, history: Option<&str>, no_serve: bool, package: &str) -> Run {
    infer_args(
        ws,
        dir,
        history,
        no_serve,
        &["--package", package, "--text", "hello \"world\""],
    )
}

fn lines(dir: &Path, name: &str) -> Vec<String> {
    fs::read_to_string(dir.join(name))
        .expect("read history")
        .lines()
        .map(str::to_string)
        .collect()
}

fn field<'a>(line: &'a str, key: &str) -> &'a str {
    // 欄の値の先頭（次の `,"` まで）を返す簡易取り出し。output は呼び出し側で別に比べる。
    let pat = format!("\"{key}\":");
    let start = line.find(&pat).expect("field") + pat.len();
    let rest = &line[start..];
    let end = rest.find(",\"").unwrap_or(rest.len() - 1);
    &rest[..end]
}

/// REQ-33・REQ-38・#787・#789・#803: テストが起動する `fandhe-edge` は、利用者の履歴の設定を引き継がない。
/// 親が `FANDHE_EDGE_HISTORY=1` と置き場所を持っていても、[`cli_env::isolate`] は `FANDHE_EDGE_HISTORY` を
/// 外して置き場所を空にし、その後の `infer --text` は親の置き場所に何も作らない。対照として、断たなければ
/// 親の置き場所へ 1 行書く。直接の起動と、`scripts/cli-infer-noninteractive.sh` を `sh` で起動する経路
/// （`isolate` で包むのはスクリプトを起動する `sh`）の両方で確かめる。確かめるのは履歴の分離だけで、両経路とも
/// `FANDHE_EDGE_NO_SERVE=1` で常駐へ接続しないため、常駐の分離はここでは確かめない
/// （下の `issue806_isolate_does_not_connect_to_inherited_serve` が確かめる）。起動の組み方は [`infer_launcher`]。
#[test]
fn issue787_isolate_drops_inherited_history_settings() {
    let ws = workspace("iso");
    let run = |user_dir: &Path, isolated: bool, via_script: bool| {
        let mut cmd = infer_launcher(via_script);
        cmd.env("FANDHE_EDGE_HISTORY", "1")
            .env("FANDHE_EDGE_SERVE_DIR", user_dir)
            .env("FANDHE_EDGE_NO_SERVE", "1");
        if isolated {
            cli_env::isolate(&mut cmd);
            let envs: Vec<_> = cmd.get_envs().collect();
            assert!(envs.contains(&(OsStr::new("FANDHE_EDGE_HISTORY"), None)));
            assert!(envs.contains(&(OsStr::new("FANDHE_EDGE_SERVE_DIR"), Some(OsStr::new("")))));
        }
        let out = cmd
            .args(["--package", "c", "--text", "hello"])
            .current_dir(&ws)
            .stdin(Stdio::null())
            .output()
            .expect("run");
        assert_eq!(
            out.status.code(),
            Some(0),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    for via_script in [false, true] {
        let user_dir = dir_for("iso-user");
        run(&user_dir, true, via_script);
        assert!(!user_dir.exists(), "via_script={via_script}");
        remove_root(&user_dir);
        let control = dir_for("iso-control");
        run(&control, false, via_script);
        assert_eq!(
            lines(&control, "history.jsonl").len(),
            1,
            "via_script={via_script}"
        );
        remove_root(&control);
    }
    let _ = fs::remove_dir_all(&ws);
}

/// `infer` を直接（`fandhe-edge infer`）か、`scripts/cli-infer-noninteractive.sh` を `sh` で起動するコマンド。
/// 後者は `isolate` で包むのがスクリプトを起動する `sh` になる。スクリプト経由では利用者の実行記録の置き場所
/// （`FANDHE_EDGE_RECORD_DIR`）と期限（`FANDHE_EDGE_TIMEOUT_SECS`）も外す（記録を利用者の置き場所に作らない・
/// 置き場所が無いと終了コード 64 で落ちる・期限で落ちる、を避ける）。親の `FANDHE_EDGE_REEXEC`・
/// `POSIXLY_CORRECT` も外す（あるとスクリプトが bash で起動し直せず、CLI の前に終了コード 70 で終わる）。
fn infer_launcher(via_script: bool) -> Command {
    let bin = env!("CARGO_BIN_EXE_fandhe-edge");
    if via_script {
        let script =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/cli-infer-noninteractive.sh");
        let mut c = Command::new("sh");
        c.arg(script)
            .env("FANDHE_EDGE_BIN", bin)
            .env_remove("FANDHE_EDGE_RECORD_DIR")
            .env_remove("FANDHE_EDGE_TIMEOUT_SECS")
            .env_remove("FANDHE_EDGE_REEXEC")
            .env_remove("POSIXLY_CORRECT");
        c
    } else {
        let mut c = Command::new(bin);
        c.arg("infer");
        c
    }
}

/// REQ-33・REQ-38・#806: [`cli_env::isolate`] の後の `infer --text` は、親の環境が指す常駐へ接続しない。
/// 常駐の偽物として、置き場所（0700）に自前のソケットを置き、受け付けた接続はすぐ閉じる（クライアントは応答の
/// 前に閉じられたとみて単独で判定する）。親は `FANDHE_EDGE_SERVE_DIR` をその置き場所へ向け、`HOME` も既定の
/// 置き場所（`$HOME/Library/Application Support/fandhe-edge`）が同じ所になる一時ディレクトリへ向ける。
/// スクリプトが常駐先を親の値・既定の置き場所へ設定し直したり、`FANDHE_EDGE_SERVE_DIR` を外したりすれば
/// 接続が来て落ちる。対照として、断たなければ同じソケットへ接続が来る。直接の起動とスクリプト経由の両方で確かめる。
/// 「来ない」は時間で待たず、起動が終わった後に受付の待ち行列を空になるまで読み、対照と同じ経路で数える
/// （起動の間に張られた接続は、終わった後も待ち行列に残る）。
#[test]
fn issue806_isolate_does_not_connect_to_inherited_serve() {
    let ws = TempDir(workspace("iso-srv"));
    let home = TempDir(fresh_root(Path::new("/tmp"), "fe-hh"));
    let dir = home.0.join("Library/Application Support/fandhe-edge");
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&dir)
        .expect("serve dir");
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).expect("chmod");
    let listener = UnixListener::bind(dir.join(fandhe_edge_cli::serve::SOCKET_FILE)).expect("bind");
    listener.set_nonblocking(true).expect("nonblocking");
    // 待ち行列にある接続を受け付けてすぐ閉じ、その数を返す（WouldBlock で空）。
    let drain = || {
        let mut n = 0;
        loop {
            match listener.accept() {
                Ok(_) => n += 1,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return n,
                Err(e) => panic!("accept: {e}"),
            }
        }
    };
    let run = |isolated: bool, via_script: bool| {
        let mut cmd = infer_launcher(via_script);
        cmd.env("HOME", &home.0)
            .env("FANDHE_EDGE_SERVE_DIR", &dir)
            .env_remove("FANDHE_EDGE_NO_SERVE")
            .env_remove("FANDHE_EDGE_HISTORY");
        if isolated {
            cli_env::isolate(&mut cmd);
        }
        let mut child = cmd
            .args(["--package", "c", "--text", "hello"])
            .current_dir(&ws.0)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn");
        // 接続した側が応答を待って止まらないよう、起動の間も受け付けては閉じる。
        let mut accepted = 0;
        let status = wait_until(&mut child, Duration::from_secs(60), || accepted += drain())
            .unwrap_or_else(|| {
                panic!("infer did not exit: isolated={isolated} via_script={via_script}")
            });
        assert_eq!(status.code(), Some(0), "via_script={via_script}");
        accepted + drain()
    };
    for via_script in [false, true] {
        assert_eq!(run(true, via_script), 0, "via_script={via_script}");
        assert!(run(false, via_script) > 0, "via_script={via_script}");
    }
}

/// #787・#796: cli の結合テストは `fandhe-edge` を `cli_env::fandhe_edge()`（スクリプト経由は `cli_env::isolate`）で
/// 作る。`tests` 配下の Rust ソースを再帰的にたどってバイナリのパスの出現をファイルごとに数え、下の許可した
/// ファイル（`tests` からの相対パス）・件数と違えば失敗する（コメント・改行・変数の束縛に関係なく数える。許可して
/// いない出現はコメントの中でも失敗する）。許可したファイルは見つからなければ 0 件として照合し、消す・`.rs` 以外へ
/// 改名するのも差異にする。走査はシンボリックリンクをたどらず、見つけたら失敗する（リンク先の `.rs` も Cargo が
/// 読みうるので、黙って外さない）。集計は `tests` からの相対パス（`PathBuf`）で行い、文字列へ置き換えない。
/// 確かめるのは出現数だけで、許可したファイルの起動に `isolate` が付いているかは確かめない（直接とスクリプト経由の
/// 起動が受け取る環境は上の `issue787_isolate_drops_inherited_history_settings` が挙動で確かめる）。
#[test]
fn issue787_tests_build_cli_command_through_cli_env() {
    // 各出現が利用者の履歴・常駐の設定を引き継がない理由。
    let allowed: &[(&str, usize)] = &[
        // 共通ヘルパー自身。履歴・常駐の設定を外したコマンドを返す。
        ("support/cli_env.rs", 1),
        // 上の対照のテストと umask のテスト。`FANDHE_EDGE_SERVE_DIR` を自前の一時ディレクトリへ向ける。
        ("infer_history.rs", 2),
        // umask のテストと、既定の置き場所の常駐の対照。置き場所・`HOME` を自前の一時ディレクトリへ向ける。
        ("infer_serve.rs", 2),
        // `GuardedCommand` の worker（`WORKER_ENV`）。worker は履歴を書かず、常駐へも委ねない。
        ("infer_qwen2_load_limits.rs", 1),
        // スクリプトへ渡すパス。スクリプトを起動する `sh` を `cli_env::isolate` で包む。
        ("bash_noninteractive.rs", 1),
        ("sandbox_pipeline_real_trainer.rs", 1),
        ("sandbox_run_script.rs", 1),
    ];
    let needle = concat!("\"CARGO_BIN_", "EXE_fandhe-edge\"");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut found = std::collections::BTreeMap::new();
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("tests dir") {
            let entry = entry.expect("entry");
            // `DirEntry::file_type` はリンク先をたどらない。リンクは数えずに失敗させる。
            let ty = entry.file_type().expect("file type");
            let path = entry.path();
            assert!(!ty.is_symlink(), "symlink under tests: {}", path.display());
            if ty.is_dir() {
                stack.push(path);
            } else if ty.is_file() && path.extension().is_some_and(|e| e == "rs") {
                let rel = path.strip_prefix(&root).expect("under tests").to_path_buf();
                let n = fs::read_to_string(&path)
                    .expect("read test source")
                    .matches(needle)
                    .count();
                found.insert(rel, n);
            }
        }
    }
    for (name, _) in allowed {
        found.entry(PathBuf::from(name)).or_insert(0);
    }
    let extra: Vec<_> = found
        .into_iter()
        .filter_map(|(name, n)| {
            let limit = allowed
                .iter()
                .find(|(f, _)| Path::new(f) == name)
                .map_or(0, |(_, l)| *l);
            (n != limit).then_some((name, n, limit))
        })
        .collect();
    assert_eq!(extra, Vec::<(PathBuf, usize, usize)>::new());
}

/// REQ-33・#711: 環境変数なし・`"1"` 以外では置き場所に何も作られない。
#[test]
fn history_disabled_creates_nothing() {
    let (ws, dir) = (workspace("off"), dir_for("off"));
    for h in [None, Some("0"), Some("true"), Some("")] {
        let run = infer(&ws, &dir, h, true, "c");
        assert_eq!(run.code, Some(0));
        assert!(!dir.exists(), "{h:?}");
    }
    remove_root(&dir);
    let _ = fs::remove_dir_all(&ws);
}

/// REQ-33・#711: 単独で 1 件 1 行。欄が期待どおりで、stdout・終了コードは無効のときと同一。
#[test]
fn history_standalone_one_line_and_output_unchanged() {
    let (ws, dir) = (workspace("solo"), dir_for("solo"));
    let off = infer(&ws, &dir, None, true, "c");
    let on = infer(&ws, &dir, Some("1"), true, "c");
    assert_eq!(on.code, off.code);
    assert_eq!(on.stdout, off.stdout);
    assert_eq!(on.stderr, off.stderr);
    let l = lines(&dir, "history.jsonl");
    assert_eq!(l.len(), 1);
    let line = &l[0];
    let stdout = String::from_utf8(on.stdout).expect("utf8");
    // output は JSON として読み直した値（キーは辞書順）で入るため、バイト列ではなく中身で照合する。
    for needle in [r#""predicted_label":"beta""#, r#""status":"ok""#] {
        assert!(stdout.contains(needle) && line.contains(needle), "{line}");
    }
    assert!(
        line.contains(r#""output":{"id":"input","predicted_label":"beta""#),
        "{line}"
    );
    assert!(line.contains(r#""text":"hello \"world\"""#), "{line}");
    assert_eq!(field(line, "exit_code"), "0");
    assert!(line.contains(r#""package":"c""#), "{line}");
    assert!(
        line.contains(&format!(
            "\"cli_version\":\"{}\"",
            env!("CARGO_PKG_VERSION")
        )),
        "{line}"
    );
    let mode = |p: PathBuf| fs::metadata(p).expect("meta").permissions().mode() & 0o777;
    assert_eq!(mode(dir.clone()), 0o700);
    assert_eq!(mode(dir.join("history.jsonl")), 0o600);
    let _ = fs::remove_dir_all(&ws);
    remove_root(&dir);
}

/// REQ-33・#711: 常駐経由（stderr が `serve: delegated`）でも 1 行。
#[test]
fn history_via_serve_one_line() {
    let (ws, dir) = (workspace("srv"), dir_for("srv"));
    let _server = Server::start(&ws, &dir);
    let run = infer(&ws, &dir, Some("1"), false, "c");
    assert_eq!(run.stderr.trim_end(), "serve: delegated");
    assert_eq!(run.code, Some(0));
    let l = lines(&dir, "history.jsonl");
    assert_eq!(l.len(), 1);
    assert_eq!(field(&l[0], "exit_code"), "0");
    assert!(l[0].contains(r#""text":"hello \"world\"""#), "{}", l[0]);
    assert!(
        l[0].contains(r#""output":{"id":"input","predicted_label":"beta""#),
        "{}",
        l[0]
    );
    assert!(l[0].contains(r#""status":"ok""#), "{}", l[0]);
    let _ = fs::remove_dir_all(&ws);
}

/// REQ-21・#711: エラーで終わる infer でも 1 行残り、exit_code は実際の値。
#[test]
fn history_records_error_exit() {
    let (ws, dir) = (workspace("err"), dir_for("err"));
    let on = infer(&ws, &dir, Some("1"), true, "nope");
    let off_dir = dir_for("err2");
    let off = infer(&ws, &off_dir, None, true, "nope");
    remove_root(&off_dir);
    assert_eq!(on.code, Some(64));
    assert_eq!(on.stdout, off.stdout);
    let l = lines(&dir, "history.jsonl");
    assert_eq!(l.len(), 1);
    assert_eq!(field(&l[0], "exit_code"), "64");
    assert!(
        l[0].contains(r#""output":{"code":"invalid_input""#),
        "{}",
        l[0]
    );
    let _ = fs::remove_dir_all(&ws);
    remove_root(&dir);
}

/// REQ-39・#711: 置き場所が 0755・history.jsonl が symlink なら書かれず、stdout・終了コードは変わらない。
#[test]
fn history_refuses_unsafe_locations() {
    let (ws, dir) = (workspace("bad"), dir_for("bad"));
    let off = infer(&ws, &dir, None, true, "c");
    fs::create_dir_all(&dir).expect("mkdir");
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).expect("chmod");
    let on = infer(&ws, &dir, Some("1"), true, "c");
    assert_eq!((on.code, &on.stdout), (off.code, &off.stdout));
    assert_eq!(fs::read_dir(&dir).expect("ls").count(), 0);

    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).expect("chmod");
    let target = ws.join("target.txt");
    fs::write(&target, "keep").expect("write");
    symlink(&target, dir.join("history.jsonl")).expect("symlink");
    let on = infer(&ws, &dir, Some("1"), true, "c");
    assert_eq!((on.code, &on.stdout), (off.code, &off.stdout));
    assert_eq!(fs::read_to_string(&target).expect("read"), "keep");
    let _ = fs::remove_dir_all(&ws);
    remove_root(&dir);
}

/// REQ-39・#711: 置き場所を作った後にパス指定で権限を直さない。umask で 0700 にならなかった置き場所（0500）は
/// そのまま残り、履歴は書かれず、stdout・終了コードは変わらない。
#[test]
fn history_does_not_chmod_created_dir() {
    let (ws, dir) = (workspace("umask"), dir_for("umask"));
    let off = baseline(&ws);
    let out = Command::new("/bin/sh")
        .args(["-c", "umask 277; exec \"$0\" \"$@\""])
        .arg(env!("CARGO_BIN_EXE_fandhe-edge"))
        .args(["infer", "--package", "c", "--text", "hello \"world\""])
        .current_dir(&ws)
        .env("FANDHE_EDGE_SERVE_DIR", &dir)
        .env("FANDHE_EDGE_HISTORY", "1")
        .env("FANDHE_EDGE_NO_SERVE", "1")
        .stdin(Stdio::null())
        .output()
        .expect("run");
    assert_eq!((out.status.code(), &out.stdout), (off.code, &off.stdout));
    let mode = fs::metadata(&dir).expect("dir").permissions().mode() & 0o777;
    assert_eq!(mode, 0o500);
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).expect("chmod");
    assert_eq!(fs::read_dir(&dir).expect("ls").count(), 0);
    let _ = fs::remove_dir_all(&ws);
    remove_root(&dir);
}

/// 無効のときの結果（stdout・終了コード）。
fn baseline(ws: &Path) -> Run {
    let dir = dir_for("base");
    let run = infer(ws, &dir, None, true, "c");
    remove_root(&dir);
    run
}

fn make_private_dir(dir: &Path) {
    fs::create_dir_all(dir).expect("mkdir");
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).expect("chmod");
}

/// REQ-33・#711・#748: 8 プロセス並列でも 8 行すべてが 1 行 1 JSON で読め、入力がそれぞれちょうど 1 回現れ、終了コードは 0。
/// 意図した欠け（`SAVE_LIMIT` で諦める）は `history_lock_held_skips_without_changing_output` が確かめる。
/// 単体テスト `concurrent_append_line_keeps_every_line` も `append_line` の競合を確かめる。
/// 決定的にするため、置き場所（0700）と空の `history.lock`（0600）を先に作る。`history.lock` の初回作成の競合
/// （guard `private_file` の ENOENT 再試行。#748 の範囲外）をこのテストの対象から外すため。
/// `history.jsonl` はロックの下で作られるので先には作らない。
#[test]
fn history_concurrent_appends_keep_every_line() {
    let (ws, dir) = (workspace("par"), dir_for("par"));
    make_private_dir(&dir);
    fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(dir.join("history.lock"))
        .expect("lock file");
    let handles: Vec<_> = (0..8)
        .map(|i| {
            let (ws, dir) = (ws.clone(), dir.clone());
            thread::spawn(move || {
                let text = format!("input-{i}");
                let run = infer_args(
                    &ws,
                    &dir,
                    Some("1"),
                    true,
                    &["--package", "c", "--text", &text],
                );
                assert_eq!(run.code, Some(0), "{}", run.stderr);
            })
        })
        .collect();
    for h in handles {
        h.join().expect("join");
    }
    let l = lines(&dir, "history.jsonl");
    assert_eq!(l.len(), 8);
    for i in 0..8 {
        let needle = format!(r#""text":"input-{i}""#);
        assert_eq!(l.iter().filter(|x| x.contains(&needle)).count(), 1, "{i}");
    }
    for x in &l {
        assert!(x.starts_with("{\"time\":") && x.ends_with('}'), "{x}");
        assert!(x.contains(r#""output":{"id":"input""#), "{x}");
    }
    let _ = fs::remove_dir_all(&ws);
    remove_root(&dir);
}

/// REQ-33・REQ-39・#711・#748: `history.lock` が取られたままでも、保存は `SAVE_LIMIT` まで待って諦め infer は戻る。
/// 出力・終了コードは同じで履歴は増えない。
#[test]
fn history_lock_held_skips_without_changing_output() {
    let (ws, dir) = (workspace("lock"), dir_for("lock"));
    let off = baseline(&ws);
    make_private_dir(&dir);
    let lock = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(dir.join("history.lock"))
        .expect("lock file");
    lock.lock().expect("lock");
    let started = Instant::now();
    let on = infer(&ws, &dir, Some("1"), true, "c");
    assert!(started.elapsed() < Duration::from_secs(30));
    assert_eq!((on.code, &on.stdout), (off.code, &off.stdout));
    assert!(!dir.join("history.jsonl").exists());
    drop(lock);
    let _ = fs::remove_dir_all(&ws);
    remove_root(&dir);
}

/// REQ-39・#711: `history.jsonl` が FIFO でも止まらず、出力・終了コードは同じ。
#[test]
fn history_fifo_does_not_block() {
    let (ws, dir) = (workspace("fifo"), dir_for("fifo"));
    let off = baseline(&ws);
    make_private_dir(&dir);
    let ok = Command::new("mkfifo")
        .arg(dir.join("history.jsonl"))
        .status()
        .expect("mkfifo")
        .success();
    assert!(ok);
    let started = Instant::now();
    let on = infer(&ws, &dir, Some("1"), true, "c");
    assert!(started.elapsed() < Duration::from_secs(30));
    assert_eq!((on.code, &on.stdout), (off.code, &off.stdout));
    let _ = fs::remove_dir_all(&ws);
    remove_root(&dir);
}

/// REQ-39・#711: 権限の緩い（0644）既存の `history.jsonl` には書かれない。
#[test]
fn history_refuses_loose_existing_file() {
    let (ws, dir) = (workspace("loose"), dir_for("loose"));
    let off = baseline(&ws);
    make_private_dir(&dir);
    fs::write(dir.join("history.jsonl"), "old\n").expect("write");
    fs::set_permissions(dir.join("history.jsonl"), fs::Permissions::from_mode(0o644))
        .expect("chmod");
    let on = infer(&ws, &dir, Some("1"), true, "c");
    assert_eq!((on.code, &on.stdout), (off.code, &off.stdout));
    assert_eq!(
        fs::read_to_string(dir.join("history.jsonl")).expect("read"),
        "old\n"
    );
    let _ = fs::remove_dir_all(&ws);
    remove_root(&dir);
}

/// REQ-33・#711: `--input-file` では書かれない。
#[test]
fn history_skips_input_file() {
    let (ws, dir) = (workspace("file"), dir_for("file"));
    fs::write(ws.join("in.jsonl"), "{\"id\":\"a\",\"input\":\"hello\"}\n").expect("write");
    let run = infer_args(
        &ws,
        &dir,
        Some("1"),
        true,
        &["--package", "c", "--input-file", "in.jsonl"],
    );
    assert_eq!(run.code, Some(0), "{}", run.stderr);
    assert!(!dir.exists());
    remove_root(&dir);
    let _ = fs::remove_dir_all(&ws);
}
