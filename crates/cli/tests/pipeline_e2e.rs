//! 7 工程（`register → inspect → train → evaluate → select → package → infer`）の完走確認
//! （REQ-33 正常系・TASK-33.1-2・#136）。実バイナリ `fandhe-edge` を非対話で順に実行する。
//!
//! # 証拠の種別
//!
//! テストハーネス。学習ワーカーは MLX 不要の**偽ワーカー**（本ファイル自身。下記）で、ONNX は
//! 共有 fixture（`fixtures/onnx_parity/{c1,c3}.onnx`。生成元は同 `PROVENANCE.md`）をそのまま
//! 配置する。学習・validation 予測の中身は実 trainer のものではない（実 trainer での完走は
//! `sandbox_pipeline_real_trainer.rs`〔`#[ignore]`・`make test-trainer-integration`〕。同テストも
//! launcher・`log` が偽物のテストハーネスで、評価データなしの `evaluate`〔`skipped`〕経路のみを
//! 通す）。学習データは本ファイルが生成する合成データのみで、個人情報・機密を含まない。
//!
//! # なぜ `harness = false` の単一バイナリか
//!
//! `crates/train/tests/worker_process.rs` と同じ方式。本ファイル自身を学習ワーカーの `python`
//! として渡し（`<trainer>/.venv/bin/python3` を本バイナリへの symlink にする）、`main()` が
//! argv で「偽ワーカー」か「テストランナー」かを分岐する。`run_train` は子の環境を
//! `env_clear()` するため、環境変数では挙動を渡せない。
//!
//! # 偽ワーカーの挙動
//!
//! 学習リクエストを検証つきで読み、`<root>/<out_dir>` に kind ごとの fixture ONNX と `artifact.json`
//! を置き、結果 JSON を 1 行出す。validation 予測は c1 が常に `alpha`、c3 が入力の先頭の語
//! （合成データの正解ラベルと一致）とする（正解率に差を付けて選定を確認するため）。

#[path = "support/cli_env.rs"]
mod cli_env;

/// `fixtures/qwen2_parity/cases.json` の読み取り（`infer_qwen2_parity.rs` と共有。REQ-41・REQ-28・#662）。
#[cfg(unix)]
#[path = "support/qwen2_cases.rs"]
mod qwen2_cases;

#[cfg(unix)]
mod suite {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Output, Stdio};

    use fandhe_edge_core::definition::Definition;
    use fandhe_edge_core::evaluation_record::{EvaluationRecord, ReproducibilityVerdict};
    use fandhe_edge_core::hash::Sha256Digest;
    use fandhe_edge_train::request::TrainRequest;

    const LABELS: [&str; 3] = ["alpha", "beta", "gamma"];

    /// `c1`・`c3` の既定設定（`fixtures/train_contract/kind_defaults.json` と同じ具体値。
    /// 結果の `config` は「既定値を要求の設定で上書きしたもの」と完全一致する必要がある）。
    const C1_CONFIG: &str = r#"{"ngram_min":1,"ngram_max":4,"min_df":2,"max_features":200000,"C":1.0,"epochs":30,"batch_size":64,"lr":0.5}"#;
    const C3_CONFIG: &str = r#"{"lr":0.001,"weight_decay":0.0001,"epochs":40,"batch_size":64,"emb":64,"filters":128,"widths":[3,5,7],"dropout":0.3}"#;

    /// `autoregressive` の既定設定（`kind_defaults.json` と同じ具体値。REQ-19b・#697）。
    const AR_CONFIG: &str = r#"{"layers":2,"dims":128,"heads":4,"dropout":0.1,"lr":0.0005,"warmup_steps":100,"weight_decay":0.0001,"batch_size":32,"epochs":40}"#;

    fn definition_text() -> String {
        let options: Vec<String> = LABELS
            .iter()
            .map(|l| format!(r#"{{"id":"{l}","display_name":"{l}","description":"dummy"}}"#))
            .collect();
        format!(
            r#"{{"schema":"fandhe-edge-model-definition/v1","name":"pipeline_e2e","version":1,"judgment_type":"single_select","options":[{}],"io":{{"input":"bytes"}}}}"#,
            options.join(",")
        )
    }

    /// 合成データ（ラベルごとに 30 件。group_id・input はすべて異なる）。
    fn train_jsonl() -> String {
        let mut out = String::new();
        for i in 0..30 {
            for l in LABELS {
                out.push_str(&format!(
                    r#"{{"id":"{l}-{i}","input":"{l} sample {i}","output":{{"intent":"{l}"}},"group_id":"g-{l}-{i}"}}"#
                ));
                out.push('\n');
            }
        }
        out
    }

    /// 独立した評価データ（train と input・group_id が重ならない合成データ）。
    fn evaluation_jsonl() -> String {
        let mut out = String::new();
        for i in 0..4 {
            for l in LABELS {
                out.push_str(&format!(
                    r#"{{"id":"e-{l}-{i}","input":"{l} evaluation {i}","output":{{"intent":"{l}"}},"group_id":"eg-{l}-{i}"}}"#
                ));
                out.push('\n');
            }
        }
        out
    }

    /// テストごとの作業ディレクトリ（Drop で削除）。`work/` が CLI の cwd。
    pub struct Env {
        base: PathBuf,
        work: PathBuf,
        trainer: PathBuf,
    }

    impl Env {
        fn new(case: &str, with_evaluation: bool) -> Self {
            let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
                .join(format!("pipeline-e2e-{case}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&base);
            let work = base.join("work");
            let trainer = base.join("trainer");
            std::fs::create_dir_all(work.join("def")).expect("work dir");
            std::fs::create_dir_all(trainer.join(".venv").join("bin")).expect("trainer dir");
            std::fs::write(trainer.join("launch.py"), "fake").expect("launch.py");
            let exe = std::env::current_exe().expect("current exe");
            std::os::unix::fs::symlink(exe, trainer.join(".venv").join("bin").join("python3"))
                .expect("symlink python3");
            std::fs::write(work.join("def").join("definition.json"), definition_text())
                .expect("definition");
            std::fs::write(work.join("def").join("train.jsonl"), train_jsonl()).expect("train");
            if with_evaluation {
                std::fs::write(
                    work.join("def").join("evaluation.jsonl"),
                    evaluation_jsonl(),
                )
                .expect("evaluation");
            }
            Self {
                base,
                work,
                trainer,
            }
        }

        /// CLI を cwd = `work/` で実行する（学習ワーカーは偽の trainer ディレクトリを指す）。
        pub fn cli(&self, args: &[&str]) -> Output {
            crate::cli_env::fandhe_edge()
                .args(args)
                .current_dir(&self.work)
                .env("FANDHE_EDGE_TRAINER_DIR", &self.trainer)
                .output()
                .expect("run fandhe-edge")
        }

        /// CLI を cwd = `work/` で起動したまま返す（stdout は回収用に pipe。キャンセルの確認用。#484）。
        fn spawn(&self, args: &[&str]) -> Running {
            Running(Some(
                crate::cli_env::fandhe_edge()
                    .args(args)
                    .current_dir(&self.work)
                    .env("FANDHE_EDGE_TRAINER_DIR", &self.trainer)
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .spawn()
                    .expect("spawn fandhe-edge"),
            ))
        }

        /// 実行して終了コードと stdout（1 呼び出し 1 JSON のため末尾改行つきの 1 行）を返す。
        fn run(&self, args: &[&str]) -> (i32, String) {
            let out = self.cli(args);
            (
                out.status.code().expect("exit code"),
                String::from_utf8(out.stdout).expect("utf8 stdout"),
            )
        }

        /// 成功（exit 0）を期待し、stdout を返す。
        fn ok(&self, args: &[&str]) -> String {
            let (code, stdout) = self.run(args);
            assert_eq!(code, 0, "args={args:?} stdout={stdout}");
            assert_eq!(stdout.matches('\n').count(), 1, "one JSON line: {stdout}");
            stdout
        }

        /// 失敗を期待し、終了コードと `code` 値の JSON 先頭を確認する。
        fn fails(&self, args: &[&str], exit: i32, code_name: &str) -> String {
            let (code, stdout) = self.run(args);
            assert_eq!(code, exit, "args={args:?} stdout={stdout}");
            assert!(
                stdout.starts_with(&format!(r#"{{"code":"{code_name}","#)),
                "stdout={stdout}"
            );
            stdout
        }

        fn project_file(&self, rel: &str) -> PathBuf {
            self.work.join("proj").join(rel)
        }
    }

    impl Drop for Env {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.base);
        }
    }

    /// 起動中の CLI。テストが途中で失敗しても drop で止める（止めると偽ワーカーは stdin の EOF で、孫は
    /// lifeline の EOF で終わる）。
    struct Running(Option<Child>);

    impl Running {
        /// 終了を上限つき（60 秒。超えたら drop で止めて失敗）で待ち、終了コードと stdout を返す。stdout は
        /// 1 行の JSON だけなので、終了まで読まずに待っても pipe は詰まらない。
        fn finish(mut self) -> (i32, String) {
            let child = self.0.as_mut().expect("child");
            let mut status = None;
            wait_until("train exit", || {
                status = child.try_wait().expect("try_wait fandhe-edge");
                status.is_some()
            });
            let mut stdout = String::new();
            std::io::Read::read_to_string(&mut child.stdout.take().expect("stdout"), &mut stdout)
                .expect("read stdout");
            self.0 = None;
            (status.and_then(|s| s.code()).expect("exit code"), stdout)
        }
    }

    impl Drop for Running {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    /// 選定候補 c3（`candidates/1`）の成果物ディレクトリ（`EVALUATE_1` の経路。#340）。
    const C3_DIR: &str = "candidates/1/model-c3";
    /// 選定候補 c1（`candidates/0`）の成果物ディレクトリ（`limits_env` の経路。#340）。
    const C1_DIR: &str = "candidates/0/model-c1";
    /// `package` の出力の先頭（`capacity`・`infer_p95` を付ける前。#340）。
    const NULL_HEAD: &str =
        "{\"step\":\"package\",\"status\":\"ok\",\"judgment\":null,\"acceptance_defined\":false";
    const PASS_HEAD: &str =
        "{\"step\":\"package\",\"status\":\"ok\",\"judgment\":\"pass\",\"acceptance_defined\":true";
    const FAIL_HEAD: &str = "{\"code\":\"judged_fail\",\"message\":\"judged as fail\",\"step\":\"package\",\"judgment\":\"fail\",\"acceptance_defined\":true";
    const PENDING_HEAD: &str = "{\"code\":\"pending\",\"message\":\"result is pending\",\"step\":\"package\",\"judgment\":\"undeterminable\",\"acceptance_defined\":true";
    const LIMIT_HEAD: &str =
        "{\"code\":\"limit_exceeded\",\"message\":\"resource limit exceeded\",\"step\":\"package\"";

    /// `capacity` オブジェクトの期待値を、公開元のファイルのバイト数から組み立てる（REQ-30・#340）。
    /// 公開した `package/` の中身は複写なので、成果物ディレクトリの ONNX・`artifact.json`・語彙ファイルと
    /// 登録済みの `definition.json` のサイズに等しい（`package/` が作られない exit 20 でも同じ式で比べる）。
    fn capacity_json(
        env: &Env,
        model_dir: &str,
        limit_bytes: Option<u64>,
        exceeded: bool,
    ) -> String {
        let size = |rel: String| -> (u64, u32) {
            match std::fs::metadata(env.project_file(&rel)) {
                Ok(m) => (m.len(), 1),
                Err(_) => (0, 0),
            }
        };
        let weights = size(format!("{model_dir}/model.onnx"));
        let vocab = size(format!("{model_dir}/vocab.json"));
        let label = size("definition.json".to_string());
        // 配布用の `artifact.json` には `definition_sha256`（#491）と、校正つきなら `calibration_sha256`（#497）が
        // 足されるため、公開後はその実体から数える。`package/` が無ければ（exit 20。校正なしの経路のみ）成果物
        // ディレクトリの複写元に `,"definition_sha256":"<64>"`（87 バイト）を足して数える。
        let meta = if env.project_file("package/artifact.json").is_file() {
            size("package/artifact.json".to_string())
        } else {
            let (bytes, n) = size(format!("{model_dir}/artifact.json"));
            (bytes + 87, n)
        };
        // `calibration.json` は評価記録に校正があるときだけ同梱される（#497）。公開後の実体から数える。
        let calibration = size("package/calibration.json".to_string());
        let total = weights.0 + vocab.0 + label.0 + meta.0 + calibration.0;
        let limit = limit_bytes.map_or("null".to_string(), |l| l.to_string());
        let c = |(b, n): (u64, u32)| format!("{{\"bytes\":{b},\"file_count\":{n}}}");
        format!(
            "\"capacity\":{{\"total_bytes\":{total},\"limit_bytes\":{limit},\"exceeded\":{exceeded},\"guideline_bytes\":40000000,\"over_guideline\":false,\"components\":{{\"weights\":{},\"vocab_or_feature_transform\":{},\"label_table\":{},\"calibration\":{},\"metadata\":{}}}}}",
            c(weights),
            c(vocab),
            c(label),
            c(calibration),
            c(meta)
        )
    }

    /// 初回の `package` が記録する版（前版なし。#491）。
    const V1: &str = "\"version\":{\"id\":\"v1\",\"previous\":null}";

    /// 上限なし（容量の `limit_bytes` は `null`・p95 は `null`）の `package` の出力行の期待値（#340）。
    /// 公開した結果（exit 0・10・12）なので末尾に初回の版 `v1` が付く（#491）。
    fn package_line(env: &Env, model_dir: &str, head: &str) -> String {
        format!(
            "{head},{},\"infer_p95\":null,{V1}}}\n",
            capacity_json(env, model_dir, None, false)
        )
    }

    const DEF: &str = "def/definition.json";

    fn registered(case: &str, with_evaluation: bool) -> Env {
        let env = Env::new(case, with_evaluation);
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env
    }

    fn inspected(case: &str) -> Env {
        let env = registered(case, false);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env
    }

    /// REQ-33: 評価データなしで 7 工程がすべて exit 0 で完走し、各出力が JSON 1 つ。
    pub fn full_pipeline_completes_without_evaluation_data() {
        let env = Env::new("full", false);
        let def = Definition::parse(&definition_text()).expect("definition");
        let hash = def.canonical_hash().expect("hash").to_hex();

        assert_eq!(
            env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]),
            format!(
                "{{\"step\":\"register\",\"status\":\"ok\",\"definition_sha256\":\"{hash}\",\"options\":3,\"evaluation_defined\":false,\"rebuild\":null}}\n"
            )
        );
        let inspect = env.ok(&["inspect", "--project-dir", "proj"]);
        assert_eq!(
            inspect,
            "{\"step\":\"inspect\",\"status\":\"ok\",\"valid_records\":90,\"split\":{\"train\":72,\"validation\":9,\"test\":9}}\n"
        );
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]),
            "{\"step\":\"train\",\"status\":\"ok\",\"candidate\":0,\"kind\":\"c1\"}\n"
        );
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--candidate", "1"]),
            "{\"step\":\"train\",\"status\":\"ok\",\"candidate\":1,\"kind\":\"c3\"}\n"
        );
        // 評価データ未定義: skipped・exit 0（評価済みを装わない。REQ-17）。
        assert_eq!(
            env.ok(&["evaluate", "--project-dir", "proj", "--candidate", "0"]),
            "{\"step\":\"evaluate\",\"status\":\"skipped\",\"reason\":\"evaluation_data_not_defined\"}\n"
        );
        // REQ-33・REQ-35: skipped では結果 JSON を保存しない。
        assert!(
            !env.project_file("candidates/0/evaluation_report.json")
                .exists()
        );
        // c3（先頭の語で予測する偽ワーカー）が c1（常に alpha）より validation 正解率が高い。
        assert_eq!(
            env.ok(&["select", "--project-dir", "proj"]),
            "{\"step\":\"select\",\"status\":\"ok\",\"candidate\":1,\"kind\":\"c3\",\"significance\":null}\n"
        );
        assert_eq!(
            env.ok(&["package", "--project-dir", "proj"]),
            package_line(&env, C3_DIR, NULL_HEAD)
        );

        let text = env.ok(&[
            "infer",
            "--package",
            "proj/package",
            "--text",
            "alpha sample 1",
        ]);
        assert!(
            text.starts_with("{\"id\":\"input\",\"status\":\"ok\",\"predicted_label\":\""),
            "{text}"
        );
        let predicted = text
            .split("\"predicted_label\":\"")
            .nth(1)
            .and_then(|r| r.split('"').next())
            .expect("predicted label");
        assert!(LABELS.contains(&predicted), "{predicted}");

        std::fs::write(
            env.work.join("batch.jsonl"),
            "{\"id\":\"a\",\"input\":\"alpha sample 1\"}\n{\"id\":\"b\",\"input\":\"gamma sample 2\"}\n",
        )
        .expect("batch");
        let (code, batch) = env.run(&[
            "infer",
            "--package",
            "proj/package",
            "--input-file",
            "batch.jsonl",
        ]);
        assert_eq!(code, 0, "{batch}");
        let lines: Vec<&str> = batch.lines().collect();
        assert_eq!(lines.len(), 2, "{batch}");
        assert!(
            lines[0].starts_with("{\"id\":\"a\",\"status\":\"ok\""),
            "{batch}"
        );
        assert!(
            lines[1].starts_with("{\"id\":\"b\",\"status\":\"ok\""),
            "{batch}"
        );
        // 単体推論とバッチ推論は同じ入力で同じ判定になる（REQ-28）。
        let single = env.ok(&[
            "infer",
            "--package",
            "proj/package",
            "--text",
            "alpha sample 1",
            "--id",
            "a",
        ]);
        assert_eq!(single.trim_end(), lines[0]);
    }

    /// REQ-17: 評価データがあると `register` が凍結記録を作り、評価データを読み取り専用（0400）で配置する。
    pub fn evaluation_data_is_frozen_and_read_only() {
        let env = registered("eval", true);
        assert!(env.project_file("eval_freeze.json").is_file());
        let eval_file = env.project_file("data/evaluation.jsonl");
        let mode = std::os::unix::fs::PermissionsExt::mode(
            &std::fs::metadata(&eval_file)
                .expect("eval meta")
                .permissions(),
        );
        assert_eq!(
            mode & 0o222,
            0,
            "evaluation data must be read-only: {mode:o}"
        );
        env.ok(&["inspect", "--project-dir", "proj"]);
    }

    /// REQ-17: 凍結記録と評価データが食い違うと `evaluate` は停止する（fail-closed）。
    pub fn evaluate_stops_on_frozen_hash_mismatch() {
        let env = registered("evalhash", true);
        // 読み取り専用配置を外して差し替える（実運用では書き込みは拒否される。ここは改ざんの模擬）。
        let eval_file = env.project_file("data/evaluation.jsonl");
        let mut perm = std::fs::metadata(&eval_file).expect("meta").permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0o600);
        std::fs::set_permissions(&eval_file, perm).expect("chmod");
        std::fs::write(&eval_file, evaluation_jsonl().replace("alpha", "gamma")).expect("tamper");
        env.fails(
            &["evaluate", "--project-dir", "proj", "--candidate", "0"],
            64,
            "invalid_input",
        );
    }

    /// 評価データを 1 バイトだけ書き換える（読み取り専用配置を外して差し替える改ざんの模擬。
    /// 実運用では書き込みは拒否される）。長さは変えない。
    fn tamper_evaluation_one_byte(env: &Env) {
        let eval_file = env.project_file("data/evaluation.jsonl");
        let mut perm = std::fs::metadata(&eval_file).expect("meta").permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0o600);
        std::fs::set_permissions(&eval_file, perm).expect("chmod");
        let mut bytes = std::fs::read(&eval_file).expect("read");
        let at = bytes
            .windows(5)
            .position(|w| w == b"alpha")
            .expect("alpha exists");
        bytes[at + 4] = b'b';
        std::fs::write(&eval_file, bytes).expect("tamper");
    }

    /// 凍結ハッシュ不一致で工程が停止したときの、`evaluate` と同じ終了コードと `code`・固定 message。
    const FROZEN_MISMATCH_STDOUT: &str = "{\"code\":\"invalid_input\",\"message\":\"eval data hash mismatch: frozen record sha256=de442855ffe8258cc3f2d6db32e769393420740014b4ba9f0026cf94066b47ec byte_len=1184, actual sha256=e74473414f0868e0362f32368f9d860dc4dd3cead3b98005d282e859ff5c5d18 byte_len=1184\"}\n";

    fn eval_env_until(case: &str, stages: &[&[&str]]) -> Env {
        let env = registered(case, true);
        env.ok(&["inspect", "--project-dir", "proj"]);
        for args in stages {
            env.ok(args);
        }
        env
    }

    /// REQ-17: `train` は開始時に凍結ハッシュを確認し、不一致なら学習の出力物を作らず停止する。
    pub fn train_stops_on_frozen_hash_mismatch_without_outputs() {
        let env = eval_env_until("trainfrz", &[]);
        tamper_evaluation_one_byte(&env);
        let out = env.fails(
            &["train", "--project-dir", "proj", "--candidate", "0"],
            64,
            "invalid_input",
        );
        assert_eq!(out, FROZEN_MISMATCH_STDOUT);
        assert!(!env.project_file("candidates").exists());
    }

    /// REQ-17: `select` は開始時に凍結ハッシュを確認し、不一致なら選定記録を作らず停止する。
    pub fn select_stops_on_frozen_hash_mismatch_without_outputs() {
        let env = eval_env_until(
            "selfrz",
            &[&["train", "--project-dir", "proj", "--candidate", "0"]],
        );
        tamper_evaluation_one_byte(&env);
        let out = env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input");
        assert_eq!(out, FROZEN_MISMATCH_STDOUT);
        assert!(!env.project_file("selection_record.json").exists());
    }

    /// REQ-17: `package` は開始時に凍結ハッシュを確認し、不一致なら `package/` もステージングも作らず停止する。
    pub fn package_stops_on_frozen_hash_mismatch_without_outputs() {
        let env = eval_env_until(
            "pkgfrz",
            &[
                &["train", "--project-dir", "proj", "--candidate", "0"],
                &["select", "--project-dir", "proj"],
            ],
        );
        tamper_evaluation_one_byte(&env);
        let out = env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input");
        assert_eq!(out, FROZEN_MISMATCH_STDOUT);
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
    }

    /// REQ-17・REQ-27: 評価データがあるプロジェクトは、評価の完了記録が無い（#314 で追加予定）ため、
    /// register → inspect → train → select の後でも `package` は `invalid_input`（64）で拒否し、
    /// `package/` もステージングも作らない（評価が未完了のまま配布パッケージを公開しない）。
    pub fn package_is_rejected_when_evaluation_data_exists_but_not_completed() {
        let env = eval_env_until(
            "pkgnoeval",
            &[
                &["train", "--project-dir", "proj", "--candidate", "0"],
                &["select", "--project-dir", "proj"],
            ],
        );
        assert_eq!(
            env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"evaluation has not been completed\"}\n"
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
    }

    /// REQ-27・REQ-33: `train --smoke`（epochs=1 の短縮学習）の候補は `select` できるが、`package` は
    /// 既定で `invalid_input`（64）・固定 message で拒否し `package/` もステージングも作らない。検証専用の
    /// `--allow-smoke` を付けたときだけ成功する。
    pub fn package_rejects_smoke_trained_candidate_unless_allowed() {
        let env = inspected("smokepkg");
        env.ok(&[
            "train",
            "--project-dir",
            "proj",
            "--candidate",
            "0",
            "--smoke",
        ]);
        env.ok(&["select", "--project-dir", "proj"]);
        assert_eq!(
            env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"smoke-trained candidate cannot be packaged\"}\n"
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
        let out = env.ok(&["package", "--project-dir", "proj", "--allow-smoke"]);
        assert!(out.contains("\"status\":\"ok\""), "{out}");
        assert!(env.project_file("package/artifact.json").is_file());
    }

    /// REQ-41・REQ-33・#665: `train` は既定で `device:"cpu"` を、`--device gpu` で `"gpu"` を学習リクエストへ
    /// 記録し、`gpu` で学習した候補も `select`・`package` の照合を通る。不正値・重複は `invalid_input`（64）。
    pub fn train_device_option_is_recorded_in_request() {
        let env = inspected("device");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let text = std::fs::read_to_string(env.project_file("candidates/0/request.json"))
            .expect("request.json");
        assert!(text.contains("\"device\":\"cpu\""), "{text}");
        let gpu = inspected("device_gpu");
        gpu.ok(&[
            "train",
            "--project-dir",
            "proj",
            "--candidate",
            "0",
            "--device",
            "gpu",
        ]);
        let text = std::fs::read_to_string(gpu.project_file("candidates/0/request.json"))
            .expect("request.json");
        assert!(text.contains("\"device\":\"gpu\""), "{text}");
        assert_eq!(
            std::fs::read_to_string(gpu.project_file("candidates/0/train_device.txt"))
                .expect("train_device.txt"),
            "gpu"
        );
        assert!(!env.project_file("candidates/0/train_device.txt").exists());
        // request 側だけ、または記録側だけの書き換えは、どちらも拒否される（#665）。
        let request = gpu.project_file("candidates/0/request.json");
        let record = gpu.project_file("candidates/0/train_device.txt");
        let original = std::fs::read_to_string(&request).expect("request.json");
        let mismatch = "{\"code\":\"invalid_input\",\"message\":\"train request does not match the candidate\"}\n";
        let rejects = |stage: &str, label: &str| {
            assert_eq!(
                gpu.fails(&[stage, "--project-dir", "proj"], 64, "invalid_input"),
                mismatch,
                "{stage} {label}"
            );
        };
        std::fs::write(
            &request,
            original.replacen("\"device\":\"gpu\"", "\"device\":\"cpu\"", 1),
        )
        .expect("tamper request");
        rejects("select", "request only");
        std::fs::write(&request, &original).expect("restore request");
        std::fs::remove_file(&record).expect("remove record");
        rejects("select", "record only");
        std::fs::write(&record, "tpu").expect("invalid record");
        gpu.fails(&["select", "--project-dir", "proj"], 64, "invalid_input");
        std::fs::write(&record, "gpu").expect("restore record");
        gpu.ok(&["select", "--project-dir", "proj"]);
        std::fs::write(
            &request,
            original.replacen("\"device\":\"gpu\"", "\"device\":\"cpu\"", 1),
        )
        .expect("tamper request");
        rejects("package", "request only");
        std::fs::write(&request, &original).expect("restore request");
        std::fs::remove_file(&record).expect("remove record");
        rejects("package", "record only");
        std::fs::write(&record, "gpu").expect("restore record");
        gpu.ok(&["package", "--project-dir", "proj"]);
        for bad in [
            vec!["--device", "tpu"],
            vec!["--device", "cpu", "--device", "gpu"],
            vec!["--device", ""],
        ] {
            let mut args = vec!["train", "--project-dir", "proj", "--candidate", "0"];
            args.extend(bad);
            env.fails(&args, 64, "invalid_input");
        }
    }

    /// REQ-27・REQ-39: 保存済みの `request.json` の `device`・`train_path`（結果 `result.json` とは
    /// 整合したまま）を書き換えると、`select` も `package` も、期待するリクエストを丸ごと組み立てた比較で
    /// `invalid_input`（64）・固定 message で止まり、選定記録・`package/` を作らない。`epochs` だけが違う
    /// smoke の結果はこの照合を通る（別テストで確認済み）。単発の `train` の候補では時間制限
    /// （`time_limit_seconds`）も既定値と厳密に照合する（`train --all` の候補は探索記録の配分値と照合する。
    /// `train_all_trains_every_candidate_within_budget`。REQ-18・#482）。
    pub fn select_and_package_reject_request_fields_beyond_kind_and_seed() {
        let env = inspected("reqfields");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let request = env.project_file("candidates/0/request.json");
        let original = std::fs::read_to_string(&request).expect("request.json");
        let tampers = [
            // cpu で学習した候補（`train_device.txt` なし）の request だけを gpu へ書き換える（#665）。
            ("device", "\"device\":\"cpu\"", "\"device\":\"gpu\""),
            // 既定の時間制限は JSON に出ないため、非既定の値（1 秒）を先頭に加える。
            ("time limit", "{", "{\"time_limit_seconds\":1,"),
            (
                "train_path",
                "\"train_path\":\"train_input.jsonl\"",
                "\"train_path\":\"other_input.jsonl\"",
            ),
        ];
        let mismatch = "{\"code\":\"invalid_input\",\"message\":\"train request does not match the candidate\"}\n";
        for (label, from, to) in &tampers {
            assert!(original.contains(from), "{label}: {original}");
            std::fs::write(&request, original.replacen(from, to, 1)).expect("tamper");
            assert_eq!(
                env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input"),
                mismatch,
                "select {label}"
            );
            assert!(
                !env.project_file("selection_record.json").exists(),
                "{label}"
            );
        }
        std::fs::write(&request, &original).expect("restore");
        env.ok(&["select", "--project-dir", "proj"]);
        for (label, from, to) in &tampers {
            std::fs::write(&request, original.replacen(from, to, 1)).expect("tamper");
            assert_eq!(
                env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input"),
                mismatch,
                "package {label}"
            );
            assert!(!env.project_file("package").exists(), "{label}");
            assert!(!env.project_file("package.staging").exists(), "{label}");
        }
        std::fs::write(&request, original).expect("restore");
        env.ok(&["package", "--project-dir", "proj"]);
    }

    /// REQ-17: 凍結記録が欠落（評価データだけ残る）していても、後続工程は停止する（fail-closed）。
    pub fn later_stages_stop_when_freeze_record_is_missing() {
        let env = eval_env_until("nofrz", &[]);
        std::fs::remove_file(env.project_file("eval_freeze.json")).expect("remove record");
        let out = env.fails(
            &["train", "--project-dir", "proj", "--candidate", "0"],
            64,
            "invalid_input",
        );
        assert_eq!(
            out,
            "{\"code\":\"invalid_input\",\"message\":\"eval data state is not_provided but actual_bytes is non-empty\"}\n"
        );
        assert!(!env.project_file("candidates").exists());
    }

    /// REQ-17・REQ-39: 評価データの読み取り専用配置は data 層の `place_read_only` を通り、0400・
    /// 書き込み拒否（追記オープンが `PermissionDenied`）・作業用ディレクトリの残骸なし。
    /// root 実行では書き込みを拒否できず配置は fail-closed で失敗する（`runtime_error`・
    /// project は残らない）ため、その場合は失敗側を確認する（本環境の実行者が root でない場合のみ
    /// 成功側が検証される。ACL を実際に作って書き込みを通す模擬は行っていない）。
    pub fn register_places_evaluation_data_via_write_probe() {
        let env = Env::new("probe", true);
        let args = ["register", "--definition", DEF, "--project-dir", "proj"];
        let (code, stdout) = env.run(&args);
        if running_as_root() {
            assert_eq!(code, 70, "{stdout}");
            assert_eq!(
                stdout,
                "{\"code\":\"runtime_error\",\"message\":\"cannot place evaluation data read-only\"}\n"
            );
            assert!(!env.project_file("").exists());
            return;
        }
        assert_eq!(code, 0, "{stdout}");
        let eval_file = env.project_file("data/evaluation.jsonl");
        let mode = std::os::unix::fs::PermissionsExt::mode(
            &std::fs::metadata(&eval_file).expect("meta").permissions(),
        );
        assert_eq!(mode & 0o7777, 0o400);
        let append = std::fs::OpenOptions::new().append(true).open(&eval_file);
        assert_eq!(
            append.expect_err("write must be rejected").kind(),
            std::io::ErrorKind::PermissionDenied
        );
        let mut entries: Vec<String> = std::fs::read_dir(env.project_file("data"))
            .expect("read_dir")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        entries.sort();
        assert_eq!(entries, ["evaluation.jsonl", "train.jsonl"]);
    }

    fn running_as_root() -> bool {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find_map(|l| l.strip_prefix("Uid:").map(str::to_string))
            })
            .is_some_and(|l| l.split_whitespace().nth(1) == Some("0"))
    }

    /// REQ-17: 凍結記録が無いまま空の評価データがあっても `inspect` は拒否する（fail-closed）。
    pub fn inspect_rejects_empty_evaluation_data_without_freeze_record() {
        let env = registered("evalempty", false);
        std::fs::write(env.project_file("data/evaluation.jsonl"), "").expect("write empty");
        env.fails(&["inspect", "--project-dir", "proj"], 64, "invalid_input");
    }

    /// REQ-33: 前工程が済んでいない場合は次工程が失敗する（固定メッセージ・パスを含まない）。
    pub fn stages_require_their_predecessors() {
        let env = registered("order", false);
        env.fails(
            &["train", "--project-dir", "proj", "--candidate", "0"],
            64,
            "invalid_input",
        );
        env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input");
        env.ok(&["inspect", "--project-dir", "proj"]);
        // 学習済みの候補が無い select は pending（12）。
        env.fails(&["select", "--project-dir", "proj"], 12, "pending");
        env.fails(
            &["train", "--project-dir", "proj", "--candidate", "9"],
            64,
            "invalid_input",
        );
    }

    /// REQ-39: 既存の `--project-dir` への register・cwd 外の参照は拒否する。
    pub fn register_rejects_existing_and_escaping_paths() {
        let env = registered("guard", false);
        env.fails(
            &["register", "--definition", DEF, "--project-dir", "proj"],
            64,
            "invalid_input",
        );
        env.fails(
            &[
                "register",
                "--definition",
                DEF,
                "--project-dir",
                "../escaped",
            ],
            64,
            "invalid_input",
        );
        env.fails(
            &[
                "register",
                "--definition",
                "/etc/hostname",
                "--project-dir",
                "p2",
            ],
            64,
            "invalid_input",
        );
        env.fails(
            &["inspect", "--project-dir", "../proj"],
            64,
            "invalid_input",
        );
    }

    /// REQ-16: 矛盾（正規化後同一・ラベル違い）とメタデータ混入を含むデータでも `inspect` は止まらず
    /// （exit 0・stdout は通常の 1 JSON）、stderr に理由別の件数だけを出す（ID・本文・ラベルは出さない）。
    pub fn req16_inspect_reports_contradiction_and_metadata_counts_on_stderr() {
        let env = Env::new("req16dirty", false);
        let mut data = clean_filler();
        for l in [
            r#"{"id":"c1","input":"same  text","output":{"intent":"alpha"},"group_id":"gc"}"#,
            r#"{"id":"c2","input":"same text","output":{"intent":"beta"},"group_id":"gc"}"#,
            r#"{"id":"idrec","input":"contains idrec here","output":{"intent":"alpha"},"group_id":"gi"}"#,
            r#"{"id":"ar1","input":"answer: {\"title\":\"x\"}","output":{"intent":"alpha","arguments":{"title":"x"}},"group_id":"ga1"}"#,
            r#"{"id":"ar2","input":"answer: {\"n\": 1, \"title\": \"y\"}","output":{"intent":"beta","arguments":{"title":"y","n":1}},"group_id":"ga2"}"#,
            r#"{"id":"ar3","input":"just x here","output":{"intent":"beta","arguments":{"title":"x"}},"group_id":"ga3"}"#,
            r#"{"id":"lab","input":"this is gamma","output":{"intent":"gamma"},"group_id":"gl"}"#,
        ] {
            data.push_str(l);
            data.push('\n');
        }
        std::fs::write(env.work.join("def").join("train.jsonl"), data).expect("data");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        let out = env.cli(&["inspect", "--project-dir", "proj"]);
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let stdout = String::from_utf8(out.stdout).expect("utf8");
        assert!(
            stdout.starts_with("{\"step\":\"inspect\",\"status\":\"ok\",\"valid_records\":97,"),
            "{stdout}"
        );
        assert_eq!(
            String::from_utf8(out.stderr).expect("utf8"),
            "fandhe-edge: inspect: train contradictory inputs: 1\nfandhe-edge: inspect: train metadata id in input: 1\nfandhe-edge: inspect: train metadata gold label in input: 1\nfandhe-edge: inspect: train metadata gold serialization in input: 2\n"
        );
    }

    /// REQ-16・PoC-9 A-10: 元のキー順（z, a）のまま input に混入した arguments 全体・output 全体
    /// （compact・空白入り）も正解の直列化表現の混入として数える（4 行 = 4 件。o3・o4 は output 全体に含まれるラベル名も拾うため label が 2 件）。
    pub fn req16_inspect_detects_gold_json_in_original_key_order() {
        let env = Env::new("req16order", false);
        let mut data = clean_filler();
        for l in [
            r#"{"id":"o1","input":"see {\"z\":1,\"a\":2}","output":{"intent":"alpha","arguments":{"z":1,"a":2}},"group_id":"go1"}"#,
            r#"{"id":"o2","input":"see {\"z\": 1, \"a\": 2}","output":{"intent":"beta","arguments":{"z":1,"a":2}},"group_id":"go2"}"#,
            r#"{"id":"o3","input":"see {\"intent\":\"alpha\",\"arguments\":{\"z\":1,\"a\":2}}","output":{"intent":"alpha","arguments":{"z":1,"a":2}},"group_id":"go3"}"#,
            r#"{"id":"o4","input":"see {\"intent\": \"beta\", \"arguments\": {\"z\": 1, \"a\": 2}}","output":{"intent":"beta","arguments":{"z":1,"a":2}},"group_id":"go4"}"#,
        ] {
            data.push_str(l);
            data.push('\n');
        }
        std::fs::write(env.work.join("def").join("train.jsonl"), data).expect("data");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        let out = env.cli(&["inspect", "--project-dir", "proj"]);
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        assert_eq!(
            String::from_utf8(out.stderr).expect("utf8"),
            "fandhe-edge: inspect: train metadata gold label in input: 2\nfandhe-edge: inspect: train metadata gold serialization in input: 4\n"
        );
    }

    /// REQ-16: 矛盾もメタデータ混入も無いデータでは `inspect` の stderr は空（誤検出 0）。
    pub fn req16_inspect_clean_data_reports_nothing_on_stderr() {
        let env = Env::new("req16clean", false);
        std::fs::write(env.work.join("def").join("train.jsonl"), clean_filler()).expect("data");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        let out = env.cli(&["inspect", "--project-dir", "proj"]);
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        assert_eq!(String::from_utf8(out.stderr).expect("utf8"), "");
    }

    /// 矛盾・メタデータ混入の無い合成データ（ラベル名・ID・正解 JSON を input に含めない）。
    fn clean_filler() -> String {
        let mut data = String::new();
        for (n, l) in LABELS.iter().enumerate() {
            for i in 0..30 {
                data.push_str(&format!(
                    "{{\"id\":\"f{n}-{i}\",\"input\":\"zzz {n} {i}\",\"output\":{{\"intent\":\"{l}\"}},\"group_id\":\"fg-{n}-{i}\"}}\n"
                ));
            }
        }
        data
    }

    /// REQ-17: group が 1 件だけで validation 分割が空になるデータは、`inspect` が `invalid_input`（64）で
    /// 拒否し、分割記録（split.json）を保存しない（後続の train が必ず失敗する状態を ok にしない）。
    pub fn inspect_rejects_empty_validation_split_without_split_record() {
        let env = Env::new("emptyval", false);
        let mut data = String::new();
        for i in 0..6 {
            data.push_str(&format!(
                "{{\"id\":\"r{i}\",\"input\":\"alpha sample {i}\",\"output\":{{\"intent\":\"alpha\"}},\"group_id\":\"only\"}}\n"
            ));
        }
        std::fs::write(env.work.join("def").join("train.jsonl"), data).expect("data");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        let out = env.run(&["inspect", "--project-dir", "proj"]);
        assert_eq!(out.0, 64, "{}", out.1);
        assert_eq!(
            out.1,
            "{\"code\":\"invalid_input\",\"message\":\"validation split is empty\"}\n"
        );
        assert!(!env.project_file("split.json").exists());
    }

    /// `train --all` の stdout から `total_elapsed_ms`（実時間で変わる）の値を除いた文字列。
    fn without_total_elapsed(stdout: &str) -> String {
        let (head, rest) = stdout
            .split_once("\"total_elapsed_ms\":")
            .expect("total_elapsed_ms");
        let digits = rest.chars().take_while(char::is_ascii_digit).count();
        assert!(digits > 0, "{stdout}");
        format!("{head}\"total_elapsed_ms\":_{}", &rest[digits..])
    }

    /// REQ-18・REQ-27・TASK-18.1・TASK-18.2・#482・#483: `train --all`（既定予算 3600 秒）は既定候補の
    /// 全件を学習し、候補ごとに `result.json` を書いて stdout に候補別の結果を返す。`request.json` には
    /// 均等割りの持ち時間（1 候補目は 1800 秒）が入り、探索記録の配分値と一致するので `select`・`package` の
    /// 照合を通る。記録と違う値へ書き換えた `request.json`・壊れた探索記録は `select`・`package` とも
    /// `invalid_input`（64）。`search_record.json` は予測本文を含まない。
    pub fn train_all_trains_every_candidate_within_budget() {
        let env = inspected("trainall");
        let stdout = env.ok(&["train", "--project-dir", "proj", "--all"]);
        assert_eq!(
            without_total_elapsed(&stdout),
            "{\"step\":\"train\",\"status\":\"ok\",\"budget_seconds\":3600,\"budget_reached\":false,\"total_elapsed_ms\":_,\"candidates\":[{\"candidate\":0,\"kind\":\"c1\",\"result\":\"evaluated\",\"budget_reached\":null},{\"candidate\":1,\"kind\":\"c3\",\"result\":\"evaluated\",\"budget_reached\":null}]}\n"
        );
        assert!(env.project_file("candidates/0/result.json").is_file());
        assert!(env.project_file("candidates/1/result.json").is_file());
        // `--all` も学習ジョブを `job/` に記録する（REQ-34・#485）。
        for index in 0..2 {
            let job = std::fs::read_to_string(
                env.project_file(&format!("candidates/{index}/job/job.json")),
            )
            .expect("job.json");
            assert!(job.contains("\"state\":\"succeeded\""), "{job}");
        }
        let request =
            std::fs::read_to_string(env.project_file("candidates/0/request.json")).expect("req");
        assert!(
            request.contains("\"time_limit_seconds\":1800,"),
            "{request}"
        );
        let record =
            std::fs::read_to_string(env.project_file("search_record.json")).expect("record");
        assert!(
            record.starts_with("{\"budget_seconds\":3600,\"per_candidate_policy\":\"even_split\","),
            "{record}"
        );
        assert!(record.ends_with("\"budget_reached\":false}\n"), "{record}");
        for leak in ["predicted", "sample"] {
            assert!(!record.contains(leak), "{record}");
        }

        // 記録と違う持ち時間へ書き換えた request（1 候補目。select は全候補を照合する）は拒否する。
        let request_path = env.project_file("candidates/0/request.json");
        let tampered = request.replacen(
            "\"time_limit_seconds\":1800,",
            "\"time_limit_seconds\":1799,",
            1,
        );
        let mismatch = "{\"code\":\"invalid_input\",\"message\":\"train request does not match the candidate\"}\n";
        std::fs::write(&request_path, &tampered).expect("tamper");
        assert_eq!(
            env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input"),
            mismatch
        );
        // 壊れた探索記録も拒否する（fail-closed）。
        let record_path = env.project_file("search_record.json");
        std::fs::write(&request_path, &request).expect("restore");
        std::fs::remove_file(&record_path).expect("remove record");
        std::fs::write(&record_path, "{}\n").expect("broken record");
        assert_eq!(
            env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"search record is invalid\"}\n"
        );
        std::fs::remove_file(&record_path).expect("remove broken record");
        std::fs::write(&record_path, &record).expect("restore record");
        assert!(!env.project_file("selection_record.json").exists());

        assert!(
            env.ok(&["select", "--project-dir", "proj"]).starts_with(
                "{\"step\":\"select\",\"status\":\"ok\",\"candidate\":1,\"kind\":\"c3\""
            )
        );
        std::fs::write(&request_path, &tampered).expect("tamper");
        env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input");
        assert!(!env.project_file("package").exists());
        std::fs::write(&request_path, &request).expect("restore");
        assert_eq!(
            env.ok(&["package", "--project-dir", "proj"]),
            package_line(&env, C3_DIR, NULL_HEAD)
        );
    }

    /// REQ-18・REQ-34・#482: `--all` と `--candidate` の併用・どちらも無し・範囲外の `--budget-seconds`・
    /// `--candidate` と `--budget-seconds` の併用は `invalid_input`（64）。既存の候補ディレクトリ・
    /// `search_record.json` があっても 64 で、何も作らない（やり直しは新規）。
    pub fn train_all_rejects_invalid_arguments_and_existing_outputs() {
        let env = inspected("trainallbad");
        for args in [
            &[
                "train",
                "--project-dir",
                "proj",
                "--all",
                "--candidate",
                "0",
            ][..],
            &["train", "--project-dir", "proj"][..],
            &[
                "train",
                "--project-dir",
                "proj",
                "--all",
                "--budget-seconds",
                "0",
            ][..],
            &[
                "train",
                "--project-dir",
                "proj",
                "--all",
                "--budget-seconds",
                "921601",
            ][..],
            &[
                "train",
                "--project-dir",
                "proj",
                "--candidate",
                "0",
                "--budget-seconds",
                "5",
            ][..],
        ] {
            env.fails(args, 64, "invalid_input");
        }
        assert!(!env.project_file("candidates").exists());

        std::fs::create_dir_all(env.project_file("candidates/1")).expect("existing");
        assert_eq!(
            env.fails(
                &["train", "--project-dir", "proj", "--all"],
                64,
                "invalid_input"
            ),
            "{\"code\":\"invalid_input\",\"message\":\"candidate directory already exists\"}\n"
        );
        assert!(!env.project_file("candidates/0").exists());
        std::fs::remove_dir(env.project_file("candidates/1")).expect("remove");

        std::fs::write(env.project_file("search_record.json"), "{}\n").expect("record");
        assert_eq!(
            env.fails(
                &["train", "--project-dir", "proj", "--all"],
                64,
                "invalid_input"
            ),
            "{\"code\":\"invalid_input\",\"message\":\"search record already exists\"}\n"
        );
        assert!(!env.project_file("candidates/0").exists());
    }

    /// REQ-18・REQ-39・TASK-18.2・#483: 予算 1 秒は 2 候補の均等割りで持ち時間が 1 秒未満になり、全候補が
    /// 未着手（予算到達）。評価済みが 0 件なので `limit_exceeded`（20）。`result.json`・候補ディレクトリは
    /// 残らず、予算到達を記録した `search_record.json` は残る。
    pub fn train_all_budget_reached_for_every_candidate_is_limit_exceeded() {
        let env = inspected("trainallnone");
        assert_eq!(
            env.fails(
                &[
                    "train",
                    "--project-dir",
                    "proj",
                    "--all",
                    "--budget-seconds",
                    "1"
                ],
                20,
                "limit_exceeded"
            ),
            "{\"code\":\"limit_exceeded\",\"message\":\"search budget reached before any candidate was evaluated\"}\n"
        );
        assert!(!env.project_file("candidates/0").exists());
        assert!(!env.project_file("candidates/1").exists());
        let record =
            std::fs::read_to_string(env.project_file("search_record.json")).expect("record");
        assert_eq!(
            record.matches("\"result\":\"not_started\"").count(),
            2,
            "{record}"
        );
        assert!(record.ends_with("\"budget_reached\":true}\n"), "{record}");
    }

    /// REQ-18・REQ-39・TASK-18.1・TASK-18.2・#482・#483: 予算 2 秒で 1 候補目（c1）が持ち時間 1 秒内に
    /// 完了し、2 候補目（c3）の学習ワーカーが持ち時間（1 秒）を使い切って `limit_exceeded` を返すと、
    /// c3 は `training_timed_out`・`candidate_time_limit`。評価済みが 1 件あるので exit 0・
    /// `budget_reached:true`。c3 の候補ディレクトリは片付けられ、`select` は c1 を選ぶ。
    pub fn train_all_candidate_time_limit_keeps_evaluated_candidate() {
        let env = inspected("trainalltimeout");
        std::fs::write(env.project_file("slow_c3_worker"), "").expect("marker");
        let stdout = env.ok(&[
            "train",
            "--project-dir",
            "proj",
            "--all",
            "--budget-seconds",
            "2",
        ]);
        assert_eq!(
            without_total_elapsed(&stdout),
            "{\"step\":\"train\",\"status\":\"ok\",\"budget_seconds\":2,\"budget_reached\":true,\"total_elapsed_ms\":_,\"candidates\":[{\"candidate\":0,\"kind\":\"c1\",\"result\":\"evaluated\",\"budget_reached\":null},{\"candidate\":1,\"kind\":\"c3\",\"result\":\"training_timed_out\",\"budget_reached\":\"candidate_time_limit\"}]}\n"
        );
        assert!(env.project_file("candidates/0/result.json").is_file());
        assert!(!env.project_file("candidates/1").exists());
        assert!(env.project_file("search_record.json").is_file());
        assert!(
            env.ok(&["select", "--project-dir", "proj"]).starts_with(
                "{\"step\":\"select\",\"status\":\"ok\",\"candidate\":0,\"kind\":\"c1\""
            ),
        );
    }

    /// `out_dir_action:"not_inspected"` のやり直し案内（`train` の中断報告と `--status` で同じ語彙。#486）。
    const RESTART_NOT_INSPECTED: &str = "{\"resumable\":false,\"action\":\"restart_from_scratch\",\"reason_code\":\"resume_not_supported\",\"out_dir_action\":\"not_inspected\",\"message\":\"Resume is not supported. Restart the job from scratch; the state of out_dir was not inspected, so check it before reuse.\"}";

    /// REQ-34・REQ-21・TASK-34.3・#486: 学習ワーカーが時間上限超過（`limit_exceeded`・20）を返すと、`train` は
    /// 20・従来の `code`・`message` のまま、ジョブ状態（`failed`・`limit_exceeded`）とやり直し案内を添えて返す。
    /// ジョブ開始前の失敗（候補の範囲外）は従来の 2 キーのまま。
    pub fn req34_issue486_limit_exceeded_job_is_reported_as_interrupted() {
        let env = inspected("trainlimit");
        std::fs::write(env.project_file("limit_worker"), "").expect("marker");
        assert_eq!(
            env.fails(
                &["train", "--project-dir", "proj", "--candidate", "1"],
                20,
                "limit_exceeded"
            ),
            format!(
                "{{\"code\":\"limit_exceeded\",\"message\":\"train worker failed: limit_exceeded\",\"step\":\"train\",\"candidate\":1,\"job\":{{\"state\":\"failed\",\"crash_detected\":false,\"failure\":{{\"kind\":\"error\",\"code\":\"limit_exceeded\"}},\"record_updated\":false}},\"restart\":{RESTART_NOT_INSPECTED}}}\n"
            )
        );
        assert!(env.project_file("candidates/1/job/job.json").is_file());
        assert_eq!(
            env.fails(
                &["train", "--project-dir", "proj", "--candidate", "9"],
                64,
                "invalid_input"
            ),
            "{\"code\":\"invalid_input\",\"message\":\"candidate index is out of range\"}\n"
        );
        assert!(!env.project_file("candidates/9").exists());
    }

    /// REQ-34・REQ-18・TASK-34.3・#486: `train --all` で学習ジョブのプロセス失敗が探索を中断すると、その候補の
    /// ジョブ状態（片付けの前に読んだもの）とやり直し案内を添えて返す（終了コード・`code`・`message` は従来の
    /// まま）。片付けの規則は不変（候補ディレクトリ・`candidates/` を残さず、探索記録も書かない）。
    pub fn req34_issue486_train_all_interrupted_by_process_failure() {
        let env = inspected("trainallfail");
        std::fs::write(env.project_file("fail_worker"), "").expect("marker");
        let (code, stdout) = env.run(&["train", "--project-dir", "proj", "--all"]);
        assert_eq!(code, 70, "{stdout}");
        assert_eq!(
            stdout,
            format!(
                "{{\"code\":\"runtime_error\",\"message\":\"worker process exited with unknown exit code 1\",\"step\":\"train\",\"candidate\":0,\"job\":{{\"state\":\"failed\",\"crash_detected\":false,\"failure\":{{\"kind\":\"error\",\"code\":\"runtime_error\"}},\"record_updated\":false}},\"restart\":{RESTART_NOT_INSPECTED}}}\n"
            )
        );
        assert!(!env.project_file("candidates").exists());
        assert!(!env.project_file("search_record.json").exists());
    }

    /// REQ-34・#485 (e)(f)・#486: 学習ワーカーが失敗（異常終了・残骸あり）すると、`train` は終了コード・
    /// `code`・`message` を従来のまま、ジョブ状態とやり直し案内（`resumable:false`）を添えて返す。
    /// `candidates/<N>/` は `job.json`（`failed`）とともに残り、`train --status` が同じ語彙のやり直し案内を
    /// 報告する。同じ
    /// `--candidate N` を成功するワーカーで再実行すると、残骸ごと消して新規に学習する（再開ではない）。
    /// 学習後の `job.json` は `succeeded` で、`result.json` のある候補の再学習は `invalid_input`（64）。
    pub fn req34_failed_job_is_kept_reported_and_restarted_from_scratch() {
        let env = inspected("trainretry");
        let marker = env.project_file("fail_worker");
        std::fs::write(&marker, "").expect("marker");
        let (code, stdout) = env.run(&["train", "--project-dir", "proj", "--candidate", "0"]);
        assert_eq!(code, 70, "{stdout}");
        assert_eq!(
            stdout,
            format!(
                "{{\"code\":\"runtime_error\",\"message\":\"worker process exited with unknown exit code 1\",\"step\":\"train\",\"candidate\":0,\"job\":{{\"state\":\"failed\",\"crash_detected\":false,\"failure\":{{\"kind\":\"error\",\"code\":\"runtime_error\"}},\"record_updated\":false}},\"restart\":{RESTART_NOT_INSPECTED}}}\n"
            )
        );
        assert!(
            env.project_file("candidates/0/model-c1/partial.bin")
                .is_file()
        );
        assert!(!env.project_file("candidates/0/result.json").exists());
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--status"]),
            format!(
                "{{\"step\":\"train\",\"status\":\"ok\",\"jobs\":[{{\"candidate\":0,\"job\":{{\"state\":\"failed\",\"crash_detected\":false,\"failure\":{{\"kind\":\"error\",\"code\":\"runtime_error\"}},\"record_updated\":false}},\"restart\":{RESTART_NOT_INSPECTED}}}]}}\n"
            )
        );
        // 失敗した候補は未学習扱い（`select` は採点できる候補が無いときと同じ `pending`・12）。
        assert_eq!(
            env.fails(&["select", "--project-dir", "proj"], 12, "pending"),
            "{\"code\":\"pending\",\"message\":\"result is pending\"}\n"
        );

        std::fs::remove_file(&marker).expect("remove marker");
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]),
            "{\"step\":\"train\",\"status\":\"ok\",\"candidate\":0,\"kind\":\"c1\"}\n"
        );
        assert!(env.project_file("candidates/0/result.json").is_file());
        assert!(
            !env.project_file("candidates/0/model-c1/partial.bin")
                .exists()
        );
        let job =
            std::fs::read_to_string(env.project_file("candidates/0/job/job.json")).expect("job");
        assert!(job.contains("\"state\":\"succeeded\""), "{job}");
        assert_eq!(
            env.ok(&[
                "train",
                "--project-dir",
                "proj",
                "--status",
                "--candidate",
                "0"
            ]),
            "{\"step\":\"train\",\"status\":\"ok\",\"jobs\":[{\"candidate\":0,\"job\":{\"state\":\"succeeded\",\"crash_detected\":false,\"failure\":null,\"record_updated\":false},\"restart\":null}]}\n"
        );
        assert_eq!(
            env.fails(
                &["train", "--project-dir", "proj", "--candidate", "0"],
                64,
                "invalid_input"
            ),
            "{\"code\":\"invalid_input\",\"message\":\"candidate directory already exists\"}\n"
        );
        assert!(env.project_file("candidates/0/result.json").is_file());
    }

    /// REQ-39・REQ-34・#485: 別プロセス（本テスト）が読み手の直列化 lock（`job.check.lock`）を保持し
    /// 続けると、`train --status` は無期限に待たず、上限（5 秒）後に `runtime_error`（70）で終わる。
    pub fn req39_status_check_lock_held_by_another_process_times_out() {
        let env = registered("checklock", false);
        let job_dir = env.project_file("candidates/0/job");
        std::fs::create_dir_all(&job_dir).expect("job dir");
        let job_dir = std::fs::canonicalize(job_dir).expect("canonical");
        // 所有者が消えた `running` の記録（直列化 lock を取りに行く経路）。
        drop(fandhe_edge_train::job_record::JobRecorder::begin(&job_dir, 100).expect("begin"));
        let holder = std::fs::File::create(job_dir.join("job.check.lock")).expect("check lock");
        holder.lock().expect("hold");
        let started = std::time::Instant::now();
        assert_eq!(
            env.fails(
                &["train", "--project-dir", "proj", "--status"],
                70,
                "runtime_error"
            ),
            "{\"code\":\"runtime_error\",\"message\":\"job lock is held by another process\"}\n"
        );
        assert!(started.elapsed() >= std::time::Duration::from_secs(5));
        drop(holder);
        assert!(
            env.ok(&["train", "--project-dir", "proj", "--status"])
                .contains("\"cause\":\"owner_lost\"")
        );
    }

    /// REQ-34・#485 (e): 別プロセス（本テスト）が `job.lock` を保持している `running` の候補への `train` は
    /// `invalid_input`・`job is running` で、候補ディレクトリに触れない。保持者が消える（lock 解放・記録は
    /// `running` のまま）と、`train` が `failed`＋`owner_lost` を検出して丸ごと消し、新規に学習する。
    pub fn req34_running_job_blocks_train_until_owner_is_lost() {
        let env = inspected("trainrunning");
        let job_dir = env.project_file("candidates/1/job");
        std::fs::create_dir_all(&job_dir).expect("job dir");
        let job_dir = std::fs::canonicalize(job_dir).expect("canonical");
        let recorder =
            fandhe_edge_train::job_record::JobRecorder::begin(&job_dir, 100).expect("begin");
        assert_eq!(
            env.fails(
                &["train", "--project-dir", "proj", "--candidate", "1"],
                64,
                "invalid_input"
            ),
            "{\"code\":\"invalid_input\",\"message\":\"job is running\"}\n"
        );
        assert!(job_dir.join("job.json").is_file());
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--status"]),
            "{\"step\":\"train\",\"status\":\"ok\",\"jobs\":[{\"candidate\":1,\"job\":{\"state\":\"running\",\"crash_detected\":false,\"failure\":null,\"record_updated\":false},\"restart\":null}]}\n"
        );
        drop(recorder);
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--candidate", "1"]),
            "{\"step\":\"train\",\"status\":\"ok\",\"candidate\":1,\"kind\":\"c3\"}\n"
        );
        let job = std::fs::read_to_string(job_dir.join("job.json")).expect("job");
        assert!(job.contains("\"state\":\"succeeded\""), "{job}");
    }

    /// 偽ワーカーが孫の pid を書くファイル（プロジェクト直下。#484）。
    const GRANDCHILD_PID_FILE: &str = "grandchild.pid";

    /// `out_dir_action:"reuse_allowed"` のやり直し案内（協調キャンセルで何も残っていない。#484）。
    const RESTART_REUSE_ALLOWED: &str = "{\"resumable\":false,\"action\":\"restart_from_scratch\",\"reason_code\":\"resume_not_supported\",\"out_dir_action\":\"reuse_allowed\",\"message\":\"Resume is not supported. Restart the job from scratch; the same out_dir can be reused.\"}";

    /// `train --cancel` の対象が無いときの stdout（#484）。
    const NO_CANCELLATIONS: &str = "{\"step\":\"train\",\"status\":\"ok\",\"cancellations\":[]}\n";

    /// 候補 `candidate` の `train --cancel` の stdout（1 件。#484）。
    fn cancellation(candidate: usize, cancel: &str) -> String {
        format!(
            "{{\"step\":\"train\",\"status\":\"ok\",\"cancellations\":[{{\"candidate\":{candidate},\"cancel\":\"{cancel}\"}}]}}\n"
        )
    }

    /// キャンセルで終わった候補 `candidate` の `train` の stdout（#484）。
    fn cancelled_line(candidate: usize) -> String {
        format!(
            "{{\"code\":\"runtime_error\",\"message\":\"training cancelled\",\"step\":\"train\",\"candidate\":{candidate},\"job\":{{\"state\":\"cancelled\",\"crash_detected\":false,\"failure\":null,\"record_updated\":false}},\"restart\":{RESTART_REUSE_ALLOWED}}}\n"
        )
    }

    /// `cond` が真になるまで上限つき（60 秒）でポーリングする（負荷下でも固定の sleep に頼らない）。
    fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !cond() {
            assert!(std::time::Instant::now() < deadline, "timed out: {what}");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// 偽ワーカーが孫を起動して pid を書くまで待つ。
    fn wait_grandchild_pid(env: &Env) -> u32 {
        let path = env.project_file(GRANDCHILD_PID_FILE);
        let mut pid = None;
        wait_until("grandchild pid", || {
            pid = std::fs::read_to_string(&path)
                .ok()
                .and_then(|t| t.parse().ok());
            pid.is_some()
        });
        pid.expect("pid")
    }

    /// `pid` のプロセスが生きているか。`ps -A -o pid=,stat=` の一覧全体から探し、ゾンビ（`Z`）は終了済み
    /// とみなす（`kill -0` はゾンビにも成功するため使わない）。
    fn process_alive(pid: u32) -> bool {
        let out = Command::new("/bin/ps")
            .args(["-A", "-o", "pid=,stat="])
            .env_clear()
            .stdin(Stdio::null())
            .output()
            .expect("run ps");
        assert!(out.status.success(), "ps failed");
        let pid = pid.to_string();
        String::from_utf8_lossy(&out.stdout).lines().any(|line| {
            let mut cols = line.split_whitespace();
            cols.next() == Some(pid.as_str()) && cols.next().is_some_and(|st| !st.starts_with('Z'))
        })
    }

    /// REQ-34・REQ-39・TASK-34.1・#484: 実行中の `train --candidate N` を別プロセスの `train --cancel` で止める。
    /// `--cancel` は要求を置いて即座に `requested` を返し、`train` は 70・`training cancelled`・`job.state:
    /// "cancelled"`・やり直し案内つきで終わる。`result.json` は無く、学習ワーカーの孫プロセスも終了している。
    /// 対象 0 件は `[]`、記録の無い `--candidate` は 64、終端のジョブは `already_finished`。候補ディレクトリは
    /// 残り、次の `train --candidate N` が丸ごと消して学習し直せる。
    pub fn req34_issue484_cancel_stops_running_train_and_descendants() {
        let env = inspected("traincancel");
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--cancel"]),
            NO_CANCELLATIONS
        );
        assert_eq!(
            env.fails(
                &[
                    "train",
                    "--project-dir",
                    "proj",
                    "--cancel",
                    "--candidate",
                    "0"
                ],
                64,
                "invalid_input"
            ),
            "{\"code\":\"invalid_input\",\"message\":\"job record not found\"}\n"
        );
        std::fs::write(env.project_file("cancel_worker"), "").expect("marker");
        let train = env.spawn(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let grandchild = wait_grandchild_pid(&env);
        assert!(
            process_alive(grandchild),
            "grandchild must be running before cancel"
        );
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--cancel"]),
            cancellation(0, "requested")
        );
        assert_eq!(train.finish(), (70, cancelled_line(0)));
        assert!(!env.project_file("candidates/0/result.json").exists());
        assert!(
            env.project_file("candidates/0/job/cancel.request")
                .is_file()
        );
        wait_until("grandchild exit", || !process_alive(grandchild));
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--cancel"]),
            NO_CANCELLATIONS
        );
        assert_eq!(
            env.ok(&[
                "train",
                "--project-dir",
                "proj",
                "--cancel",
                "--candidate",
                "0"
            ]),
            cancellation(0, "already_finished")
        );
        std::fs::remove_file(env.project_file("cancel_worker")).expect("marker");
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]),
            "{\"step\":\"train\",\"status\":\"ok\",\"candidate\":0,\"kind\":\"c1\"}\n"
        );
        let job =
            std::fs::read_to_string(env.project_file("candidates/0/job/job.json")).expect("job");
        assert!(job.contains("\"state\":\"succeeded\""), "{job}");
        assert!(!env.project_file("candidates/0/job/cancel.request").exists());
    }

    /// REQ-34・#484: キャンセル要求が既にある実行中のジョブは `already_cancelling`（要求は 1 つだけ）。
    /// 所有者が消えたジョブは `--status` と同じく `failed`＋`owner_lost` へ書き戻され、`already_finished`
    /// （`--candidate` 省略時は対象外）。
    pub fn req34_issue484_cancel_outcomes_follow_job_record() {
        let env = inspected("cancelrecord");
        let job_dir = env.project_file("candidates/1/job");
        std::fs::create_dir_all(&job_dir).expect("job dir");
        let job_dir = std::fs::canonicalize(job_dir).expect("canonical");
        let recorder =
            fandhe_edge_train::job_record::JobRecorder::begin(&job_dir, 100).expect("begin");
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--cancel"]),
            cancellation(1, "requested")
        );
        assert_eq!(
            std::fs::read(job_dir.join("cancel.request")).expect("request"),
            b""
        );
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--cancel"]),
            cancellation(1, "already_cancelling")
        );
        assert_eq!(
            env.ok(&[
                "train",
                "--project-dir",
                "proj",
                "--cancel",
                "--candidate",
                "1"
            ]),
            cancellation(1, "already_cancelling")
        );
        drop(recorder);
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--cancel"]),
            NO_CANCELLATIONS
        );
        assert_eq!(
            env.ok(&[
                "train",
                "--project-dir",
                "proj",
                "--cancel",
                "--candidate",
                "1"
            ]),
            cancellation(1, "already_finished")
        );
        let job = std::fs::read_to_string(job_dir.join("job.json")).expect("job");
        assert!(job.contains("\"owner_lost\""), "{job}");
    }

    /// REQ-34・REQ-18・REQ-39・TASK-34.1・#484: `train --all` の実行中のキャンセルは探索全体の中断。`train` は
    /// 70・`training cancelled` の中断報告で終わり、候補ディレクトリ・`candidates/` を残さず、`search_record.json`
    /// も書かない。学習ワーカーの孫プロセスも終了している。
    pub fn req34_issue484_cancel_aborts_train_all() {
        let env = inspected("cancelall");
        std::fs::write(env.project_file("cancel_worker"), "").expect("marker");
        let train = env.spawn(&["train", "--project-dir", "proj", "--all"]);
        let grandchild = wait_grandchild_pid(&env);
        assert!(
            process_alive(grandchild),
            "grandchild must be running before cancel"
        );
        assert_eq!(
            env.ok(&["train", "--project-dir", "proj", "--cancel"]),
            cancellation(0, "requested")
        );
        assert_eq!(train.finish(), (70, cancelled_line(0)));
        assert!(!env.project_file("candidates").exists());
        assert!(!env.project_file("search_record.json").exists());
        wait_until("grandchild exit", || !process_alive(grandchild));
    }

    /// REQ-23・TASK-23.2: 学習ワーカーの空入力の前処理が推論ランタイムと食い違う結果を返すと、`train` は
    /// `runtime_error`（70）・固定 message で止まり、候補ディレクトリを残さない。一致する場合は他のテストが
    /// 示すとおり成功する。
    pub fn req23_train_detects_empty_input_preprocessing_divergence() {
        let env = inspected("req23div");
        std::fs::write(env.project_file("diverge_empty_input"), "").expect("marker");
        assert_eq!(
            env.fails(
                &["train", "--project-dir", "proj", "--candidate", "0"],
                70,
                "runtime_error"
            ),
            "{\"code\":\"runtime_error\",\"message\":\"empty input preprocessing diverges between trainer and runtime\"}\n"
        );
        assert!(!env.project_file("candidates/0").exists());
    }

    /// REQ-17: `inspect --seed 7` は分割記録の seed を 7 にし、`train` の学習リクエストの seed も 7 になる
    /// （分割と学習で seed がずれない）。範囲外（u32 超）の `--seed` は引数エラーの `invalid_input`。
    pub fn inspect_seed_is_recorded_and_used_by_train() {
        let env = registered("seed7", false);
        env.fails(
            &["inspect", "--project-dir", "proj", "--seed", "4294967296"],
            64,
            "invalid_input",
        );
        assert!(!env.project_file("split.json").exists());
        env.ok(&["inspect", "--project-dir", "proj", "--seed", "7"]);
        let split = std::fs::read_to_string(env.project_file("split.json")).expect("split.json");
        assert!(split.contains("\"seed\":7"), "{split}");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let request = std::fs::read_to_string(env.project_file("candidates/0/request.json"))
            .expect("request");
        assert!(request.contains("\"seed\":7"), "{request}");
        // select・package も記録値（7）と照合して通る。
        env.ok(&["select", "--project-dir", "proj"]);
        env.ok(&["package", "--project-dir", "proj"]);
    }

    /// REQ-17・REQ-41: `train --train-seed 1` は学習リクエストと `train_seed.txt` に 1 を残し、`split.json`
    /// （seed 42）は変えない。`select`・`package` は記録した seed で通る。省略時は従来どおり split の seed
    /// （42）で `train_seed.txt` を作らない。不正値（負数・範囲外・非数）は `invalid_input`（64）で何も作らない。
    pub fn train_seed_override_is_recorded_and_split_is_unchanged() {
        let env = inspected("trainseed");
        let split_path = env.project_file("split.json");
        let split_before = std::fs::read(&split_path).expect("split.json");
        for bad in ["-1", "4294967296", "abc"] {
            env.fails(
                &[
                    "train",
                    "--project-dir",
                    "proj",
                    "--candidate",
                    "0",
                    "--train-seed",
                    bad,
                ],
                64,
                "invalid_input",
            );
            assert!(!env.project_file("candidates").exists(), "{bad}");
        }
        env.ok(&[
            "train",
            "--project-dir",
            "proj",
            "--candidate",
            "0",
            "--train-seed",
            "1",
        ]);
        let request = std::fs::read_to_string(env.project_file("candidates/0/request.json"))
            .expect("request");
        assert!(
            request.contains("\"seed\":1,") || request.contains("\"seed\":1}"),
            "{request}"
        );
        assert_eq!(
            std::fs::read_to_string(env.project_file("candidates/0/train_seed.txt")).expect("seed"),
            "1"
        );
        assert_eq!(
            std::fs::read(&split_path).expect("split.json"),
            split_before
        );
        env.ok(&["select", "--project-dir", "proj"]);
        env.ok(&["package", "--project-dir", "proj"]);
    }

    /// REQ-17・REQ-41: `--train-seed 1` で学習した候補を `select` → `evaluate`（評価データあり）まで通し、
    /// 評価記録の config ID が `c3:seed1` になる。
    pub fn train_seed_override_reaches_evaluation_record() {
        let env = eval_env_until(
            "trainseedevl",
            &[
                &[
                    "train",
                    "--project-dir",
                    "proj",
                    "--candidate",
                    "0",
                    "--train-seed",
                    "1",
                ],
                &[
                    "train",
                    "--project-dir",
                    "proj",
                    "--candidate",
                    "1",
                    "--train-seed",
                    "1",
                ],
            ],
        );
        env.ok(&SELECT);
        env.ok(&EVALUATE_1);
        let record =
            std::fs::read_to_string(env.project_file("candidates/1/evaluation_record.json"))
                .expect("record");
        assert!(record.contains("\"config_id\":\"c3:seed1\""), "{record}");
    }

    /// REQ-27・REQ-41・#445: PoC-26 の運用。凍結済みプロジェクトを学習前に候補ごとに複製し（C1 を候補 0、
    /// C3 を候補 1）、各複製で 1 候補だけ `train --train-seed` → `select` → `evaluate` する。採点は原本から
    /// `--candidate P --compare C1 --compare C3` で行え、複製側は読むだけ（台帳は原本にだけ作られる）。
    /// 学習ワーカーは偽物（実 trainer は不要）。
    pub fn poc26_clones_are_scored_from_the_original() {
        let env = eval_env_until("poc26clones", &[]);
        for (name, index) in [("c1proj", "0"), ("c3proj", "1")] {
            copy_dir(
                &env.project_file(""),
                &env.project_file(&format!("../{name}")),
            );
            env.ok(&[
                "train",
                "--project-dir",
                name,
                "--candidate",
                index,
                "--train-seed",
                "1",
            ]);
            env.ok(&["select", "--project-dir", name]);
            env.ok(&["evaluate", "--project-dir", name, "--candidate", index]);
        }
        let c1 = "c1proj/candidates/0/evaluation_predictions.jsonl";
        let c3 = "c3proj/candidates/1/evaluation_predictions.jsonl";
        std::fs::copy(env.work.join(c3), env.work.join("p.jsonl")).expect("p");
        let scored = Command::new(env!("CARGO_BIN_EXE_fandhe-edge-score"))
            .args([
                "--project-dir",
                "proj",
                "--seed",
                "1",
                "--candidate",
                "P=p.jsonl",
                "--compare",
                &format!("C1={c1}"),
                "--compare",
                &format!("C3={c3}"),
            ])
            .current_dir(&env.work)
            .output()
            .expect("run fandhe-edge-score");
        let out = String::from_utf8(scored.stdout).expect("utf8");
        assert_eq!(scored.status.code(), Some(0), "{out}");
        assert!(out.contains("\"n_total\":12,"), "{out}");
        assert!(out.contains("{\"against\":\"C1\","), "{out}");
        assert!(out.contains("{\"against\":\"C3\","), "{out}");
        assert!(env.project_file("poc26_score_ledger").is_dir());
        assert!(!env.work.join("c1proj/poc26_score_ledger").exists());
    }

    /// `evaluate` の stdout の `reproducibility.runs[]` から seed `seed` の `(lo, hi)` を取り出す。
    fn seed_run_ci(out: &str, seed: u32) -> (f64, f64) {
        let start = out
            .find(&format!("{{\"seed\":{seed},"))
            .unwrap_or_else(|| panic!("seed {seed}: {out}"));
        let rest = &out[start..];
        let num = |key: &str, end: char| -> f64 {
            let at = rest.find(key).expect(key) + key.len();
            let tail = &rest[at..];
            tail[..tail.find(end).expect("end")].parse().expect("f64")
        };
        (num("\"lo\":", ','), num("\"hi\":", '}'))
    }

    /// 評価済みの複製 `from` を `to` へ複製し、評価記録（候補 1）を `edit` で書き換える（合成した評価記録）。
    fn tampered_seed_run(
        env: &Env,
        from: &str,
        to: &str,
        edit: impl FnOnce(&mut EvaluationRecord),
    ) {
        copy_dir(&env.work.join(from), &env.work.join(to));
        let path = env
            .work
            .join(to)
            .join("candidates/1/evaluation_record.json");
        let mut record = EvaluationRecord::from_json_slice(&std::fs::read(&path).expect("record"))
            .expect("parse");
        edit(&mut record);
        std::fs::write(&path, record.to_json_vec().expect("json")).expect("write");
    }

    /// REQ-26・REQ-27・REQ-39・TASK-26.3・#490: seed ごとの複製プロジェクト（学習前に複製し、各複製で
    /// `train --train-seed S → select → evaluate`）の評価記録を `--seed-run-project` で読み、3 seed の
    /// Wilson 95% 区間の重なりを stdout・評価記録の `reproducibility` へ出す。照合の違反（学習データ・分割・学習設定の違いを含む）・run 数の
    /// 不足 / 超過・cwd 外は `invalid_input`（64）で台帳を作らず（適用権を失わない）、同じ候補をその後
    /// 評価できる。正解数を書き換えた合成記録で `some_pairs_disjoint` も確認する（テストハーネス。
    /// 学習ワーカーは偽物で、GPU の実学習は行わない）。
    pub fn req26_issue490_seed_run_projects_report_reproducibility() {
        let env = eval_env_until("repro490", &[]);
        for name in ["r1", "r2", "r3", "rall", "rsmoke"] {
            copy_dir(
                &env.project_file(""),
                &env.project_file(&format!("../{name}")),
            );
        }
        for (dir, seed) in [("r1", "1"), ("r2", "2"), ("r3", "3"), ("proj", "5")] {
            env.ok(&[
                "train",
                "--project-dir",
                dir,
                "--candidate",
                "1",
                "--train-seed",
                seed,
            ]);
            env.ok(&["select", "--project-dir", dir]);
        }
        for dir in ["r1", "r2"] {
            env.ok(&["evaluate", "--project-dir", dir, "--candidate", "1"]);
        }
        let r2_path = env.work.join("r2/candidates/1/evaluation_record.json");
        let r2_before = std::fs::read(&r2_path).expect("r2");
        let r1 = EvaluationRecord::from_json_slice(
            &std::fs::read(env.work.join("r1/candidates/1/evaluation_record.json")).expect("r1"),
        )
        .expect("parse");
        assert_eq!(
            (r1.config_id.as_str(), r1.correct, r1.total),
            ("c3:seed1", 4, 12)
        );

        // 照合の違反は適用前に `invalid_input`。台帳（適用権のロック）を作らない。
        tampered_seed_run(&env, "r1", "rtotal", |r| {
            r.total = 13;
        });
        tampered_seed_run(&env, "r1", "rsha", |r| {
            r.evaluation_sha256 = "0".repeat(64);
        });
        tampered_seed_run(&env, "r1", "rcand", |r| {
            r.candidate_id = "c1".to_string();
        });
        let eval = |runs: &[&str]| -> Vec<String> {
            let mut a: Vec<String> = ["evaluate", "--project-dir", "proj", "--candidate", "1"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            for r in runs {
                a.push("--seed-run-project".to_string());
                a.push(r.to_string());
            }
            a
        };
        let rejected = |runs: &[&str], message: &str| {
            let args = eval(runs);
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            let out = env.fails(&args, 64, "invalid_input");
            if !message.is_empty() {
                assert_eq!(
                    out,
                    format!("{{\"code\":\"invalid_input\",\"message\":\"{message}\"}}\n")
                );
            }
            assert!(!env.project_file("final_test_ledger").exists(), "{out}");
        };
        rejected(
            &["r1"],
            "too few seed run projects for a reproducibility check",
        );
        rejected(&["r1", "r1"], "seed run seed is duplicated");
        rejected(&["rtotal", "r2"], "seed run total does not match");
        rejected(&["rsha", "r2"], "seed run evaluation data does not match");
        rejected(&["rcand", "r2"], "seed run candidate does not match");
        rejected(&["r1", "../trainer"], "");
        rejected(&["r1", "r3"], "seed run project has not been evaluated");
        rejected(
            &["r1"; 100],
            "too many seed run projects for a reproducibility check",
        );
        // 学習 seed 以外の条件が違う複製（学習データを 1 行変えたもの・`inspect --seed` を変えたもの）は、
        // 評価データ・定義・候補が同じでも再現性に使えない（PR #516 指摘）。
        let changed_train = train_jsonl().replacen("\"alpha sample 0\"", "\"alpha sample x\"", 1);
        assert_ne!(changed_train, train_jsonl());
        write_def_dir(
            &env,
            "defdata",
            &definition_text(),
            &changed_train,
            &evaluation_jsonl(),
        );
        write_def_dir(
            &env,
            "defsplit",
            &definition_text(),
            &train_jsonl(),
            &evaluation_jsonl(),
        );
        for (def, name, split_seed) in [("defdata", "rdata", "42"), ("defsplit", "rsplit", "7")] {
            let definition = format!("{def}/definition.json");
            env.ok(&[
                "register",
                "--definition",
                &definition,
                "--project-dir",
                name,
            ]);
            env.ok(&["inspect", "--project-dir", name, "--seed", split_seed]);
            env.ok(&[
                "train",
                "--project-dir",
                name,
                "--candidate",
                "1",
                "--train-seed",
                "4",
            ]);
            env.ok(&["select", "--project-dir", name]);
            env.ok(&["evaluate", "--project-dir", name, "--candidate", "1"]);
        }
        rejected(
            &["rdata", "r2"],
            "seed run project was trained on different data or split",
        );
        rejected(
            &["rsplit", "r2"],
            "seed run project was trained on different data or split",
        );
        // 学習設定が違う複製（PR #516 指摘 P1）: `train --all` の配分された持ち時間で学習したもの、
        // `--smoke`（epochs 1）で学習したもの。smoke の候補は `evaluate` できないため、seed 1 の評価記録を
        // config ID だけ書き換えて置いた合成記録で照合させる（テストハーネス）。
        env.ok(&[
            "train",
            "--project-dir",
            "rall",
            "--all",
            "--budget-seconds",
            "600",
            "--train-seed",
            "6",
        ]);
        env.ok(&["select", "--project-dir", "rall"]);
        env.ok(&["evaluate", "--project-dir", "rall", "--candidate", "1"]);
        env.ok(&[
            "train",
            "--project-dir",
            "rsmoke",
            "--candidate",
            "1",
            "--train-seed",
            "8",
            "--smoke",
        ]);
        env.ok(&["select", "--project-dir", "rsmoke"]);
        let mut smoke_record = r1.clone();
        smoke_record.config_id = "c3:seed8".to_string();
        std::fs::write(
            env.work.join("rsmoke/candidates/1/evaluation_record.json"),
            smoke_record.to_json_vec().expect("json"),
        )
        .expect("write");
        for r in ["rall", "rsmoke"] {
            rejected(
                &[r, "r2"],
                "seed run project was trained with different settings",
            );
        }

        // 偽ワーカーの正解数は 4/12（区間 [0.138, 0.609]）。正解数を 12 にした合成記録（seed 1。区間
        // [0.758, 1.0]）は seed 2・5 と区間が重ならない。
        tampered_seed_run(&env, "r1", "rfull", |r| {
            r.correct = 12;
        });
        let args = eval(&["r2", "rfull"]);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = env.ok(&args);
        assert!(out.contains(",\"abstention\":{\"answered\":"), "{out}");
        assert!(
            out.contains(",\"reproducibility\":{\"runs\":[{\"seed\":1,\"correct\":12,\"total\":12,\"ci95\":{\"lo\":"),
            "{out}"
        );
        assert!(
            out.contains(
                "\"verdict\":\"some_pairs_disjoint\",\"disjoint_pairs\":[[1,2],[1,5]]},\"diagnostics\":{"
            ),
            "{out}"
        );
        for (seed, correct) in [(1, 12), (2, r1.correct), (5, r1.correct)] {
            let (lo, hi) = seed_run_ci(&out, seed);
            let ci = fandhe_edge_eval::wilson::wilson_ci95(correct, 12).expect("ci");
            assert!(
                (lo - ci.lo()).abs() < 1e-9 && (hi - ci.hi()).abs() < 1e-9,
                "{out}"
            );
        }
        let record = EvaluationRecord::from_json_slice(
            &std::fs::read(env.project_file("candidates/1/evaluation_record.json")).expect("rec"),
        )
        .expect("parse");
        let repro = record.reproducibility.expect("reproducibility");
        assert_eq!(repro.seeds, vec![1, 2, 5]);
        assert_eq!(
            repro
                .runs
                .iter()
                .map(|r| (r.seed, r.correct, r.total))
                .collect::<Vec<_>>(),
            vec![(1, 12, 12), (2, r1.correct, 12), (5, r1.correct, 12)]
        );
        assert_eq!(repro.verdict, ReproducibilityVerdict::SomePairsDisjoint);
        // `package` は再現性の欄を照合しない（記録・報告のみ）。
        env.ok(&PACKAGE);

        // 同じ予測の 3 seed（1・2・3）は全組が重なる。
        let out = env.ok(&[
            "evaluate",
            "--project-dir",
            "r3",
            "--candidate",
            "1",
            "--seed-run-project",
            "r1",
            "--seed-run-project",
            "r2",
        ]);
        assert!(
            out.contains(
                "\"verdict\":\"all_pairs_overlap\",\"disjoint_pairs\":[]},\"diagnostics\":{"
            ),
            "{out}"
        );
        let r3 = std::fs::read_to_string(env.work.join("r3/candidates/1/evaluation_record.json"))
            .expect("r3");
        let c = r1.correct;
        assert!(
            r3.ends_with(&format!(",\"reproducibility\":{{\"seeds\":[1,2,3],\"runs\":[{{\"seed\":1,\"correct\":{c},\"total\":12}},{{\"seed\":2,\"correct\":{c},\"total\":12}},{{\"seed\":3,\"correct\":{c},\"total\":12}}],\"verdict\":\"all_pairs_overlap\"}}}}\n")),
            "{r3}"
        );
        // 複製側は読むだけ（記録を書き換えない）。
        assert_eq!(std::fs::read(&r2_path).expect("r2"), r2_before);
    }

    /// REQ-26・#488・#490: `--previous-project-dir` と `--seed-run-project` を併用すると、stdout は
    /// `comparison` → `reproducibility` の順に両方の欄を持ち、評価記録も `previous_comparison` の後ろに
    /// `reproducibility` を持つ（テストハーネス。学習ワーカーは偽物）。
    pub fn req26_issue490_previous_and_seed_runs_together() {
        let env = eval_env_until("prevrepro", &[]);
        for name in ["old", "r1", "r2"] {
            copy_dir(&env.project_file(""), &env.work.join(name));
        }
        train_and_select(&env, "old");
        env.ok(&["evaluate", "--project-dir", "old", "--candidate", "1"]);
        for (dir, seed) in [("r1", "1"), ("r2", "2"), ("proj", "5")] {
            env.ok(&[
                "train",
                "--project-dir",
                dir,
                "--candidate",
                "1",
                "--train-seed",
                seed,
            ]);
            env.ok(&["select", "--project-dir", dir]);
        }
        for dir in ["r1", "r2"] {
            env.ok(&["evaluate", "--project-dir", dir, "--candidate", "1"]);
        }
        let out = env.ok(&[
            "evaluate",
            "--project-dir",
            "proj",
            "--candidate",
            "1",
            "--previous-project-dir",
            "old",
            "--seed-run-project",
            "r1",
            "--seed-run-project",
            "r2",
        ]);
        let comparison = out
            .find(",\"comparison\":{\"previous\":")
            .expect("comparison");
        let reproducibility = out
            .find("},\"reproducibility\":{\"runs\":[{\"seed\":1,")
            .expect("reproducibility");
        assert!(comparison < reproducibility, "{out}");
        assert!(
            out.contains(
                "\"verdict\":\"all_pairs_overlap\",\"disjoint_pairs\":[]},\"diagnostics\":{"
            ),
            "{out}"
        );
        let record =
            std::fs::read_to_string(env.project_file("candidates/1/evaluation_record.json"))
                .expect("record");
        let previous = record
            .find(",\"previous_comparison\":{")
            .expect("previous_comparison");
        let repro = record
            .find("},\"reproducibility\":{\"seeds\":[1,2,5],")
            .expect("reproducibility");
        assert!(previous < repro, "{record}");
        assert!(
            record.ends_with(",\"verdict\":\"all_pairs_overlap\"}}\n"),
            "{record}"
        );
    }

    /// ディレクトリを再帰的に複製する（権限を保つ。テスト用）。
    fn copy_dir(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).expect("mkdir");
        for entry in std::fs::read_dir(from).expect("read_dir") {
            let entry = entry.expect("entry");
            let target = to.join(entry.file_name());
            if entry.file_type().expect("type").is_dir() {
                copy_dir(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), &target).expect("copy");
            }
        }
        std::fs::set_permissions(to, std::fs::metadata(from).expect("meta").permissions())
            .expect("chmod");
    }

    /// 旧モデルとの比較の `evaluate` 引数（`--previous-project-dir`。#488）。
    fn evaluate_with_previous<'a>(project: &'a str, previous: &'a str) -> [&'a str; 7] {
        [
            "evaluate",
            "--project-dir",
            project,
            "--candidate",
            "1",
            "--previous-project-dir",
            previous,
        ]
    }

    /// `work/<name>/` で `train 0 → train 1 → select` まで進める（`register → inspect` 済みのプロジェクト）。
    fn train_and_select(env: &Env, name: &str) {
        for index in ["0", "1"] {
            env.ok(&["train", "--project-dir", name, "--candidate", index]);
        }
        env.ok(&["select", "--project-dir", name]);
    }

    /// ディレクトリ配下（再帰）のファイルの相対パスとバイト列（旧プロジェクトを書き換えないことの確認用）。
    fn tree_snapshot(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        let mut out = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).expect("read_dir") {
                let path = entry.expect("entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    let bytes = std::fs::read(&path).unwrap_or_default();
                    out.push((path.strip_prefix(dir).expect("prefix").to_path_buf(), bytes));
                }
            }
        }
        out.sort();
        out
    }

    /// 最終 test の台帳に適用ロック `config-*.lock` が 1 つでもあるか（再帰。台帳が無ければ `false`）。
    fn has_config_lock(env: &Env, project: &str) -> bool {
        let ledger = env.work.join(project).join("final_test_ledger");
        ledger.is_dir()
            && tree_snapshot(&ledger).iter().any(|(p, _)| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("config-"))
            })
    }

    /// 読み取り専用に置かれたファイルを書き換える（改ざんの模擬）。
    fn overwrite_read_only(path: &Path, bytes: &[u8]) {
        let mut perm = std::fs::metadata(path).expect("meta").permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0o600);
        std::fs::set_permissions(path, perm).expect("chmod");
        std::fs::write(path, bytes).expect("write");
    }

    /// `"key":"<string>"` の文字列値を取り出す。
    fn string_field<'a>(json: &'a str, key: &str) -> &'a str {
        let marker = format!("\"{key}\":\"");
        let rest = json.split(&marker).nth(1).expect("key exists");
        &rest[..rest.find('"').expect("value end")]
    }

    /// REQ-26・REQ-27・REQ-39・TASK-26.1・#488: `evaluate --previous-project-dir` は旧プロジェクトの保存済み予測
    /// （再推論しない）と正誤を比べる。旧の評価未完了・予測の改ざん・凍結データの不一致・cwd 外は `invalid_input`
    /// で、新の台帳に適用ロックを作らず（適用権を失わない）、旧プロジェクトは書き換えない。同じ凍結データでは
    /// `evaluation_data:"same"`・全 12 件が共通で、同じモデルなら遷移は 0（両方正解 = 正解数）。終了コードは 0 の
    /// まま、評価記録に区間を持たない `previous_comparison` が入り、`package` はそれを照合しない。
    pub fn req26_issue488_evaluate_compares_with_previous_project() {
        let env = eval_env_until("prevsame", &[]);
        copy_dir(&env.project_file(""), &env.work.join("old"));
        train_and_select(&env, "old");
        train_and_select(&env, "proj");
        let with_prev = evaluate_with_previous("proj", "old");
        let rejected = |message: &str| {
            assert_eq!(
                env.fails(&with_prev, 64, "invalid_input"),
                format!("{{\"code\":\"invalid_input\",\"message\":\"{message}\"}}\n")
            );
            assert!(!has_config_lock(&env, "proj"));
        };
        rejected("previous candidate has not been evaluated");
        env.ok(&["evaluate", "--project-dir", "old", "--candidate", "1"]);

        // 予測ファイルの改ざん（評価記録の `predictions_sha256` と不一致）。
        let preds = env
            .work
            .join("old/candidates/1/evaluation_predictions.jsonl");
        let original = std::fs::read(&preds).expect("preds");
        overwrite_read_only(&preds, &[original.as_slice(), b"\n"].concat());
        rejected("prediction file does not match the evaluation record");
        overwrite_read_only(&preds, &original);
        // 旧の凍結データの改ざん（凍結記録と不一致）。
        let old_eval = env.work.join("old/data/evaluation.jsonl");
        let eval_original = std::fs::read(&old_eval).expect("eval");
        overwrite_read_only(&old_eval, &eval_original.repeat(2));
        let out = env.fails(&with_prev, 64, "invalid_input");
        assert!(out.contains("eval data hash mismatch"), "{out}");
        assert!(!has_config_lock(&env, "proj"));
        overwrite_read_only(&old_eval, &eval_original);
        // cwd 外の旧プロジェクト。
        env.fails(&evaluate_with_previous("proj", ".."), 64, "invalid_input");
        assert!(!has_config_lock(&env, "proj"));

        let old_before = tree_snapshot(&env.work.join("old"));
        let out = env.ok(&with_prev);
        assert_eq!(tree_snapshot(&env.work.join("old")), old_before);
        let correct = number_field(&out, "correct") as u64;
        let old_record =
            std::fs::read_to_string(env.work.join("old/candidates/1/evaluation_record.json"))
                .expect("old record");
        let previous = format!(
            "{{\"candidate_id\":\"c3\",\"onnx_sha256\":\"{}\",\"definition_sha256\":\"{}\",\"evaluation_sha256\":\"{}\"}}",
            Sha256Digest::of_bytes(
                &std::fs::read(env.work.join("old").join(C3_DIR).join("model.onnx"))
                    .expect("old onnx")
            )
            .to_hex(),
            string_field(&old_record, "definition_sha256"),
            string_field(&old_record, "evaluation_sha256"),
        );
        let counts = format!(
            "\"n\":12,\"both_correct\":{correct},\"correct_to_incorrect\":0,\"incorrect_to_correct\":0,\"both_wrong\":{}",
            12 - correct
        );
        assert!(
            out.contains(&format!(
                "}},\"comparison\":{{\"previous\":{previous},\"premise\":\"same_label_set\",\"removed_labels\":[],\"added_labels\":[],\"evaluation_data\":\"same\",\"n_common\":12,\"n_previous_only\":0,\"n_current_only\":0,\"counts\":{{{counts},\"correct_to_incorrect_ci95\":{{\"lo\":0.0,\"hi\":"
            )),
            "{out}"
        );
        // 遷移 0 件の Wilson 95% 区間（0/12）: 下限 0・上限 = z² / (n + z²) = 3.8416 / 15.8416。
        for key in ["correct_to_incorrect_ci95", "incorrect_to_correct_ci95"] {
            let ci = out.split(&format!("\"{key}\":")).nth(1).expect("ci");
            assert!(number_field(ci, "lo").abs() < 1e-9, "{out}");
            assert!(
                (number_field(ci, "hi") - 0.242_500_757_499_242_5).abs() < 1e-9,
                "{out}"
            );
        }
        assert!(
            out.contains("}}},\"reproducibility\":null,\"diagnostics\":{"),
            "{out}"
        );
        // REQ-29・#492: 旧定義と選択肢数が同じなら診断の限界の注記は無い。
        assert!(out.contains(",\"limitations\":[],"), "{out}");
        let record =
            std::fs::read_to_string(env.project_file("candidates/1/evaluation_record.json"))
                .expect("record");
        assert!(
            record.ends_with(&format!(
                ",\"previous_comparison\":{{\"previous\":{previous},\"premise\":\"same_label_set\",\"evaluation_data\":\"same\",\"n_common\":12,\"counts\":{{{counts}}}}}}}\n"
            )),
            "{record}"
        );
        // 比較の欄は `package` の照合対象ではない（記録の他の欄は従来どおり照合される）。
        assert_eq!(env.ok(&PACKAGE), package_line(&env, C3_DIR, NULL_HEAD));
    }

    /// 定義・学習データ・評価データを `work/<dir>/` に置く（`register` の入力元。#488）。
    fn write_def_dir(env: &Env, dir: &str, definition: &str, train: &str, evaluation: &str) {
        let d = env.work.join(dir);
        std::fs::create_dir_all(&d).expect("def dir");
        std::fs::write(d.join("definition.json"), definition).expect("definition");
        std::fs::write(d.join("train.jsonl"), train).expect("train");
        std::fs::write(d.join("evaluation.jsonl"), evaluation).expect("evaluation");
    }

    /// `work/<dir>/definition.json` から `name` を登録し、`inspect → train 0 → train 1 → select` まで進める。
    fn register_and_select(env: &Env, dir: &str, name: &str) {
        let definition = format!("{dir}/definition.json");
        env.ok(&[
            "register",
            "--definition",
            &definition,
            "--project-dir",
            name,
        ]);
        env.ok(&["inspect", "--project-dir", name]);
        train_and_select(env, name);
    }

    /// 旧の予測ファイルで、id が `prefix` で始まる行のうち予測ラベルが正解（id の 2 番目の語）と一致する件数。
    fn old_correct_with_prefix(env: &Env, prefix: &str) -> u64 {
        let preds = std::fs::read_to_string(
            env.work
                .join("old/candidates/1/evaluation_predictions.jsonl"),
        )
        .expect("preds");
        preds
            .lines()
            .filter(|l| string_field(l, "id").starts_with(prefix))
            .filter(|l| {
                let gold = string_field(l, "id").split('-').nth(1).expect("label");
                string_field(l, "predicted_label") == gold
            })
            .count() as u64
    }

    /// REQ-26・REQ-17・TASK-26.1・26.2・#488・#489: 評価データが異なれば `common_subset` で、id・input・正解ラベルが
    /// すべて一致する行だけを比べる。選択肢 gamma を delta に置き換えた新プロジェクトでは、前提は
    /// `label_set_differs`（削除 gamma・追加 delta）、共通は alpha・beta の 8 件（旧のみ 4・新のみ 4）。
    /// id をすべて変えた評価データでは共通 0 件で `counts:null`（停止しない・exit 0）。
    pub fn req26_issue489_previous_comparison_on_different_data_and_labels() {
        let env = eval_env_until("prevdiff", &[]);
        copy_dir(&env.project_file(""), &env.work.join("old"));
        train_and_select(&env, "old");
        env.ok(&["evaluate", "--project-dir", "old", "--candidate", "1"]);

        let swap = |text: String| text.replace("gamma", "delta");
        write_def_dir(
            &env,
            "def_delta",
            &swap(definition_text()),
            &swap(train_jsonl()),
            &swap(evaluation_jsonl()),
        );
        register_and_select(&env, "def_delta", "delta");
        let out = env.ok(&evaluate_with_previous("delta", "old"));
        let both_correct =
            old_correct_with_prefix(&env, "e-alpha-") + old_correct_with_prefix(&env, "e-beta-");
        assert!(
            out.contains(&format!(
                ",\"premise\":\"label_set_differs\",\"removed_labels\":[\"gamma\"],\"added_labels\":[\"delta\"],\"evaluation_data\":\"common_subset\",\"n_common\":8,\"n_previous_only\":4,\"n_current_only\":4,\"counts\":{{\"n\":8,\"both_correct\":{both_correct},\"correct_to_incorrect\":0,\"incorrect_to_correct\":0,\"both_wrong\":{},",
                8 - both_correct
            )),
            "{out}"
        );
        let record =
            std::fs::read_to_string(env.work.join("delta/candidates/1/evaluation_record.json"))
                .expect("record");
        assert!(
            record.contains(
                ",\"premise\":\"label_set_differs\",\"evaluation_data\":\"common_subset\",\"n_common\":8,"
            ),
            "{record}"
        );

        write_def_dir(
            &env,
            "def_renamed",
            &definition_text(),
            &train_jsonl(),
            &evaluation_jsonl().replace("\"id\":\"e-", "\"id\":\"n-"),
        );
        register_and_select(&env, "def_renamed", "renamed");
        let out = env.ok(&evaluate_with_previous("renamed", "old"));
        assert!(
            out.contains(
                ",\"premise\":\"same_label_set\",\"removed_labels\":[],\"added_labels\":[],\"evaluation_data\":\"common_subset\",\"n_common\":0,\"n_previous_only\":12,\"n_current_only\":12,\"counts\":null},\"reproducibility\":null,\"diagnostics\":{"
            ),
            "{out}"
        );
        let record =
            std::fs::read_to_string(env.work.join("renamed/candidates/1/evaluation_record.json"))
                .expect("record");
        assert!(
            record.ends_with(
                ",\"premise\":\"same_label_set\",\"evaluation_data\":\"common_subset\",\"n_common\":0,\"counts\":null}}\n"
            ),
            "{record}"
        );
    }
    /// REQ-27・REQ-39: `train_seed.txt` を `1`→`2` に書き換えると `select` は request 不一致で止まる。
    /// 正準形でない内容（`+1`・`abc`・範囲外・空・末尾改行・先頭ゼロ）は記録不正で `invalid_input`。
    pub fn train_seed_record_tamper_is_rejected() {
        let env = inspected("trainseedtamper");
        env.ok(&[
            "train",
            "--project-dir",
            "proj",
            "--candidate",
            "0",
            "--train-seed",
            "1",
        ]);
        let path = env.project_file("candidates/0/train_seed.txt");
        std::fs::write(&path, "2").expect("tamper");
        assert_eq!(
            env.fails(&SELECT, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"train request does not match the candidate\"}\n"
        );
        let invalid = "{\"code\":\"invalid_input\",\"message\":\"train seed record is invalid\"}\n";
        for bad in ["+1", "abc", "4294967296", "", "1\n", "01"] {
            std::fs::write(&path, bad).expect("tamper");
            assert_eq!(env.fails(&SELECT, 64, "invalid_input"), invalid, "{bad:?}");
        }
        std::fs::write(&path, "1").expect("restore");
        env.ok(&SELECT);
    }

    /// REQ-17: `--train-seed` 省略時は split の seed（42）がリクエストに入り、`train_seed.txt` は作らない。
    pub fn train_seed_default_uses_split_seed() {
        let env = inspected("trainseeddef");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let request = std::fs::read_to_string(env.project_file("candidates/0/request.json"))
            .expect("request");
        assert!(request.contains("\"seed\":42"), "{request}");
        assert!(!env.project_file("candidates/0/train_seed.txt").exists());
    }

    /// REQ-39: データに異常（重複 id 等）があると inspect が停止し、分割記録を残さない。
    pub fn inspect_rejects_invalid_records() {
        let env = Env::new("badrecords", false);
        std::fs::write(
            env.work.join("def").join("train.jsonl"),
            "{\"id\":\"a\",\"input\":\"x\",\"output\":{\"intent\":\"alpha\"},\"group_id\":\"g\"}\nnot json\n",
        )
        .expect("bad data");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        let out = env.fails(&["inspect", "--project-dir", "proj"], 64, "invalid_input");
        assert!(!out.contains("not json"), "{out}");
        assert!(!env.project_file("split.json").exists());
    }

    fn packaged(case: &str) -> Env {
        let env = inspected(case);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["select", "--project-dir", "proj"]);
        env.ok(&["package", "--project-dir", "proj"]);
        env
    }

    /// REQ-32・REQ-39: パッケージの記載（sha256・label_order）と実体が食い違うと infer は拒否する。
    pub fn infer_rejects_tampered_package() {
        let env = packaged("tamper");
        let meta = env.project_file("package/artifact.json");
        let original = std::fs::read_to_string(&meta).expect("artifact.json");
        let onnx_hash = Sha256Digest::of_bytes(
            &std::fs::read(env.project_file("package/model.onnx")).expect("onnx"),
        )
        .to_hex();
        let text_args = ["infer", "--package", "proj/package", "--text", "alpha"];

        std::fs::write(&meta, original.replace(&onnx_hash, &"0".repeat(64))).expect("tamper sha");
        assert_eq!(
            env.fails(&text_args, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"package model does not match its recorded hash\"}\n"
        );
        std::fs::write(
            &meta,
            original.replace(
                "\"label_order\":[\"alpha\",\"beta\",\"gamma\"]",
                "\"label_order\":[\"beta\",\"alpha\",\"gamma\"]",
            ),
        )
        .expect("tamper labels");
        assert_eq!(
            env.fails(&text_args, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"package label order does not match definition\"}\n"
        );
        std::fs::write(&meta, &original).expect("restore");
        env.ok(&text_args);
    }

    /// 版管理台帳の 3 件の期待値（`id`・作成時刻は共通。#491）。
    fn ledger_entries(env: &Env, project: &str, id: &str, created_at: &str) -> String {
        let sha = |rel: &str| {
            Sha256Digest::of_bytes(&std::fs::read(env.work.join(project).join(rel)).expect("read"))
                .to_hex()
        };
        format!(
            r#"{{"kind":"model","id":"{id}","sha256":"{}","created_at_unix":{created_at}}},{{"kind":"data","id":"{id}","sha256":"{}","created_at_unix":{created_at}}},{{"kind":"experiment","id":"{id}","sha256":"{}","created_at_unix":{created_at}}}"#,
            sha("package/artifact.json"),
            sha("data/train.jsonl"),
            sha("selection_record.json"),
        )
    }

    /// 台帳の先頭の `created_at_unix` の値（実時計のため値は決まらない）。
    fn first_created_at(ledger: &str) -> String {
        let rest = ledger
            .split("\"created_at_unix\":")
            .nth(1)
            .expect("created_at_unix");
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        assert!(!digits.is_empty(), "{ledger}");
        digits
    }

    /// `infer --package <package> --text alpha [extra...]` の実行結果。
    fn infer_text(env: &Env, package: &str, extra: &[&str]) -> (i32, String) {
        let mut args = vec!["infer", "--package", package, "--text", "alpha sample 1"];
        args.extend_from_slice(extra);
        env.run(&args)
    }

    fn invalid_line(message: &str) -> String {
        format!("{{\"code\":\"invalid_input\",\"message\":\"{message}\"}}\n")
    }

    /// REQ-39・REQ-33・TASK-39.3・TASK-39.6・#491: `package` が版管理台帳に model・data・experiment の 3 件
    /// （`v1`・sha256 は配布用 `artifact.json`・`data/train.jsonl`・`selection_record.json`）を宣言順の 1 行 JSON で
    /// 書いて読み取り専用にし、既存の台帳があれば `package/` の有無によらず 64 で止める。
    /// `infer --version-ledger` は一致なら従来と同一の行（単件・`--input-file`）、`artifact.json` の改変・未記録の版・
    /// `--version-id` 単独・cwd 外の台帳・不正な台帳は 64、2 MiB 超は 20。`kind_version` の拒否は台帳照合より先。
    /// 証拠の種別: テストハーネス（偽ワーカー・固定 fixture ONNX）。
    pub fn req39_issue491_package_records_ledger_and_infer_verifies_it() {
        let env = packaged("ledger");
        let ledger_path = env.project_file("version_ledger.json");
        let ledger = std::fs::read_to_string(&ledger_path).expect("ledger");
        let created_at = first_created_at(&ledger);
        assert_eq!(
            ledger,
            format!(
                "{{\"schema_version\":1,\"entries\":[{}]}}\n",
                ledger_entries(&env, "proj", "v1", &created_at)
            )
        );
        let mode = std::os::unix::fs::PermissionsExt::mode(
            &std::fs::metadata(&ledger_path).expect("meta").permissions(),
        );
        assert_eq!(mode & 0o777, 0o400);

        // 既存の台帳は上書きしない（`package/` を消しても同じ）。
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            invalid_line("version ledger already exists")
        );
        let package_dir = env.project_file("package");
        let package_copy = env.work.join("package-copy");
        copy_dir(&package_dir, &package_copy);
        std::fs::remove_dir_all(&package_dir).expect("remove package");
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            invalid_line("version ledger already exists")
        );
        assert!(!package_dir.exists());
        copy_dir(&package_copy, &package_dir);
        assert_eq!(
            std::fs::read_to_string(&ledger_path).expect("ledger"),
            ledger
        );

        // 一致なら従来と同一の行（単件・最新版の既定・`--version-id v1`・`--input-file`）。
        let ledger_arg = "proj/version_ledger.json";
        let plain = infer_text(&env, "proj/package", &[]);
        assert_eq!(plain.0, 0, "{}", plain.1);
        assert_eq!(
            infer_text(&env, "proj/package", &["--version-ledger", ledger_arg]),
            plain
        );
        assert_eq!(
            infer_text(
                &env,
                "proj/package",
                &["--version-ledger", ledger_arg, "--version-id", "v1"]
            ),
            plain
        );
        std::fs::write(
            env.work.join("batch.jsonl"),
            "{\"id\":\"a\",\"input\":\"alpha sample 1\"}\n{\"id\":\"b\",\"input\":\"gamma sample 2\"}\n",
        )
        .expect("batch");
        let batch = [
            "infer",
            "--package",
            "proj/package",
            "--input-file",
            "batch.jsonl",
        ];
        let plain_batch = env.run(&batch);
        assert_eq!(plain_batch.0, 0, "{}", plain_batch.1);
        let mut with_ledger = batch.to_vec();
        with_ledger.extend_from_slice(&["--version-ledger", ledger_arg]);
        assert_eq!(env.run(&with_ledger), plain_batch);

        // 未記録の版・`--version-id` 単独・不正な版 ID は 64。
        assert_eq!(
            infer_text(
                &env,
                "proj/package",
                &["--version-ledger", ledger_arg, "--version-id", "v2"]
            ),
            (64, invalid_line("version is not recorded"))
        );
        assert_eq!(
            infer_text(&env, "proj/package", &["--version-id", "v1"]),
            (
                64,
                invalid_line("option --version-id requires --version-ledger")
            )
        );
        assert_eq!(
            infer_text(
                &env,
                "proj/package",
                &["--version-ledger", ledger_arg, "--version-id", "../v1"]
            ),
            (
                64,
                invalid_line("version id contains characters outside [A-Za-z0-9._-]")
            )
        );

        // cwd 外の台帳と、cwd 内に置いた cwd 外を指す symlink は 64（経路の拒否）。
        std::fs::copy(&ledger_path, env.base.join("outside.json")).expect("copy outside");
        std::os::unix::fs::symlink(env.base.join("outside.json"), env.work.join("link.json"))
            .expect("symlink");
        for ledger in ["../outside.json", "link.json"] {
            let (code, out) = infer_text(&env, "proj/package", &["--version-ledger", ledger]);
            assert_eq!(code, 64, "{ledger}: {out}");
            assert!(
                out.starts_with("{\"code\":\"invalid_input\",\"message\":\"path rejected: "),
                "{out}"
            );
        }

        // 未知キーの台帳は 64、2 MiB 超は 20。
        std::fs::write(
            env.work.join("unknown.json"),
            ledger.replace("]}\n", "],\"x\":1}\n"),
        )
        .expect("unknown");
        assert_eq!(
            infer_text(&env, "proj/package", &["--version-ledger", "unknown.json"]),
            (64, invalid_line("version ledger is invalid"))
        );
        std::fs::write(env.work.join("big.json"), vec![b' '; 2 * 1024 * 1024 + 1]).expect("big");
        let (code, out) = infer_text(&env, "proj/package", &["--version-ledger", "big.json"]);
        assert_eq!(code, 20, "{out}");
        assert!(out.starts_with("{\"code\":\"limit_exceeded\","), "{out}");

        // `artifact.json` を 1 バイト変える（末尾に空白。JSON としては有効で台帳なしなら通る）と 64。
        let meta = env.project_file("package/artifact.json");
        let original = std::fs::read(&meta).expect("artifact.json");
        overwrite_read_only(&meta, &[original.as_slice(), b" "].concat());
        assert_eq!(infer_text(&env, "proj/package", &[]).0, 0);
        assert_eq!(
            infer_text(&env, "proj/package", &["--version-ledger", ledger_arg]),
            (64, invalid_line("package does not match version ledger"))
        );
        // `kind_version` の拒否は台帳照合より先（台帳とも一致しないが、版の拒否が返る）。
        let text = String::from_utf8(original.clone()).expect("utf8");
        assert!(text.contains("\"kind_version\":1"), "{text}");
        overwrite_read_only(
            &meta,
            text.replace("\"kind_version\":1", "\"kind_version\":99")
                .as_bytes(),
        );
        assert_eq!(
            infer_text(&env, "proj/package", &["--version-ledger", ledger_arg]),
            (
                64,
                invalid_line("kind_version rejected: unsupported_kind_version")
            )
        );
        overwrite_read_only(&meta, &original);
        assert_eq!(
            infer_text(&env, "proj/package", &["--version-ledger", ledger_arg]),
            plain
        );

        // `definition.json` を 1 バイト変える（末尾に空白。JSON としては有効）と、`artifact.json` の
        // `definition_sha256` との照合で台帳の有無によらず 64（台帳の model ハッシュが定義にも束縛される）。
        let definition = env.project_file("package/definition.json");
        let original_def = std::fs::read(&definition).expect("definition.json");
        overwrite_read_only(&definition, &[original_def.as_slice(), b" "].concat());
        for extra in [&[][..], &["--version-ledger", ledger_arg][..]] {
            assert_eq!(
                infer_text(&env, "proj/package", extra),
                (
                    64,
                    invalid_line("package definition does not match its recorded hash")
                )
            );
        }
        overwrite_read_only(&definition, &original_def);
        assert_eq!(infer_text(&env, "proj/package", &[]), plain);
    }

    /// REQ-39・#491: `definition_sha256` は `package` が配布用にだけ書く欄で、候補側の `artifact.json` に最初から
    /// あれば（追記で重複キーを作らないよう）`package` は 64 で拒否し、`package/` も台帳も作らない。
    pub fn req39_issue491_package_rejects_candidate_with_definition_sha256() {
        let env = inspected("defshacand");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&SELECT);
        let meta = env.project_file(&format!("{C1_DIR}/artifact.json"));
        let text = std::fs::read_to_string(&meta).expect("artifact.json");
        let close = text.trim_end().len() - 1;
        let tampered = format!(
            "{},\"definition_sha256\":\"{}\"{}",
            &text[..close],
            "a".repeat(64),
            &text[close..]
        );
        overwrite_read_only(&meta, tampered.as_bytes());
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            invalid_line("artifact metadata does not match the model file")
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("version_ledger.json").exists());
    }

    /// REQ-39・TASK-39.3-2・TASK-39.6・#491: `package --previous-project-dir OLD` は OLD の台帳の全件に今回の 3 件
    /// （`v2`）を足し、stdout に `"version":{"id":"v2","previous":"v1"}` を載せる。新台帳で旧パッケージは
    /// `--version-id v1` で通り、`v2`（既定）では 64。OLD の `artifact.json` を 1 バイト変える・OLD の台帳が無い
    /// ときは 64 で、新プロジェクトに台帳も `package/` も作らない。
    pub fn req39_issue491_package_previous_project_dir_carries_ledger() {
        let env = inspected("ledgerprev");
        for name in ["old", "proj2", "proj3"] {
            copy_dir(&env.project_file(""), &env.work.join(name));
        }
        // 旧は c1 だけ、新は c1・c3 を学習して c3 を選ぶ（配布用 `artifact.json` が旧と異なる）。
        env.ok(&["train", "--project-dir", "old", "--candidate", "0"]);
        env.ok(&["select", "--project-dir", "old"]);
        for name in ["proj", "proj2", "proj3"] {
            train_and_select(&env, name);
        }
        // OLD の台帳が無い（まだ package していない）と 64。
        assert_eq!(
            env.fails(
                &[
                    "package",
                    "--project-dir",
                    "proj",
                    "--previous-project-dir",
                    "old"
                ],
                64,
                "invalid_input"
            ),
            invalid_line("previous version ledger is missing")
        );
        assert!(!env.project_file("version_ledger.json").exists());
        assert!(!env.project_file("package").exists());

        env.ok(&["package", "--project-dir", "old"]);
        let old_ledger =
            std::fs::read_to_string(env.work.join("old/version_ledger.json")).expect("old");
        let out = env.ok(&[
            "package",
            "--project-dir",
            "proj",
            "--previous-project-dir",
            "old",
        ]);
        assert!(
            out.ends_with(",\"infer_p95\":null,\"version\":{\"id\":\"v2\",\"previous\":\"v1\"}}\n"),
            "{out}"
        );
        let ledger =
            std::fs::read_to_string(env.project_file("version_ledger.json")).expect("ledger");
        let old_entries = old_ledger
            .strip_prefix("{\"schema_version\":1,\"entries\":[")
            .and_then(|r| r.strip_suffix("]}\n"))
            .expect("old entries");
        let new_created_at = first_created_at(ledger.split(",\"id\":\"v2\"").nth(1).expect("v2"));
        assert_eq!(
            ledger,
            format!(
                "{{\"schema_version\":1,\"entries\":[{old_entries},{}]}}\n",
                ledger_entries(&env, "proj", "v2", &new_created_at)
            )
        );

        // 前版復帰: 旧パッケージは v1 で通り、既定（最新の v2）では一致しない。新パッケージは v2 で通る。
        let ledger_arg = "proj/version_ledger.json";
        let old_plain = infer_text(&env, "old/package", &[]);
        assert_eq!(old_plain.0, 0, "{}", old_plain.1);
        assert_eq!(
            infer_text(
                &env,
                "old/package",
                &["--version-ledger", ledger_arg, "--version-id", "v1"]
            ),
            old_plain
        );
        assert_eq!(
            infer_text(&env, "old/package", &["--version-ledger", ledger_arg]),
            (64, invalid_line("package does not match version ledger"))
        );
        let new_plain = infer_text(&env, "proj/package", &[]);
        assert_eq!(
            infer_text(
                &env,
                "proj/package",
                &["--version-ledger", ledger_arg, "--version-id", "v2"]
            ),
            new_plain
        );

        // OLD の `artifact.json` を 1 バイト変えると、引き継ぎを拒否して何も作らない。
        let meta = env.work.join("old/package/artifact.json");
        let original = std::fs::read(&meta).expect("artifact.json");
        overwrite_read_only(&meta, &[original.as_slice(), b" "].concat());
        assert_eq!(
            env.fails(
                &[
                    "package",
                    "--project-dir",
                    "proj2",
                    "--previous-project-dir",
                    "old"
                ],
                64,
                "invalid_input"
            ),
            invalid_line("previous package does not match its version ledger")
        );
        assert!(!env.work.join("proj2/version_ledger.json").exists());
        assert!(!env.work.join("proj2/package").exists());
        // OLD の `package/artifact.json` が無いときも同じ拒否。
        std::fs::remove_file(&meta).expect("remove artifact.json");
        assert_eq!(
            env.fails(
                &[
                    "package",
                    "--project-dir",
                    "proj2",
                    "--previous-project-dir",
                    "old"
                ],
                64,
                "invalid_input"
            ),
            invalid_line("previous package does not match its version ledger")
        );
        std::fs::write(&meta, &original).expect("restore");

        // `--previous-project-dir` が cwd 外・cwd 外を指す symlink は 64（経路の拒否）。
        std::fs::create_dir_all(env.base.join("outside-old")).expect("outside dir");
        std::os::unix::fs::symlink(env.base.join("outside-old"), env.work.join("oldlink"))
            .expect("symlink");
        for previous in ["../outside-old", "oldlink"] {
            let (code, out) = env.run(&[
                "package",
                "--project-dir",
                "proj2",
                "--previous-project-dir",
                previous,
            ]);
            assert_eq!(code, 64, "{previous}: {out}");
            assert!(
                out.starts_with("{\"code\":\"invalid_input\",\"message\":\"path rejected: "),
                "{out}"
            );
        }
        // OLD の台帳が不正（未知キーは 64・2 MiB 超は 20）なら引き継がない。
        let old_ledger_path = env.work.join("old/version_ledger.json");
        overwrite_read_only(
            &old_ledger_path,
            old_ledger.replace("]}\n", "],\"x\":1}\n").as_bytes(),
        );
        assert_eq!(
            env.fails(
                &[
                    "package",
                    "--project-dir",
                    "proj2",
                    "--previous-project-dir",
                    "old"
                ],
                64,
                "invalid_input"
            ),
            invalid_line("previous version ledger is invalid")
        );
        overwrite_read_only(&old_ledger_path, &vec![b' '; 2 * 1024 * 1024 + 1]);
        env.fails(
            &[
                "package",
                "--project-dir",
                "proj2",
                "--previous-project-dir",
                "old",
            ],
            20,
            "limit_exceeded",
        );
        assert!(!env.work.join("proj2/version_ledger.json").exists());
        assert!(!env.work.join("proj2/package").exists());
        overwrite_read_only(&old_ledger_path, old_ledger.as_bytes());

        // 元に戻せば引き継げる（proj3 は OLD の台帳から v2 になる）。
        let out = env.ok(&[
            "package",
            "--project-dir",
            "proj3",
            "--previous-project-dir",
            "old",
        ]);
        assert!(
            out.ends_with(",\"version\":{\"id\":\"v2\",\"previous\":\"v1\"}}\n"),
            "{out}"
        );
    }

    /// `out_of_scope_label` を（あれば）定義へ足して package までを通した環境（#478）。
    fn packaged_with_out_of_scope(case: &str, out_of_scope: Option<&str>) -> Env {
        let env = Env::new(case, false);
        if let Some(label) = out_of_scope {
            let text = definition_text().replace(
                r#""io":{"input":"bytes"}"#,
                &format!(r#""io":{{"input":"bytes"}},"out_of_scope_label":"{label}""#),
            );
            std::fs::write(env.work.join("def").join("definition.json"), text).expect("def");
        }
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["select", "--project-dir", "proj"]);
        env.ok(&["package", "--project-dir", "proj"]);
        env
    }

    /// REQ-22・REQ-21・REQ-28・#478: 定義の `out_of_scope_label` が argmax の行は `--text` で
    /// exit 11（判定行を stdout に出す）、`--input-file`（`--out` を含む）では exit 0 のまま
    /// 該当行だけ `out_of_scope`。scores は `out_of_scope_label` なしと完全に同じ。
    pub fn infer_out_of_scope_label_marks_rows_and_exits_11() {
        let plain = packaged_with_out_of_scope("oos0", None);
        let infer_text = |env: &Env, text: &str| {
            env.run(&["infer", "--package", "proj/package", "--text", text])
        };
        let label_of = |line: &str| {
            let key = "\"predicted_label\":\"";
            let start = line.find(key).expect("label key") + key.len();
            let rest = &line[start..];
            rest[..rest.find('"').expect("quote")].to_string()
        };
        let to_oos = |line: &str| line.replace("\"status\":\"ok\"", "\"status\":\"out_of_scope\"");
        let probes = ["x", "yy", "alpha", "beta", "gamma", "zzzzzz"];
        let first = infer_text(&plain, probes[0]);
        assert_eq!(first.0, 0, "{}", first.1);
        let oos = label_of(&first.1);
        let other = probes
            .iter()
            .find(|t| label_of(&infer_text(&plain, t).1) != oos)
            .expect("a probe with a different label");

        let env = packaged_with_out_of_scope("oos1", Some(&oos));
        let (code, line) = infer_text(&env, probes[0]);
        assert_eq!(code, 11, "{line}");
        assert_eq!(line, to_oos(&first.1));
        let (code, line) = infer_text(&env, other);
        assert_eq!(code, 0, "{line}");
        assert_eq!(line, infer_text(&plain, other).1);

        let input = format!(
            "{{\"id\":\"a\",\"input\":\"{}\"}}\n{{\"id\":\"b\",\"input\":\"{other}\"}}\n",
            probes[0]
        );
        std::fs::write(env.work.join("in.jsonl"), &input).expect("in");
        std::fs::write(plain.work.join("in.jsonl"), &input).expect("in");
        let batch = [
            "infer",
            "--package",
            "proj/package",
            "--input-file",
            "in.jsonl",
        ];
        let (code, rows) = env.run(&batch);
        assert_eq!(code, 0, "{rows}");
        let (_, plain_rows) = plain.run(&batch);
        let mut lines = rows.lines();
        assert_eq!(
            lines.next().expect("row a"),
            to_oos(plain_rows.lines().next().expect("plain a"))
        );
        assert_eq!(
            lines.next().expect("row b"),
            plain_rows.lines().nth(1).expect("plain b")
        );
        let summary = env.ok(&infer_out_args("out.jsonl"));
        assert_eq!(
            summary,
            format!(
                "{{\"step\":\"infer\",\"status\":\"ok\",\"count\":2,\"sha256\":\"{}\"}}\n",
                Sha256Digest::of_bytes(rows.as_bytes()).to_hex()
            )
        );
        assert_eq!(
            std::fs::read(env.work.join("out.jsonl")).expect("out"),
            rows.as_bytes()
        );
    }

    const OUT_INPUT: &str = "{\"id\":\"a\",\"input\":\"x\"}\n{\"id\":\"b\",\"input\":\"yy\"}\n";

    fn infer_out_args(out: &str) -> [&str; 7] {
        [
            "infer",
            "--package",
            "proj/package",
            "--input-file",
            "in.jsonl",
            "--out",
            out,
        ]
    }

    /// REQ-33: `infer --out` は `--out` なしの stdout と同一バイト列を OUT へ書き、stdout は要約 1 つ。
    pub fn infer_out_writes_same_bytes_and_summary() {
        let env = packaged("outok");
        std::fs::write(env.work.join("in.jsonl"), OUT_INPUT).expect("in");
        let (code, expected) = env.run(&[
            "infer",
            "--package",
            "proj/package",
            "--input-file",
            "in.jsonl",
        ]);
        assert_eq!(code, 0, "{expected}");
        assert_eq!(expected.lines().count(), 2);
        let args = infer_out_args("out.jsonl");
        let summary = env.ok(&args);
        assert_eq!(
            summary,
            format!(
                "{{\"step\":\"infer\",\"status\":\"ok\",\"count\":2,\"sha256\":\"{}\"}}\n",
                Sha256Digest::of_bytes(expected.as_bytes()).to_hex()
            )
        );
        assert_eq!(
            std::fs::read(env.work.join("out.jsonl")).expect("out"),
            expected.as_bytes()
        );
    }

    /// REQ-33・REQ-39・REQ-21: OUT が既存・`..`・絶対パス・親なし・symlink（OUT 自体・親）は
    /// `invalid_input`（64）で、計算前に拒否し、何も作らず既存ファイルも変えない。
    pub fn infer_out_rejects_unsafe_targets() {
        let env = packaged("outbad");
        std::fs::write(env.work.join("in.jsonl"), OUT_INPUT).expect("in");
        std::fs::write(env.work.join("existing.jsonl"), "keep").expect("existing");
        std::fs::create_dir(env.work.join("d")).expect("d");
        std::os::unix::fs::symlink("d", env.work.join("dlink")).expect("dir symlink");
        std::os::unix::fs::symlink("d/target.jsonl", env.work.join("dangling.jsonl"))
            .expect("dangling symlink");
        std::os::unix::fs::symlink("existing.jsonl", env.work.join("filelink.jsonl"))
            .expect("file symlink");
        let absolute = env.work.join("abs.jsonl");
        let cases = [
            "existing.jsonl",
            "../escaped.jsonl",
            absolute.to_str().expect("utf8"),
            "nodir/x.jsonl",
            "dangling.jsonl",
            "filelink.jsonl",
            "dlink/x.jsonl",
            "d/..",
        ];
        for out in cases {
            let args = infer_out_args(out);
            env.fails(&args, 64, "invalid_input");
        }
        assert_eq!(
            std::fs::read_to_string(env.work.join("existing.jsonl")).expect("existing"),
            "keep"
        );
        assert!(!absolute.exists());
        assert!(!env.work.join("d/target.jsonl").exists());
        assert!(!env.work.join("d/x.jsonl").exists());
        assert!(!env.work.join("../escaped.jsonl").exists());
        // リンク先のない symlink は計算前（パッケージの読み込み前）に拒否される: 存在しない
        // `--package` でも、先に出るのは OUT の拒否。
        assert_eq!(
            env.fails(
                &[
                    "infer",
                    "--package",
                    "nopkg",
                    "--input-file",
                    "in.jsonl",
                    "--out",
                    "dangling.jsonl",
                ],
                64,
                "invalid_input"
            ),
            "{\"code\":\"invalid_input\",\"message\":\"output file already exists\"}\n"
        );
    }

    /// REQ-33・REQ-21: 計算失敗（不正な入力行）は stdout に `ErrorReport` だけを出し、OUT を作らない。
    pub fn infer_out_failure_leaves_no_file() {
        let env = packaged("outfail");
        std::fs::write(
            env.work.join("in.jsonl"),
            "{\"id\":\"a\",\"input\":\"x\"}\nnot json\n",
        )
        .expect("in");
        let args = infer_out_args("out.jsonl");
        env.fails(&args, 64, "invalid_input");
        assert!(!env.work.join("out.jsonl").exists());
    }

    /// REQ-27: `select` は保存済みの学習リクエストの validation が分割記録の validation 全体と
    /// 一致しなければ、候補を選ばず拒否する（記録の改変による部分集合での選定を防ぐ）。
    pub fn select_rejects_request_validation_not_matching_split() {
        let env = inspected("selsplit");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let request = env.project_file("candidates/0/request.json");
        let original = std::fs::read_to_string(&request).expect("request.json");
        let start = original
            .find("\"validation_inputs\":[")
            .expect("validation_inputs")
            + "\"validation_inputs\":[".len();
        let end = start + original[start..].find("},").expect("first element") + 2;
        let mut tampered = original.clone();
        tampered.replace_range(start..end, "");
        std::fs::write(&request, tampered).expect("tamper request");
        let out = env.run(&["select", "--project-dir", "proj"]);
        assert_eq!(out.0, 64, "{}", out.1);
        assert!(!env.project_file("selection_record.json").exists());
        std::fs::write(&request, original).expect("restore");
        env.ok(&["select", "--project-dir", "proj"]);
    }

    /// REQ-27: `select` は保存済みの学習リクエストが既定候補 N の種類・構成と一致しなければ、
    /// 採点せず `invalid_input` で止める（別の構成の学習結果を候補 N として選ばない）。
    pub fn select_rejects_request_not_matching_default_candidate() {
        let env = inspected("selcand");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let request = env.project_file("candidates/0/request.json");
        let original = std::fs::read_to_string(&request).expect("request.json");
        assert!(original.contains("\"seed\":42"), "{original}");
        std::fs::write(&request, original.replace("\"seed\":42", "\"seed\":43"))
            .expect("tamper request");
        assert_eq!(
            env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"train request does not match the candidate\"}\n"
        );
        assert!(!env.project_file("selection_record.json").exists());
        std::fs::write(&request, original).expect("restore");
        env.ok(&["select", "--project-dir", "proj"]);
    }

    /// REQ-27・REQ-39: `package` は選定記録を信じず選定をやり直し、記録の候補 ID・添字を別の学習済み
    /// 候補へ書き換えると `invalid_input`（64）で止まり、`package/` もステージングも作らない。
    pub fn package_rejects_selection_record_rewritten_to_other_candidate() {
        let env = inspected("pkgrewrite");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["select", "--project-dir", "proj"]);
        let record = env.project_file("selection_record.json");
        let c1_record = std::fs::read_to_string(&record).expect("record of c1");
        assert!(c1_record.contains("\"candidate_index\":0"), "{c1_record}");
        std::fs::remove_file(&record).expect("remove record");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "1"]);
        env.ok(&["select", "--project-dir", "proj"]);
        let c3_record = std::fs::read_to_string(&record).expect("record of c3");
        assert!(c3_record.contains("\"candidate_index\":1"), "{c3_record}");
        // 実際の選定は候補 1（c3）。記録を候補 0（c1、学習済み）へ書き換える。
        std::fs::write(&record, &c1_record).expect("rewrite record");
        assert_eq!(
            env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"selection record does not match the candidate\"}\n"
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
        std::fs::write(&record, &c3_record).expect("restore record");
        env.ok(&["package", "--project-dir", "proj"]);
    }

    /// REQ-39: ハッシュは `artifact.json` と一致するが ONNX ではないファイル（pickle 先頭バイトの偽装・
    /// ONNX 以外の中身）は、`infer` と同じ `invalid_input`（64）で公開前に止まり、`package/` を作らない。
    pub fn package_rejects_non_onnx_model_with_matching_hash() {
        let env = inspected("pkgnononnx");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["select", "--project-dir", "proj"]);
        let dir = env.project_file("candidates/0/model-c1");
        let onnx = dir.join("model.onnx");
        let meta = dir.join("artifact.json");
        let meta_original = std::fs::read_to_string(&meta).expect("artifact.json");
        let onnx_original = std::fs::read(&onnx).expect("onnx");
        let old_hash = Sha256Digest::of_bytes(&onnx_original).to_hex();
        for (label, bytes, expected) in [
            (
                "not onnx at all",
                b"this is not an onnx model".to_vec(),
                "{\"code\":\"invalid_input\",\"message\":\"format rejected: format_not_allowed\"}\n",
            ),
            (
                "pickle disguise",
                b"\x80\x04\x95 pickle".to_vec(),
                "{\"code\":\"invalid_input\",\"message\":\"format rejected: format_not_allowed\"}\n",
            ),
        ] {
            let new_hash = Sha256Digest::of_bytes(&bytes).to_hex();
            std::fs::write(&onnx, &bytes).expect("replace onnx");
            std::fs::write(&meta, meta_original.replace(&old_hash, &new_hash)).expect("meta");
            assert_eq!(
                env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input"),
                expected,
                "{label}"
            );
            assert!(!env.project_file("package").exists(), "{label}");
            assert!(!env.project_file("package.staging").exists(), "{label}");
        }
        std::fs::write(&onnx, onnx_original).expect("restore onnx");
        std::fs::write(&meta, meta_original).expect("restore meta");
        env.ok(&["package", "--project-dir", "proj"]);
    }

    /// 候補 0 の成果物をプロジェクト内の別の場所（`other/`）へ移した状態を作る。
    /// `request.json` の `root` と `result.json` の `artifact_dir` を、移動先に合わせて書き換える。
    fn relocate_candidate_zero_artifacts(env: &Env) {
        std::fs::create_dir_all(env.project_file("other")).expect("other");
        std::fs::rename(
            env.project_file("candidates/0/model-c1"),
            env.project_file("other/model-c1"),
        )
        .expect("move artifacts");
        let project = env.project_file("");
        let project = project.to_str().expect("utf8").trim_end_matches('/');
        let old_root = format!("{project}/candidates/0");
        let new_root = format!("{project}/other");
        for file in ["request.json", "result.json"] {
            let path = env.project_file(&format!("candidates/0/{file}"));
            let text = std::fs::read_to_string(&path).expect(file);
            assert!(text.contains(&old_root), "{file}: {text}");
            std::fs::write(&path, text.replace(&old_root, &new_root)).expect("rewrite");
        }
    }

    /// REQ-39: 候補 0 の `request.json` の `root` と `result.json` の `artifact_dir` を、プロジェクト内の
    /// 別の場所へ揃えて書き換えても（リクエストと結果の整合は保たれる）、`select` は候補 0 の期待する
    /// `root` と一致しないため `invalid_input`（64）で止まり、選定記録を作らない。
    pub fn select_rejects_request_root_outside_candidate_dir() {
        let env = inspected("selroot");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        relocate_candidate_zero_artifacts(&env);
        assert_eq!(
            env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"train request does not match the candidate\"}\n"
        );
        assert!(!env.project_file("selection_record.json").exists());
    }

    /// REQ-39: 同じ差し替えを選定の後に行うと、`package` も `invalid_input`（64）で止まり、
    /// `package/` もステージングも作らない。
    pub fn package_rejects_request_root_outside_candidate_dir() {
        let env = inspected("pkgroot");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["select", "--project-dir", "proj"]);
        relocate_candidate_zero_artifacts(&env);
        assert_eq!(
            env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"train request does not match the candidate\"}\n"
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
    }

    /// REQ-39: `request.json` はそのままで、成果物のディレクトリ `candidates/0/model-c1` を
    /// プロジェクト内の別の場所（`other/`）への symlink にして `artifact_dir` が候補の外を指す場合、
    /// 保存済みの結果の再検証（期待する `artifact_dir` と不一致）で `invalid_input`（64）として止まり、
    /// `package/` を作らない。
    pub fn package_rejects_artifact_dir_outside_candidate_dir() {
        let env = inspected("pkgoutside");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["select", "--project-dir", "proj"]);
        std::fs::create_dir_all(env.project_file("other")).expect("other");
        let link = env.project_file("candidates/0/model-c1");
        std::fs::rename(&link, env.project_file("other/model-c1")).expect("move");
        std::os::unix::fs::symlink("../../other/model-c1", &link).expect("symlink");
        let result = env.project_file("candidates/0/result.json");
        let text = std::fs::read_to_string(&result).expect("result.json");
        std::fs::write(
            &result,
            text.replace("/candidates/0/model-c1", "/other/model-c1"),
        )
        .expect("rewrite result");
        assert_eq!(
            env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"stored train result is invalid\"}\n"
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
    }

    /// REQ-39: `artifact.json` の `kind_version` が選定候補の学習リクエストと食い違うと、公開前に
    /// `invalid_input`（64）で止まり `package/` を作らない。
    pub fn package_rejects_artifact_kind_version_mismatch() {
        let env = inspected("pkgkv");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["select", "--project-dir", "proj"]);
        let meta = env.project_file("candidates/0/model-c1/artifact.json");
        let original = std::fs::read_to_string(&meta).expect("artifact.json");
        assert!(original.contains("\"kind_version\":1"), "{original}");
        std::fs::write(
            &meta,
            original.replace("\"kind_version\":1", "\"kind_version\":2"),
        )
        .expect("tamper");
        assert_eq!(
            env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"artifact kind_version does not match the selected candidate\"}\n"
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
        std::fs::write(&meta, original).expect("restore");
        env.ok(&["package", "--project-dir", "proj"]);
    }

    /// REQ-27・REQ-32・REQ-39: `package` は選定記録の候補 ID、`artifact.json` の `label_order`・`kind`
    /// が選定候補・定義と食い違うと、`package/` を残さず拒否する。
    pub fn package_rejects_mismatched_selection_and_metadata() {
        let env = inspected("pkgmismatch");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["select", "--project-dir", "proj"]);
        let record = env.project_file("selection_record.json");
        let original = std::fs::read_to_string(&record).expect("selection record");
        std::fs::write(
            &record,
            original.replace("\"candidate_id\":\"", "\"candidate_id\":\"other-"),
        )
        .expect("tamper record");
        assert_eq!(
            env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"selection record does not match the candidate\"}\n"
        );
        std::fs::write(&record, &original).expect("restore record");

        let meta = env.project_file("candidates/0/model-c1/artifact.json");
        let meta_original = std::fs::read_to_string(&meta).expect("artifact.json");
        std::fs::write(
            &meta,
            meta_original.replace(
                "\"label_order\":[\"alpha\",\"beta\",\"gamma\"]",
                "\"label_order\":[\"beta\",\"alpha\",\"gamma\"]",
            ),
        )
        .expect("tamper labels");
        assert_eq!(
            env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"package label order does not match definition\"}\n"
        );
        std::fs::write(
            &meta,
            meta_original.replace("\"kind\":\"c1\"", "\"kind\":\"c3\""),
        )
        .expect("tamper kind");
        env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input");
        assert!(!env.project_file("package").exists());
        std::fs::write(&meta, &meta_original).expect("restore meta");
        env.ok(&["package", "--project-dir", "proj"]);
    }

    /// 評価データありで `register → inspect → train 0 → train 1` まで進める（評価はまだ）。
    fn eval_trained(case: &str) -> Env {
        eval_env_until(
            case,
            &[
                &["train", "--project-dir", "proj", "--candidate", "0"],
                &["train", "--project-dir", "proj", "--candidate", "1"],
            ],
        )
    }

    const EVALUATE_0: [&str; 5] = ["evaluate", "--project-dir", "proj", "--candidate", "0"];
    const EVALUATE_1: [&str; 5] = ["evaluate", "--project-dir", "proj", "--candidate", "1"];
    const PACKAGE: [&str; 3] = ["package", "--project-dir", "proj"];
    const SELECT: [&str; 3] = ["select", "--project-dir", "proj"];

    /// `"key":<number>` の数値（次の `,` または `}` まで）を取り出す。
    fn number_field(json: &str, key: &str) -> f64 {
        let marker = format!("\"{key}\":");
        let rest = json.split(&marker).nth(1).expect("key exists");
        let end = rest.find([',', '}']).expect("value end");
        rest[..end].parse().expect("number")
    }

    fn file_sha256(env: &Env, rel: &str) -> String {
        Sha256Digest::of_bytes(&std::fs::read(env.project_file(rel)).expect("read")).to_hex()
    }

    /// REQ-33・REQ-24・REQ-27: 評価データありで 7 工程がすべて非対話で exit 0 まで完走し、
    /// `evaluate` は JSON 1 つ（正解率・Macro-F1）と評価完了の記録を残す。選定（`select`）が先で、
    /// 選定前・選定候補以外の `evaluate` は拒否される（REQ-27）。
    pub fn full_pipeline_completes_with_evaluation_data() {
        let env = eval_trained("fullevl");
        // 選定前は、どの候補も最終 test に適用できない。
        assert_eq!(
            env.fails(&EVALUATE_1, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"candidate selection has not been recorded\"}\n"
        );
        assert!(!env.project_file("final_test_ledger").exists());
        assert_eq!(
            env.ok(&["select", "--project-dir", "proj"]),
            "{\"step\":\"select\",\"status\":\"ok\",\"candidate\":1,\"kind\":\"c3\",\"significance\":null}\n"
        );
        // 選定されていない候補は評価できない（台帳にも触れない）。
        assert_eq!(
            env.fails(&EVALUATE_0, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"candidate is not the selected candidate\"}\n"
        );
        assert!(!env.project_file("final_test_ledger").exists());
        let out = env.ok(&EVALUATE_1);
        let prefix = "{\"step\":\"evaluate\",\"status\":\"ok\",\"candidate\":1,\"kind\":\"c3\",\"n_total\":12,\"correct\":";
        assert!(out.starts_with(prefix), "{out}");
        let correct = number_field(&out, "correct");
        assert!((0.0..=12.0).contains(&correct), "{out}");
        assert!(
            (number_field(&out, "accuracy") - correct / 12.0).abs() < 1e-9,
            "{out}"
        );
        assert!(out.contains("\"macro_f1\":"), "{out}");
        // REQ-24・#480: 既存 8 キーの後ろに 6 キーが宣言順で並び、後続 issue 分の 3 キーは null。
        let keys = [
            "\"macro_f1\":",
            "\"macro_f1_excluded_labels\":[",
            "\"per_label\":[{\"label\":\"alpha\",\"support\":4,",
            "\"type_meaning_quadrant\":{\"type_ok_meaning_ok\":",
            "\"out_of_scope_label\":null,\"calibration\":{\"temperature\":",
            "\"abstention\":{\"answered\":",
        ];
        let at: Vec<usize> = keys.iter().map(|k| out.find(k).expect(k)).collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{out}");
        assert!(out.contains(",\"abstention\":{\"answered\":"), "{out}");
        // REQ-26・#488・#490: `--previous-project-dir`・`--seed-run-project` が無ければ `comparison`・
        // `reproducibility` は `null`（`abstention` の後ろにこの順）。
        assert!(
            out.contains("},\"comparison\":null,\"reproducibility\":null,\"diagnostics\":{"),
            "{out}"
        );
        // 型と意味の 5 区分の合計は n_total。評価器の正解数と ok_ok が一致する。
        let quadrant: f64 = [
            "type_ok_meaning_ok",
            "type_ok_meaning_ng",
            "type_ng_count",
            "abstain",
            "error",
        ]
        .iter()
        .map(|k| number_field(&out, k))
        .sum();
        assert_eq!(quadrant, 12.0, "{out}");
        assert_eq!(number_field(&out, "type_ok_meaning_ok"), correct, "{out}");
        assert!(
            env.project_file("candidates/1/evaluation_record.json")
                .is_file()
        );
        assert_eq!(env.ok(&PACKAGE), package_line(&env, C3_DIR, NULL_HEAD));
        let text = env.ok(&[
            "infer",
            "--package",
            "proj/package",
            "--text",
            "alpha sample 1",
        ]);
        assert!(
            text.starts_with("{\"id\":\"input\",\"status\":\"ok\""),
            "{text}"
        );
        std::fs::write(
            env.work.join("batch.jsonl"),
            "{\"id\":\"a\",\"input\":\"alpha sample 1\"}\n",
        )
        .expect("batch");
        let (code, batch) = env.run(&[
            "infer",
            "--package",
            "proj/package",
            "--input-file",
            "batch.jsonl",
        ]);
        assert_eq!(code, 0, "{batch}");
    }

    /// `evaluate` を最後まで進め、stdout と評価記録を返す。`rotate` なら評価データの正解ラベルを
    /// すべて alpha にする（凍結前に差し替える。validation・train は変えない）。
    fn evaluate_with_eval_labels(case: &str, rotate: bool) -> (String, String) {
        let env = Env::new(case, true);
        if rotate {
            let rotated = evaluation_jsonl()
                .replace("\"intent\":\"gamma\"", "\"intent\":\"alpha\"")
                .replace("\"intent\":\"beta\"", "\"intent\":\"alpha\"");
            std::fs::write(env.work.join("def").join("evaluation.jsonl"), rotated).expect("eval");
        }
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "1"]);
        env.ok(&SELECT);
        let out = env.ok(&EVALUATE_1);
        let record =
            std::fs::read_to_string(env.project_file("candidates/1/evaluation_record.json"))
                .expect("record");
        (out, record)
    }

    /// `"calibration":{...}` の部分文字列（stdout 用）。
    fn calibration_json(json: &str) -> &str {
        let start = json.find("\"calibration\":{").expect("calibration");
        let rest = &json[start..];
        &rest[..=rest.find('}').expect("end")]
    }

    /// REQ-22・REQ-27・#477: 校正（T・τ）は validation だけから決まる。凍結 test の正解ラベルを入れ替えて
    /// 正解数が変わっても、stdout・評価記録の `calibration` は変わらない。validation 9 件を使い、
    /// 記録の `validation_answered` は stdout の `validation_coverage` × 件数と一致する。
    pub fn evaluate_calibration_ignores_frozen_test_labels() {
        let (out_a, record_a) = evaluate_with_eval_labels("calib-a", false);
        let (out_b, record_b) = evaluate_with_eval_labels("calib-b", true);
        let calib = calibration_json(&out_a);
        assert_eq!(calib, calibration_json(&out_b), "{out_a}\n{out_b}");
        // 正解ラベルをずらすと正解数は変わる（評価データの変更が効いている）。
        assert_ne!(
            number_field(&out_a, "correct"),
            number_field(&out_b, "correct")
        );
        // 具体値（浮動小数は許容差 1e-9。OS ごとの exp / ln の末尾桁の差を吸収する）。
        assert!(calib.contains("\"adopted\":true,"), "{calib}");
        for (key, expected) in [
            ("temperature", 0.632_290_658_237_596_8),
            ("threshold", 0.435_068_099_450_584_67),
            ("validation_coverage", 8.0 / 9.0),
        ] {
            assert!(
                (number_field(calib, key) - expected).abs() < 1e-9,
                "{calib}"
            );
        }
        assert_eq!(number_field(calib, "n_validation"), 9.0, "{calib}");
        let t = number_field(calib, "temperature");
        let tau = number_field(calib, "threshold");
        let coverage = number_field(calib, "validation_coverage");
        assert!(
            (0.05..=20.0).contains(&t) && (0.0..=1.0).contains(&tau),
            "{calib}"
        );
        let answered = (coverage * 9.0).round() as u64;
        assert!(answered >= 8, "coverage >= 80%: {calib}");
        for record in [&record_a, &record_b] {
            assert!(
                record.contains(&format!(
                    "\"calibration\":{{\"temperature\":{t},\"adopted\":true,\"threshold\":{tau},\"n_validation\":9,\"validation_answered\":{answered}}}"
                )),
                "{record}"
            );
        }
    }

    /// `out_of_scope_label` を（あれば）足し、評価データの正解ラベルを（`rotate` なら）すべて alpha にして
    /// `evaluate` まで進め、stdout・評価記録・予測ファイルを返す（#479・#478）。
    fn evaluate_with_oos(case: &str, oos: Option<&str>, rotate: bool) -> (String, String, String) {
        let (env, out) = evaluate_with_oos_env(case, oos, rotate);
        let read = |rel: &str| std::fs::read_to_string(env.project_file(rel)).expect(rel);
        (
            out,
            read("candidates/1/evaluation_record.json"),
            read("candidates/1/evaluation_predictions.jsonl"),
        )
    }

    /// [`evaluate_with_oos`] と同じ手順で、`evaluate` まで済んだ環境と stdout を返す。
    fn evaluate_with_oos_env(case: &str, oos: Option<&str>, rotate: bool) -> (Env, String) {
        let env = Env::new(case, true);
        if let Some(label) = oos {
            let text = definition_text().replace(
                r#""io":{"input":"bytes"}"#,
                &format!(r#""io":{{"input":"bytes"}},"out_of_scope_label":"{label}""#),
            );
            std::fs::write(env.work.join("def").join("definition.json"), text).expect("def");
        }
        if rotate {
            let rotated = evaluation_jsonl()
                .replace("\"intent\":\"gamma\"", "\"intent\":\"alpha\"")
                .replace("\"intent\":\"beta\"", "\"intent\":\"alpha\"");
            std::fs::write(env.work.join("def").join("evaluation.jsonl"), rotated).expect("eval");
        }
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "1"]);
        env.ok(&SELECT);
        let out = env.ok(&EVALUATE_1);
        (env, out)
    }

    /// REQ-22・REQ-27・#479・#478: 保留の件数を持つ評価記録から対象外ラベルの欄だけ消すと、
    /// `package` は 64 で公開しない。元に戻せば成功する。
    pub fn package_rejects_abstention_record_without_out_of_scope_label() {
        let (env, _) = evaluate_with_oos_env("pkg-oos", Some("alpha"), false);
        let record_path = env.project_file("candidates/1/evaluation_record.json");
        let original = std::fs::read_to_string(&record_path).expect("record");
        assert!(original.contains("\"abstention\":{"), "{original}");
        let dropped = original.replacen("\"out_of_scope_label\":\"alpha\",", "", 1);
        assert_ne!(dropped, original);
        std::fs::write(&record_path, dropped).expect("tamper");
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"evaluation record does not match the package\"}\n"
        );
        assert!(!env.project_file("package").exists());
        std::fs::write(&record_path, original).expect("restore");
        env.ok(&PACKAGE);
    }

    /// `"abstention":{...}` の部分文字列。
    fn abstention_json(json: &str) -> &str {
        let start = json.find("\"abstention\":{").expect("abstention");
        let rest = &json[start..];
        &rest[..=rest.find('}').expect("end")]
    }

    /// REQ-22・REQ-27・#479・#478: `abstention` は validation の T・τ を凍結 test に適用した件数で、
    /// 対象外ラベルは τ ではなく定義の `out_of_scope_label` で数える。対象外は answered の内数で、
    /// answered + abstained が 12、coverage = answered / 12。対象外を指定しても `calibration` は不変で、評価データの正解ラベルを入れ替えても
    /// 件数（正解数以外）は変わらない。
    pub fn evaluate_abstention_counts_out_of_scope_within_answered() {
        let (plain, plain_record, preds) = evaluate_with_oos("abst-plain", None, false);
        let a = abstention_json(&plain);
        let n = |json: &str, key: &str| number_field(json, key) as u64;
        assert_eq!(n(a, "out_of_scope"), 0, "{plain}");
        assert_eq!(n(a, "answered") + n(a, "abstained"), 12, "{plain}");
        assert!(
            (number_field(a, "coverage") - n(a, "answered") as f64 / 12.0).abs() < 1e-9,
            "{plain}"
        );
        assert!(a.contains("\"adopted_error\":"), "{plain}");
        assert!(
            plain_record.contains(&format!(
                "\"abstention\":{{\"answered\":{},\"abstained\":{},\"out_of_scope\":0,\"correct_answered\":{}}}",
                n(a, "answered"),
                n(a, "abstained"),
                n(a, "correct_answered")
            )),
            "{plain_record}"
        );
        assert!(
            !plain_record.contains("\"out_of_scope_label\""),
            "{plain_record}"
        );

        // 最も多く予測されたラベルを対象外にする（argmax が対象外の行が必ず存在する）。
        let oos = LABELS
            .iter()
            .max_by_key(|l| {
                preds
                    .matches(&format!("\"predicted_label\":\"{l}\""))
                    .count()
            })
            .expect("label");
        let argmax_oos = preds
            .matches(&format!("\"predicted_label\":\"{oos}\""))
            .count() as u64;
        assert!(argmax_oos > 0);
        let (out, record, _) = evaluate_with_oos("abst-oos", Some(oos), false);
        let b = abstention_json(&out);
        assert!(
            out.contains(&format!("\"out_of_scope_label\":\"{oos}\",\"calibration\"")),
            "{out}"
        );
        assert_eq!(n(b, "out_of_scope"), argmax_oos, "{out}");
        assert_eq!(n(b, "answered") + n(b, "abstained"), 12, "{out}");
        assert!(n(b, "out_of_scope") <= n(b, "answered"), "{out}");
        assert!(
            (number_field(b, "coverage") - n(b, "answered") as f64 / 12.0).abs() < 1e-9,
            "{out}"
        );
        // 対象外の行は保留から外れ、残りの判定は対象外なしと同じ T・τ のまま。
        assert!(n(b, "abstained") <= n(a, "abstained"), "{out}");
        assert_eq!(calibration_json(&out), calibration_json(&plain));
        assert!(
            record.contains(&format!(
                "\"out_of_scope_label\":\"{oos}\",\"abstention\":{{"
            )),
            "{record}"
        );

        // 凍結 test の正解ラベルを入れ替えても、保留・対象外の件数は変わらない（正解数だけが変わる）。
        let (rotated, _, _) = evaluate_with_oos("abst-rot", Some(oos), true);
        let c = abstention_json(&rotated);
        for key in ["answered", "abstained", "out_of_scope"] {
            assert_eq!(n(b, key), n(c, key), "{out}\n{rotated}");
        }
        assert_eq!(calibration_json(&out), calibration_json(&rotated));
    }

    /// `"key":<値>` の値の生の文字列（次の `,` または `}` まで）。
    fn raw_field<'a>(json: &'a str, key: &str) -> &'a str {
        let marker = format!("\"{key}\":");
        let rest = json.split(&marker).nth(1).expect("key exists");
        &rest[..rest.find([',', '}']).expect("value end")]
    }

    /// 保留の確認用の評価データ（input・正解ラベル。#497）。固定 fixture の ONNX と validation の T・τ のもとで、
    /// 前半 6 件は確信度が τ 未満（予測は beta・gamma・gamma・gamma・beta・beta）、後半 6 件は τ 以上
    /// （alpha・beta・gamma・beta・alpha・gamma）になる入力（テストハーネスでの観測値から選んだ）。
    const ABSTAIN_EVAL: [(&str, &str); 12] = [
        ("x", "alpha"),
        ("zzz", "beta"),
        ("12345", "gamma"),
        ("beta sample", "alpha"),
        ("?", "beta"),
        ("..", "gamma"),
        ("alpha", "alpha"),
        ("beta", "beta"),
        ("g", "gamma"),
        ("bet", "alpha"),
        ("ab", "beta"),
        ("bg", "gamma"),
    ];

    /// [`ABSTAIN_EVAL`] の id・input（評価データと `--input-file` で共有する）。
    fn evaluation_batch() -> Vec<(String, String)> {
        ABSTAIN_EVAL
            .iter()
            .enumerate()
            .map(|(i, (input, _))| (format!("ab-{i}"), (*input).to_string()))
            .collect()
    }

    /// `evaluate`（`out_of_scope_label` は `oos`）→ `package` まで進め、`calibration.json` と容量内訳を確認したうえで、
    /// 評価データの入力に `infer --input-file` を当てた行を返す（#497）。abstain・out_of_scope の行数は `evaluate` の
    /// `abstention.abstained`・`out_of_scope` と一致し、各行は同じ id の `--text` の出力と一致する（abstain は exit 12・
    /// out_of_scope は 11・ok は 0）。`--out` の要約は行の sha256 と件数のまま。
    fn infer_on_evaluation_inputs(case: &str, oos: Option<&str>) -> (Env, String) {
        let env = Env::new(case, true);
        let mut definition = definition_text();
        if let Some(label) = oos {
            definition = definition.replace(
                r#""io":{"input":"bytes"}"#,
                &format!(r#""io":{{"input":"bytes"}},"out_of_scope_label":"{label}""#),
            );
        }
        std::fs::write(env.work.join("def").join("definition.json"), definition).expect("def");
        let evaluation: String = ABSTAIN_EVAL
            .iter()
            .enumerate()
            .map(|(i, (input, gold))| {
                format!(
                    "{{\"id\":\"ab-{i}\",\"input\":\"{input}\",\"output\":{{\"intent\":\"{gold}\"}},\"group_id\":\"abg-{i}\"}}\n"
                )
            })
            .collect();
        std::fs::write(env.work.join("def").join("evaluation.jsonl"), evaluation).expect("eval");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "1"]);
        env.ok(&SELECT);
        let out = env.ok(&EVALUATE_1);
        assert_eq!(env.ok(&PACKAGE), package_line(&env, C3_DIR, NULL_HEAD));
        let calib = std::fs::read_to_string(env.project_file("package/calibration.json"))
            .expect("calibration.json");
        let c = calibration_json(&out);
        assert_eq!(
            calib,
            format!(
                "{{\"onnx_sha256\":\"{}\",\"label_order\":[\"alpha\",\"beta\",\"gamma\"],\"temperature\":{},\"threshold\":{}}}\n",
                file_sha256(&env, "package/model.onnx"),
                raw_field(c, "temperature"),
                raw_field(c, "threshold")
            )
        );
        let capacity = capacity_json(&env, C3_DIR, None, false);
        assert!(
            capacity.contains(&format!(
                "\"calibration\":{{\"bytes\":{},\"file_count\":1}}",
                calib.len()
            )),
            "{capacity}"
        );
        // 配布用の `artifact.json` は候補側の末尾に `calibration_sha256`（`calibration.json` 全体の sha256）と
        // `definition_sha256`（#491）を足しただけ。候補側は書き換えない（評価記録の `artifact_meta_sha256` の照合対象。REQ-39）。
        let candidate_meta =
            std::fs::read_to_string(env.project_file(&format!("{C3_DIR}/artifact.json")))
                .expect("candidate artifact.json");
        assert!(!candidate_meta.contains("calibration_sha256"));
        let close = candidate_meta.trim_end().len() - 1;
        assert_eq!(
            std::fs::read_to_string(env.project_file("package/artifact.json"))
                .expect("artifact.json"),
            format!(
                "{},\"calibration_sha256\":\"{}\",\"definition_sha256\":\"{}\"{}",
                &candidate_meta[..close],
                file_sha256(&env, "package/calibration.json"),
                file_sha256(&env, "package/definition.json"),
                &candidate_meta[close..]
            )
        );

        let rows = evaluation_batch();
        let batch: String = rows
            .iter()
            .map(|(id, input)| format!("{{\"id\":\"{id}\",\"input\":\"{input}\"}}\n"))
            .collect();
        std::fs::write(env.work.join("batch.jsonl"), &batch).expect("batch");
        let (code, lines) = env.run(&EVAL_BATCH);
        assert_eq!(code, 0, "{lines}");
        assert_eq!(lines.lines().count(), 12, "{lines}");
        let a = abstention_json(&out);
        let count =
            |status: &str| lines.matches(&format!("\"status\":\"{status}\"")).count() as f64;
        assert_eq!(
            count("abstain"),
            number_field(a, "abstained"),
            "{out}\n{lines}"
        );
        assert_eq!(
            count("out_of_scope"),
            number_field(a, "out_of_scope"),
            "{out}\n{lines}"
        );
        for ((id, input), line) in rows.iter().zip(lines.lines()) {
            let (code, text) = env.run(&[
                "infer",
                "--package",
                "proj/package",
                "--text",
                input,
                "--id",
                id,
            ]);
            assert_eq!(text, format!("{line}\n"));
            let expected = if line.contains("\"status\":\"abstain\"") {
                12
            } else if line.contains("\"status\":\"out_of_scope\"") {
                11
            } else {
                0
            };
            assert_eq!(code, expected, "{text}");
        }
        let summary = env.ok(&[
            "infer",
            "--package",
            "proj/package",
            "--input-file",
            "batch.jsonl",
            "--out",
            "out.jsonl",
        ]);
        assert_eq!(
            summary,
            format!(
                "{{\"step\":\"infer\",\"status\":\"ok\",\"count\":12,\"sha256\":\"{}\"}}\n",
                Sha256Digest::of_bytes(lines.as_bytes()).to_hex()
            )
        );
        (env, lines)
    }

    const EVAL_BATCH: [&str; 5] = [
        "infer",
        "--package",
        "proj/package",
        "--input-file",
        "batch.jsonl",
    ];

    /// REQ-22・REQ-28・REQ-30・#497: 校正つきの評価記録から `package` が `calibration.json`（キー順固定・評価記録と同じ
    /// T・τ・配布 ONNX の sha256・定義の宣言順）を同梱し、容量の `calibration` 枠に 1 件計上する。`infer` の保留・対象外
    /// の行数は `evaluate` の件数と一致し（[`infer_on_evaluation_inputs`]）、対象外ラベルが argmax の行は τ 未満でも
    /// out_of_scope（11 を優先）。`calibration.json` を消すと保留しない（従来どおり ok）。
    /// 証拠の種別: テストハーネス（偽ワーカー・固定 fixture ONNX）。
    pub fn infer_abstains_with_packaged_calibration_like_evaluate() {
        let (env, plain) = infer_on_evaluation_inputs("inferabst", None);
        let statuses: Vec<&str> = plain
            .lines()
            .map(|l| {
                if l.contains("\"status\":\"abstain\"") {
                    "abstain"
                } else {
                    "ok"
                }
            })
            .collect();
        assert_eq!(statuses, [["abstain"; 6], ["ok"; 6]].concat(), "{plain}");
        // beta を対象外にすると、beta が argmax の保留行（x・?・..）も対象外が優先される（11 > 12）。
        let label = "beta";
        let (_, scoped) = infer_on_evaluation_inputs("inferoos", Some(label));
        assert_eq!(
            scoped.matches("\"status\":\"out_of_scope\"").count(),
            5,
            "{scoped}"
        );
        let to_oos = |line: &str| {
            line.replace("\"status\":\"ok\"", "\"status\":\"out_of_scope\"")
                .replace("\"status\":\"abstain\"", "\"status\":\"out_of_scope\"")
        };
        for (p, s) in plain.lines().zip(scoped.lines()) {
            if p.contains(&format!("\"predicted_label\":\"{label}\"")) {
                assert_eq!(s, to_oos(p));
            } else {
                assert_eq!(s, p);
            }
        }

        // 記録があるのに `calibration.json` を消すと 64（保留しない状態へ戻す削除を検出する。REQ-39）。
        std::fs::remove_file(env.project_file("package/calibration.json")).expect("rm");
        assert_eq!(
            env.fails(&EVAL_BATCH, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"package calibration is missing but its hash is recorded\"}\n"
        );
        // 校正なしのパッケージ（`calibration_sha256` も `calibration.json` も無い）なら保留を返さない。
        let meta = env.project_file("package/artifact.json");
        std::fs::copy(env.project_file(&format!("{C3_DIR}/artifact.json")), &meta)
            .expect("restore candidate artifact.json");
        let (code, lines) = env.run(&EVAL_BATCH);
        assert_eq!(code, 0, "{lines}");
        assert_eq!(
            lines,
            plain.replace("\"status\":\"abstain\"", "\"status\":\"ok\"")
        );
    }

    /// REQ-22・REQ-39・#497: `calibration.json` の改変は `artifact.json` の `calibration_sha256` との照合で
    /// `infer` が 64 で拒否する（τ を範囲内で変える・削除・記録なしの同梱を含む）。`artifact.json` の記録ごと
    /// 書き換えた場合も、内容（`onnx_sha256`・`label_order` の不一致・範囲外の T・τ・未知キー・壊れた JSON）は 64、
    /// symlink は 64、上限超過は 20 で拒否する。元に戻せば成功する。評価データなしのパッケージには
    /// `calibration.json` も `calibration_sha256` も無く、容量の `calibration` 枠は 0 件で、従来どおり exit 0。
    pub fn infer_rejects_tampered_calibration() {
        let plain = packaged("calibnone");
        assert!(!plain.project_file("package/calibration.json").exists());
        assert!(
            !std::fs::read_to_string(plain.project_file("package/artifact.json"))
                .expect("artifact.json")
                .contains("calibration_sha256")
        );
        plain.ok(&["infer", "--package", "proj/package", "--text", "alpha"]);
        assert!(
            capacity_json(&plain, C1_DIR, None, false)
                .contains("\"calibration\":{\"bytes\":0,\"file_count\":0}")
        );

        let (env, _) = evaluate_with_oos_env("calibtamper", None, false);
        env.ok(&PACKAGE);
        let path = env.project_file("package/calibration.json");
        let original = std::fs::read_to_string(&path).expect("calibration.json");
        let text_args = ["infer", "--package", "proj/package", "--text", "alpha"];
        let onnx_hash = file_sha256(&env, "package/model.onnx");
        let t = raw_field(&original, "temperature").to_string();
        let tau = raw_field(&original, "threshold").to_string();
        let mismatch = "{\"code\":\"invalid_input\",\"message\":\"package calibration does not match the model\"}\n";
        let invalid =
            "{\"code\":\"invalid_input\",\"message\":\"package calibration is invalid\"}\n";
        let meta = env.project_file("package/artifact.json");
        let original_meta = std::fs::read_to_string(&meta).expect("artifact.json");
        let recorded = file_sha256(&env, "package/calibration.json");
        assert!(
            original_meta.contains(&format!("\"calibration_sha256\":\"{recorded}\"")),
            "{original_meta}"
        );
        let hash_mismatch = "{\"code\":\"invalid_input\",\"message\":\"package calibration does not match its recorded hash\"}\n";

        // `artifact.json` を変えずに τ を範囲内で書き換える（保留の境界をずらす改変）。
        assert_ne!(tau, "0.25");
        std::fs::write(
            &path,
            original.replace(&format!("\"threshold\":{tau}"), "\"threshold\":0.25"),
        )
        .expect("tamper tau");
        assert_eq!(env.fails(&text_args, 64, "invalid_input"), hash_mismatch);
        // 削除（保留しない状態へ戻す）。
        std::fs::remove_file(&path).expect("rm");
        assert_eq!(
            env.fails(&text_args, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"package calibration is missing but its hash is recorded\"}\n"
        );
        // `artifact.json` から記録を消して `calibration.json` だけ残す。
        std::fs::write(&path, &original).expect("restore");
        std::fs::write(
            &meta,
            original_meta.replace(&format!(",\"calibration_sha256\":\"{recorded}\""), ""),
        )
        .expect("strip");
        assert_eq!(
            env.fails(&text_args, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"package calibration has no recorded hash\"}\n"
        );

        // 以降は `artifact.json` の記録ごと書き換えた場合（#168 の範囲）でも、内容の検査で止まることを確かめる。
        let cases: Vec<(String, &str)> = vec![
            (original.replace(&onnx_hash, &"0".repeat(64)), mismatch),
            (
                original.replace(
                    "[\"alpha\",\"beta\",\"gamma\"]",
                    "[\"beta\",\"alpha\",\"gamma\"]",
                ),
                mismatch,
            ),
            (
                original.replace("[\"alpha\",\"beta\",\"gamma\"]", "[\"alpha\",\"beta\"]"),
                mismatch,
            ),
            (
                original.replace(&format!("\"temperature\":{t}"), "\"temperature\":0.04"),
                invalid,
            ),
            (
                original.replace(&format!("\"temperature\":{t}"), "\"temperature\":20.5"),
                invalid,
            ),
            (
                original.replace(&format!("\"threshold\":{tau}"), "\"threshold\":1.5"),
                invalid,
            ),
            (
                original.replace(&format!("\"threshold\":{tau}"), "\"threshold\":-0.1"),
                invalid,
            ),
            (original.replace("}\n", ",\"extra\":1}\n"), invalid),
            ("not json".to_string(), invalid),
        ];
        for (tampered, expected) in &cases {
            assert_ne!(tampered, &original);
            std::fs::write(&path, tampered).expect("tamper");
            std::fs::write(
                &meta,
                original_meta.replace(
                    &recorded,
                    &Sha256Digest::of_bytes(tampered.as_bytes()).to_hex(),
                ),
            )
            .expect("rehash");
            assert_eq!(
                env.fails(&text_args, 64, "invalid_input"),
                *expected,
                "{tampered}"
            );
        }
        // 上限（MAX_DEFINITION_FILE_BYTES = 1 MiB）を超えるファイルは読まずに 20。
        std::fs::write(&path, vec![b' '; 1_048_577]).expect("oversize");
        env.fails(&text_args, 20, "limit_exceeded");
        // パッケージ外を指す symlink（正しい内容でも）は閉じ込めで拒否する。
        std::fs::write(env.project_file("outside.json"), &original).expect("outside");
        std::fs::remove_file(&path).expect("rm");
        std::os::unix::fs::symlink("../outside.json", &path).expect("symlink");
        env.fails(&text_args, 64, "invalid_input");
        std::fs::remove_file(&path).expect("rm link");
        std::fs::write(&path, &original).expect("restore");
        std::fs::write(&meta, &original_meta).expect("restore meta");
        let (code, line) = env.run(&text_args);
        assert!(code == 0 || code == 12, "{line}");
    }

    /// REQ-27: `evaluate` の前後で、モデル（ONNX・`artifact.json`）と評価データの sha256 が一致し、
    /// 評価完了記録の値が実ファイルのハッシュと一致する。
    pub fn evaluate_keeps_model_and_evaluation_hashes() {
        let env = eval_trained("evalhashes");
        env.ok(&SELECT);
        let files = [
            "candidates/1/model-c3/model.onnx",
            "candidates/1/model-c3/artifact.json",
            "data/evaluation.jsonl",
        ];
        let before: Vec<String> = files.iter().map(|f| file_sha256(&env, f)).collect();
        env.ok(&EVALUATE_1);
        let after: Vec<String> = files.iter().map(|f| file_sha256(&env, f)).collect();
        assert_eq!(before, after);
        let record =
            std::fs::read_to_string(env.project_file("candidates/1/evaluation_record.json"))
                .expect("record");
        for (key, hash) in [
            ("onnx_sha256", &before[0]),
            ("artifact_meta_sha256", &before[1]),
            ("evaluation_sha256", &before[2]),
        ] {
            assert!(
                record.contains(&format!("\"{key}\":\"{hash}\"")),
                "{key}: {record}"
            );
        }
        assert!(record.contains("\"config_id\":\"c3:seed42\""), "{record}");
    }

    /// 診断の基礎統計の期待 JSON（合成データは input がすべて異なるため `unique_inputs` は行数と同じ）。
    fn diagnostics_stats_json(counts: [usize; 3]) -> String {
        let n: usize = counts.iter().sum();
        let min = counts
            .iter()
            .copied()
            .filter(|c| *c > 0)
            .min()
            .expect("observed");
        let pick = |want: &dyn Fn(usize) -> bool| -> String {
            LABELS
                .iter()
                .zip(counts)
                .filter(|(_, c)| want(*c))
                .map(|(l, _)| format!("\"{l}\""))
                .collect::<Vec<_>>()
                .join(",")
        };
        let label_counts: Vec<String> = LABELS
            .iter()
            .zip(counts)
            .map(|(l, c)| format!("{{\"label\":\"{l}\",\"count\":{c}}}"))
            .collect();
        format!(
            "{{\"n_rows\":{n},\"unique_inputs\":{n},\"unique_labels\":{},\"label_counts\":[{}],\"min_label_count\":{min},\"min_labels\":[{}],\"unobserved_labels\":[{}],\"input_key_rule\":\"byte_exact\"}}",
            counts.iter().filter(|c| **c > 0).count(),
            label_counts.join(","),
            pick(&|c| c == min),
            pick(&|c| c == 0),
        )
    }

    /// REQ-29・REQ-27・TASK-29.1〜29.3・#492: `evaluate` の stdout の末尾 `diagnostics` が具体値で完全一致する。
    /// `train` は分割記録の train の行だけ（validation を含まない）、`eval` は凍結評価データの全 12 行、
    /// `confusable_pairs` は保存した予測（同じ 1 回の適用）の誤りを件数降順・同数は宣言順に並べたもの。
    /// 入力本文は出さず、評価記録にも入れない（テストハーネス。学習ワーカーは偽物）。
    pub fn req29_issue492_evaluate_outputs_diagnostics() {
        let env = eval_trained("diag");
        env.ok(&SELECT);
        let out = env.ok(&EVALUATE_1);

        let split = std::fs::read_to_string(env.project_file("split.json")).expect("split");
        // 正準化 JSON（キーは辞書順）の `splits.train.record_ids`。
        let ids = ["\"splits\":", "\"train\":", "\"record_ids\":["]
            .iter()
            .try_fold(split.as_str(), |rest, key| rest.split(key).nth(1))
            .expect("train ids");
        let train_ids: Vec<&str> = ids[..ids.find(']').expect("ids end")]
            .split(',')
            .map(|id| id.trim_matches('"'))
            .collect();
        let train_counts = LABELS.map(|l| {
            train_ids
                .iter()
                .filter(|id| id.starts_with(&format!("{l}-")))
                .count()
        });
        let n_train = train_ids.len();
        assert!(
            n_train < 90 && train_counts.iter().sum::<usize>() == n_train,
            "{split}"
        );

        // 保存した予測から誤りの組を数える（gold は id の `e-<label>-<i>` から）。
        let preds =
            std::fs::read_to_string(env.project_file("candidates/1/evaluation_predictions.jsonl"))
                .expect("predictions");
        let index = |l: &str| LABELS.iter().position(|x| *x == l).expect("label");
        let mut cells = [[0u64; 3]; 3];
        for line in preds.lines() {
            let gold = string_field(line, "id").split('-').nth(1).expect("gold");
            cells[index(gold)][index(string_field(line, "predicted_label"))] += 1;
        }
        let mut pairs: Vec<(u64, usize, usize)> = (0..3)
            .flat_map(|g| (0..3).map(move |p| (g, p)))
            .filter(|&(g, p)| g != p && cells[g][p] > 0)
            .map(|(g, p)| (cells[g][p], g, p))
            .collect();
        pairs.sort_by_key(|&(count, g, p)| (std::cmp::Reverse(count), g, p));
        let pairs: Vec<String> = pairs
            .iter()
            .take(10)
            .map(|&(count, g, p)| {
                format!(
                    "{{\"gold\":\"{}\",\"predicted\":\"{}\",\"count\":{count},\"gold_support\":4}}",
                    LABELS[g], LABELS[p]
                )
            })
            .collect();

        let expected = format!(
            ",\"reproducibility\":null,\"diagnostics\":{{\"train\":{},\"eval\":{},\"confusable_pairs\":[{}],\"limitations\":[],\"data_volume\":{{\"train_rows\":{n_train},\"level\":\"below_100\",\"effect\":\"large\",\"note\":\"training row count is below 100; row count had a large effect on accuracy in the PoC-11 learning curve (tendency only, not a guarantee; not used for pass/fail)\"}}}}}}\n",
            diagnostics_stats_json(train_counts),
            diagnostics_stats_json([4, 4, 4]),
            pairs.join(","),
        );
        assert!(out.ends_with(&expected), "{out}\n{expected}");
        // 入力本文（`<label> sample <i>`・`<label> evaluation <i>`）は出さない。
        assert!(
            !out.contains(" sample ") && !out.contains(" evaluation "),
            "{out}"
        );
        // 評価記録には入れない。
        let record =
            std::fs::read_to_string(env.project_file("candidates/1/evaluation_record.json"))
                .expect("record");
        assert!(
            !record.contains("diagnostics") && !record.contains("confusable"),
            "{record}"
        );
        // 診断は `package` の照合対象ではなく、従来どおり公開できる。
        env.ok(&PACKAGE);
    }
    /// REQ-27・REQ-41・#445: `evaluate` は評価データの 1 件ごとの予測を `evaluation_predictions.jsonl` へ
    /// 保存する。件数・id の順・予測ラベルが評価データ・`correct` と整合し、2 行目以降も同じ形式。
    pub fn evaluate_saves_per_record_predictions() {
        // 学習 seed を 1 にして学習する（採点入口は事前登録の seed {0,1,2} だけを受ける。#455）。
        let env = eval_env_until(
            "evalpreds",
            &[
                &[
                    "train",
                    "--project-dir",
                    "proj",
                    "--candidate",
                    "0",
                    "--train-seed",
                    "1",
                ],
                &[
                    "train",
                    "--project-dir",
                    "proj",
                    "--candidate",
                    "1",
                    "--train-seed",
                    "1",
                ],
            ],
        );
        env.ok(&SELECT);
        let out = env.ok(&EVALUATE_1);
        let text =
            std::fs::read_to_string(env.project_file("candidates/1/evaluation_predictions.jsonl"))
                .expect("predictions");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 12, "{text}");
        let mut matched = 0.0;
        let mut index = 0;
        for i in 0..4 {
            for l in LABELS {
                let line = lines[index];
                index += 1;
                let prefix =
                    format!("{{\"id\":\"e-{l}-{i}\",\"status\":\"ok\",\"predicted_label\":\"");
                assert!(line.starts_with(&prefix), "{line}");
                if line[prefix.len()..].starts_with(&format!("{l}\"")) {
                    matched += 1.0;
                }
                assert!(line.contains("\"scores\":{\"alpha\":"), "{line}");
            }
        }
        assert_eq!(
            number_field(&out, "correct").to_bits(),
            f64::to_bits(matched)
        );
        // REQ-33・REQ-35: 結果 JSON は stdout と同一バイトで保存される。
        let saved =
            std::fs::read(env.project_file("candidates/1/evaluation_report.json")).expect("report");
        assert_eq!(saved, out.as_bytes());
        // 既存なら上書きしない（評価記録と同じく 1 回限り）。
        env.fails(&EVALUATE_1, 64, "invalid_input");
        // 評価記録の `predictions_sha256` は予測ファイルの実 sha256（#445・REQ-27）。
        let record =
            std::fs::read_to_string(env.project_file("candidates/1/evaluation_record.json"))
                .expect("record");
        let preds_sha = file_sha256(&env, "candidates/1/evaluation_predictions.jsonl");
        assert!(
            record.ends_with(&format!(",\"predictions_sha256\":\"{preds_sha}\"}}\n")),
            "{record}"
        );
        // 評価記録の seed（1）と違う `--seed` の採点は、来歴照合で拒否される。
        let rejected_seed = Command::new(env!("CARGO_BIN_EXE_fandhe-edge-score"))
            .args([
                "--project-dir",
                "proj",
                "--seed",
                "2",
                "--candidate",
                "C3=proj/candidates/1/evaluation_predictions.jsonl",
            ])
            .current_dir(&env.work)
            .output()
            .expect("run fandhe-edge-score");
        assert_eq!(rejected_seed.status.code(), Some(64));
        // 保存した予測は PoC-26 の採点入口（`fandhe-edge-score`）でそのまま読め、`evaluate` と同じ正解数になる。
        let scored = Command::new(env!("CARGO_BIN_EXE_fandhe-edge-score"))
            .args([
                "--project-dir",
                "proj",
                "--seed",
                "1",
                "--candidate",
                "C3=proj/candidates/1/evaluation_predictions.jsonl",
            ])
            .current_dir(&env.work)
            .output()
            .expect("run fandhe-edge-score");
        let scored = String::from_utf8(scored.stdout).expect("utf8");
        assert!(scored.contains("\"n_total\":12,"), "{scored}");
        assert_eq!(
            number_field(&scored, "correct").to_bits(),
            f64::to_bits(matched),
            "{scored}"
        );
        // 予測ファイルを 1 バイト変える（0400 を外す）と、評価記録の sha256 と合わず拒否される。
        let pred_file = env.project_file("candidates/1/evaluation_predictions.jsonl");
        let mut perm = std::fs::metadata(&pred_file).expect("meta").permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0o600);
        std::fs::set_permissions(&pred_file, perm).expect("chmod");
        let mut bytes = std::fs::read(&pred_file).expect("read");
        bytes[0] = b'[';
        std::fs::write(&pred_file, bytes).expect("tamper");
        let rejected = Command::new(env!("CARGO_BIN_EXE_fandhe-edge-score"))
            .args([
                "--project-dir",
                "proj",
                "--seed",
                "1",
                "--candidate",
                "C3=proj/candidates/1/evaluation_predictions.jsonl",
            ])
            .current_dir(&env.work)
            .output()
            .expect("run fandhe-edge-score");
        assert_eq!(rejected.status.code(), Some(64));
        assert!(
            String::from_utf8(rejected.stdout)
                .expect("utf8")
                .contains("prediction file does not match the evaluation record"),
        );
    }

    /// REQ-27・#445: `evaluation_predictions.jsonl` が先に置かれていると、適用権を取る前に 64 で止まる。
    /// 取り除けばそのまま評価でき（適用権は未消費）、書いた予測ファイルは読み取り専用（0400）になる。
    pub fn evaluate_stops_before_acquiring_when_predictions_exist() {
        let env = eval_trained("evalpreplaced");
        env.ok(&SELECT);
        let preplaced = env.project_file("candidates/1/evaluation_predictions.jsonl");
        std::fs::write(&preplaced, "x\n").expect("preplace");
        assert_eq!(
            env.fails(&EVALUATE_1, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"candidate has already been evaluated on the frozen data\"}\n"
        );
        std::fs::remove_file(&preplaced).expect("remove");
        env.ok(&EVALUATE_1);
        let mode = std::os::unix::fs::PermissionsExt::mode(
            &std::fs::metadata(&preplaced).expect("meta").permissions(),
        );
        assert_eq!(mode & 0o777, 0o400);
    }

    /// REQ-28・REQ-27: 評価の `correct` は、同じ入力を配布パッケージへ `infer --input-file` した
    /// 予測と正解の一致件数に等しい（評価経路と推論経路の全件一致）。
    pub fn evaluate_correct_matches_infer_on_package() {
        let env = eval_trained("evalinfer");
        env.ok(&SELECT);
        let out = env.ok(&EVALUATE_1);
        env.ok(&PACKAGE);
        let mut batch = String::new();
        let mut golds = Vec::new();
        for i in 0..4 {
            for l in LABELS {
                batch.push_str(&format!(
                    "{{\"id\":\"e-{l}-{i}\",\"input\":\"{l} evaluation {i}\"}}\n"
                ));
                golds.push(l);
            }
        }
        std::fs::write(env.work.join("batch.jsonl"), batch).expect("batch");
        let (code, lines) = env.run(&[
            "infer",
            "--package",
            "proj/package",
            "--input-file",
            "batch.jsonl",
        ]);
        assert_eq!(code, 0, "{lines}");
        assert_eq!(lines.lines().count(), 12, "{lines}");
        let matched = lines
            .lines()
            .zip(&golds)
            .filter(|(line, gold)| line.contains(&format!("\"predicted_label\":\"{gold}\"")))
            .count();
        assert_eq!(
            number_field(&out, "correct").to_bits(),
            (matched as f64).to_bits(),
            "{out} matched={matched}"
        );
    }

    /// 合否基準 `min_accuracy_bp` を足した定義 JSON（#328）。
    fn acceptance_definition_text(extra: &str) -> String {
        definition_text().replacen(
            r#""io":{"input":"bytes"}"#,
            &format!(r#""io":{{"input":"bytes"}},"acceptance":{extra}"#),
            1,
        )
    }

    fn bp_definition_text(bp: u32) -> String {
        acceptance_definition_text(&format!(r#"{{"min_accuracy_bp":{bp}}}"#))
    }

    /// 評価データの入力（`evaluation_jsonl` と同じ順・同じ文字列）。
    fn evaluation_inputs() -> Vec<(String, String)> {
        let mut out = Vec::new();
        for i in 0..4 {
            for l in LABELS {
                out.push((format!("e-{l}-{i}"), format!("{l} evaluation {i}")));
            }
        }
        out
    }

    /// 基準なしで 7 工程を回し、選定された配布パッケージが評価入力 12 件に返す予測ラベルを得る
    /// （決定的な偽ワーカー・固定 fixture ONNX の推論。REQ-28 のとおり評価経路と一致する）。
    fn predicted_evaluation_labels() -> Vec<String> {
        let env = eval_trained("accpred");
        env.ok(&SELECT);
        env.ok(&EVALUATE_1);
        env.ok(&PACKAGE);
        let mut batch = String::new();
        for (id, input) in evaluation_inputs() {
            batch.push_str(&format!("{{\"id\":\"{id}\",\"input\":\"{input}\"}}\n"));
        }
        std::fs::write(env.work.join("batch.jsonl"), batch).expect("batch");
        let (code, lines) = env.run(&[
            "infer",
            "--package",
            "proj/package",
            "--input-file",
            "batch.jsonl",
        ]);
        assert_eq!(code, 0, "{lines}");
        let labels: Vec<String> = lines
            .lines()
            .map(|line| {
                line.split("\"predicted_label\":\"")
                    .nth(1)
                    .and_then(|r| r.split('"').next())
                    .expect("predicted label")
                    .to_string()
            })
            .collect();
        assert_eq!(labels.len(), 12, "{lines}");
        labels
    }

    /// 正解ラベルを `golds`（評価入力と同じ順）にした評価データと、`definition` を持つプロジェクトを
    /// `register → inspect → train 0・1 → select` まで進める（学習データ・入力は同じため選定は変わらない）。
    fn acceptance_env(case: &str, definition: &str, golds: &[String]) -> Env {
        let env = Env::new(case, false);
        std::fs::write(env.work.join("def").join("definition.json"), definition)
            .expect("definition");
        let mut jsonl = String::new();
        for ((id, input), gold) in evaluation_inputs().iter().zip(golds) {
            jsonl.push_str(&format!(
                r#"{{"id":"{id}","input":"{input}","output":{{"intent":"{gold}"}},"group_id":"g-{id}"}}"#
            ));
            jsonl.push('\n');
        }
        std::fs::write(env.work.join("def").join("evaluation.jsonl"), jsonl).expect("evaluation");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "1"]);
        env.ok(&SELECT);
        env
    }

    /// 予測と異なる（別の）ラベル。
    fn other_label(label: &str) -> String {
        LABELS
            .iter()
            .find(|l| **l != label)
            .expect("another label")
            .to_string()
    }

    /// REQ-24・REQ-33・#328: 合否基準ありの `package` が、Wilson 95% 区間で pass（exit 0）・
    /// fail（exit 10）・undeterminable（exit 12）の 3 値を判定項目つき JSON で返す。
    /// n=12 の区間（手計算）: 12/12 正解は lo≈0.7575、0/12 は hi≈0.2425、6/12 は基準 50% をまたぐ。
    /// fail・undeterminable でも公開の関門は容量だけで `package/` は公開される。
    /// 証拠の種別: テストハーネス（偽ワーカー・固定 fixture ONNX）。
    pub fn package_judges_acceptance_pass_fail_undeterminable() {
        let predicted = predicted_evaluation_labels();

        // c=12・基準 75%: pass（exit 0）。
        let env = acceptance_env("accpass", &bp_definition_text(7500), &predicted);
        env.ok(&EVALUATE_1);
        assert_eq!(env.ok(&PACKAGE), package_line(&env, C3_DIR, PASS_HEAD));
        assert!(env.project_file("package/artifact.json").is_file());

        // c=0・基準 25%: fail（exit 10）。
        let wrong: Vec<String> = predicted.iter().map(|p| other_label(p)).collect();
        let env = acceptance_env("accfail", &bp_definition_text(2500), &wrong);
        env.ok(&EVALUATE_1);
        assert_eq!(
            env.fails(&PACKAGE, 10, "judged_fail"),
            package_line(&env, C3_DIR, FAIL_HEAD)
        );
        assert!(env.project_file("package/artifact.json").is_file());
        assert!(!env.project_file("package.staging").exists());

        // c=6・基準 50%: 区間が基準をまたぐため undeterminable（exit 12）。
        let half: Vec<String> = predicted
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if i % 2 == 0 {
                    p.clone()
                } else {
                    other_label(p)
                }
            })
            .collect();
        let env = acceptance_env("accpend", &bp_definition_text(5000), &half);
        let evaluated = env.ok(&EVALUATE_1);
        assert_eq!(
            number_field(&evaluated, "correct").to_bits(),
            6.0_f64.to_bits()
        );
        assert_eq!(
            env.fails(&PACKAGE, 12, "pending"),
            package_line(&env, C3_DIR, PENDING_HEAD)
        );
        assert!(env.project_file("package/artifact.json").is_file());
    }

    /// REQ-17・REQ-24・#328: 合否基準があっても評価データが無ければ判定不能（exit 12）で、合格扱いにしない。
    pub fn package_with_acceptance_but_no_evaluation_data_is_undeterminable() {
        let env = Env::new("accnoeval", false);
        std::fs::write(
            env.work.join("def").join("definition.json"),
            bp_definition_text(0),
        )
        .expect("definition");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&SELECT);
        assert_eq!(
            env.fails(&PACKAGE, 12, "pending"),
            package_line(&env, C1_DIR, PENDING_HEAD)
        );
    }

    /// REQ-27・#328: `evaluate` の後に合否基準を書き換えると、評価記録の定義ハッシュが一致せず
    /// `package` は `invalid_input` で止まり、`package/`・ステージングを作らない
    /// （評価結果を見てから基準を調整できない）。
    pub fn package_rejects_acceptance_changed_after_evaluate() {
        let predicted = predicted_evaluation_labels();
        let env = acceptance_env("accchange", &bp_definition_text(7500), &predicted);
        env.ok(&EVALUATE_1);
        let definition = env.project_file("definition.json");
        let mut perm = std::fs::metadata(&definition).expect("meta").permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0o600);
        std::fs::set_permissions(&definition, perm).expect("chmod");
        std::fs::write(&definition, bp_definition_text(7600)).expect("rewrite definition");
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"evaluation record does not match the package\"}\n"
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
    }

    /// 上限 `limits` を足した定義 JSON（#338）。
    fn limits_definition_text(extra: &str) -> String {
        definition_text().replacen(
            r#""io":{"input":"bytes"}"#,
            &format!(r#""io":{{"input":"bytes"}},"limits":{extra}"#),
            1,
        )
    }

    /// 評価データなしで `limits` つきの定義を `register → inspect → train 0 → select` まで進める（#338）。
    fn limits_env(case: &str, limits: &str) -> Env {
        let env = Env::new(case, false);
        std::fs::write(
            env.work.join("def").join("definition.json"),
            limits_definition_text(limits),
        )
        .expect("definition");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&SELECT);
        env
    }

    /// p95 の出力の期待値の検証（実時計のため値は決まらない。#340）。`limit_us` と `exceeded` は固定、
    /// `p95_us` は ASCII 数字だけの整数で、`exceeded` が true のときは 2 以上（上限 1 µs を超える）。
    fn assert_p95_tail(line: &str, limit_us: u64, exceeded: bool) {
        let prefix = "\"infer_p95\":{\"p95_us\":";
        // 固定 fixture の ONNX は 250ms の目標よりずっと速いので `over_guideline` は false（REQ-31・#579）。
        let suffix = format!(
            ",\"limit_us\":{limit_us},\"exceeded\":{exceeded},\"guideline_us\":250000,\"over_guideline\":false}}}}\n"
        );
        let start = line.find(prefix).expect("infer_p95 key") + prefix.len();
        assert!(line.ends_with(&suffix), "{line}");
        let digits = &line[start..line.len() - suffix.len()];
        assert!(
            !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()),
            "{line}"
        );
        if exceeded {
            assert!(digits.parse::<u64>().expect("p95") >= 2, "{line}");
        }
    }

    /// REQ-31・REQ-30・REQ-21・#338・#340: p95 の上限が 1 µs だと超過（exit 20）で、`package/`・ステージングを
    /// 作らない。出力は容量内訳（上限内）と p95（`exceeded:true`）を含み、容量の超過と区別できる。
    /// 証拠の種別: テストハーネス（偽ワーカー・固定 fixture ONNX。実機の p95 ではない）。
    pub fn package_latency_limit_1us_is_limit_exceeded() {
        let env = limits_env("lat1us", r#"{"max_infer_p95_us":1}"#);
        let out = env.fails(&PACKAGE, 20, "limit_exceeded");
        let head = format!("{LIMIT_HEAD},{},", capacity_json(&env, C1_DIR, None, false));
        assert!(out.starts_with(&head), "{out}");
        assert_p95_tail(&out, 1, true);
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
    }

    /// REQ-31・REQ-30・#338・#340: 十分大きい p95 の上限なら合格で、出力に p95（`exceeded:false`）が載る。
    pub fn package_latency_limit_large_is_ok() {
        let env = limits_env("latlarge", r#"{"max_infer_p95_us":3600000000}"#);
        let out = env.ok(&PACKAGE);
        let head = format!("{NULL_HEAD},{},", capacity_json(&env, C1_DIR, None, false));
        assert!(out.starts_with(&head), "{out}");
        // 公開した結果は末尾に版が付く（#491）。p95 の検査はその手前までで行う。
        let out = out
            .strip_suffix(&format!(",{V1}}}\n"))
            .map(|h| format!("{h}}}\n"))
            .expect("version tail");
        assert_p95_tail(&out, 3_600_000_000, false);
        assert!(env.project_file("package/artifact.json").is_file());
    }

    /// REQ-30・REQ-21・#338・#340: 定義の `max_package_bytes` が容量の上限になり、超えると exit 20。
    /// 出力は `limit_bytes:1`・`exceeded:true` で、p95 の上限は未設定なので `infer_p95` は `null`。
    pub fn package_capacity_limit_from_definition_is_limit_exceeded() {
        let env = limits_env("capdef", r#"{"max_package_bytes":1}"#);
        assert_eq!(
            env.fails(&PACKAGE, 20, "limit_exceeded"),
            format!(
                "{LIMIT_HEAD},{},\"infer_p95\":null}}\n",
                capacity_json(&env, C1_DIR, Some(1), true)
            )
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
    }

    /// REQ-15・#338: 範囲外・未知の欄・空・`null` を持つ `limits` は `register` が `invalid_input` で拒否する。
    pub fn register_rejects_invalid_limits() {
        let cases = [
            (
                r#"{"max_infer_p95_us":0}"#,
                "definition field limits.max_infer_p95_us has an unsupported value",
            ),
            (
                r#"{"max_infer_p95_us":3600000001}"#,
                "definition field limits.max_infer_p95_us has an unsupported value",
            ),
            (
                r#"{"max_package_bytes":0}"#,
                "definition field limits.max_package_bytes has an unsupported value",
            ),
            (
                r#"{"max_infer_p95_us":1,"x":1}"#,
                "definition field limits has an unknown key",
            ),
            ("{}", "definition field limits has an unsupported value"),
            (
                "null",
                "definition field limits has wrong type: expected object, found null",
            ),
            (
                r#"{"max_infer_p95_us":null}"#,
                "definition field limits.max_infer_p95_us has wrong type: expected unsigned integer (u64), found null",
            ),
        ];
        for (i, (limits, message)) in cases.iter().enumerate() {
            let env = Env::new(&format!("limbad{i}"), false);
            std::fs::write(
                env.work.join("def").join("definition.json"),
                limits_definition_text(limits),
            )
            .expect("definition");
            assert_eq!(
                env.fails(
                    &["register", "--definition", DEF, "--project-dir", "proj"],
                    64,
                    "invalid_input"
                ),
                format!("{{\"code\":\"invalid_input\",\"message\":\"{message}\"}}\n")
            );
        }
    }

    /// REQ-27・#338: `evaluate` の後に `limits` を書き換えると、評価記録の定義ハッシュが一致せず
    /// `package` は `invalid_input` で止まり、`package/`・ステージングを作らない。
    pub fn package_rejects_limits_changed_after_evaluate() {
        let predicted = predicted_evaluation_labels();
        let env = acceptance_env(
            "limchange",
            &limits_definition_text(r#"{"max_infer_p95_us":3600000000}"#),
            &predicted,
        );
        env.ok(&EVALUATE_1);
        let definition = env.project_file("definition.json");
        let mut perm = std::fs::metadata(&definition).expect("meta").permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0o600);
        std::fs::set_permissions(&definition, perm).expect("chmod");
        std::fs::write(
            &definition,
            limits_definition_text(r#"{"max_infer_p95_us":3500000000}"#),
        )
        .expect("rewrite definition");
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"evaluation record does not match the package\"}\n"
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
    }

    /// REQ-15・#328: 範囲外の基準・未知の欄・`null` を持つ定義は `register` が `invalid_input` で拒否する。
    pub fn register_rejects_invalid_acceptance() {
        let cases = [
            (
                bp_definition_text(10_001),
                "definition field acceptance.min_accuracy_bp has an unsupported value",
            ),
            (
                acceptance_definition_text(r#"{"min_accuracy_bp":1,"x":1}"#),
                "definition field acceptance has an unknown key",
            ),
            (
                acceptance_definition_text("null"),
                "definition field acceptance has wrong type: expected object, found null",
            ),
            (
                acceptance_definition_text("{}"),
                "definition field acceptance.min_accuracy_bp is missing",
            ),
        ];
        for (i, (definition, message)) in cases.iter().enumerate() {
            let env = Env::new(&format!("accbad{i}"), false);
            std::fs::write(env.work.join("def").join("definition.json"), definition)
                .expect("definition");
            assert_eq!(
                env.fails(
                    &["register", "--definition", DEF, "--project-dir", "proj"],
                    64,
                    "invalid_input"
                ),
                format!("{{\"code\":\"invalid_input\",\"message\":\"{message}\"}}\n")
            );
        }
    }

    /// 下限基準比較 `baseline_comparison` を足した定義 JSON（#339）。
    fn baseline_definition_text(extra: &str) -> String {
        definition_text().replacen(
            r#""io":{"input":"bytes"}"#,
            &format!(r#""io":{{"input":"bytes"}},"baseline_comparison":{extra}"#),
            1,
        )
    }

    /// 必要件数が 7 になる仮定（`9500/0/8000`。12 件で足りる）。
    const BASELINE_ASSUMPTION_REQUIRED_7: &str =
        r#"{"assumed_p_b_bp":9500,"assumed_p_c_bp":0,"power_bp":8000}"#;
    /// 必要件数が 168 になる仮定（α=0.05 の `1500/500/8000`。12 件では足りない）。
    const BASELINE_ASSUMPTION_REQUIRED_168: &str =
        r#"{"assumed_p_b_bp":1500,"assumed_p_c_bp":500,"power_bp":8000}"#;

    /// `train_jsonl` に `majority` のレコードを 20 件足した学習データ（その多数派を `majority` にする）。
    fn train_jsonl_with_majority(majority: &str) -> String {
        let mut out = train_jsonl();
        for i in 0..20 {
            out.push_str(&format!(
                r#"{{"id":"{majority}-x{i}","input":"{majority} extra {i}","output":{{"intent":"{majority}"}},"group_id":"g-{majority}-x{i}"}}"#
            ));
            out.push('\n');
        }
        out
    }

    /// `acceptance_env` と同じ進め方で、学習データも差し替える（`register → … → select` まで）。
    fn baseline_env(case: &str, definition: &str, train: &str, golds: &[String]) -> Env {
        let env = baseline_env_trained(case, definition, train, golds);
        env.ok(&SELECT);
        env
    }

    /// [`baseline_env`] の `select` の手前（`register → … → train 1`）まで進める（#481）。
    fn baseline_env_trained(case: &str, definition: &str, train: &str, golds: &[String]) -> Env {
        let env = Env::new(case, false);
        std::fs::write(env.work.join("def").join("train.jsonl"), train).expect("train");
        std::fs::write(env.work.join("def").join("definition.json"), definition)
            .expect("definition");
        let mut jsonl = String::new();
        for ((id, input), gold) in evaluation_inputs().iter().zip(golds) {
            jsonl.push_str(&format!(
                r#"{{"id":"{id}","input":"{input}","output":{{"intent":"{gold}"}},"group_id":"g-{id}"}}"#
            ));
            jsonl.push('\n');
        }
        std::fs::write(env.work.join("def").join("evaluation.jsonl"), jsonl).expect("evaluation");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "1"]);
        env
    }

    /// 予測の中で最も少ないラベル（同数は宣言順で先）とその件数。
    fn least_predicted(predicted: &[String]) -> (&'static str, usize) {
        LABELS
            .iter()
            .map(|l| (*l, predicted.iter().filter(|p| p == l).count()))
            .min_by_key(|(_, n)| *n)
            .expect("labels")
    }

    /// 評価記録の `baseline_comparison` の期待する JSON 断片。
    fn baseline_fragment(
        majority: &str,
        baseline_correct: usize,
        (b, c): (usize, usize),
        required_n: u64,
        verdict: &str,
    ) -> String {
        format!(
            "\"baseline_comparison\":{{\"majority_label\":\"{majority}\",\"baseline_correct\":{baseline_correct},\"b\":{b},\"c\":{c},\"required_n\":{required_n},\"verdict\":\"{verdict}\"}}"
        )
    }

    fn evaluation_record_path(env: &Env) -> PathBuf {
        env.project_file("candidates/1/evaluation_record.json")
    }

    fn evaluation_record(env: &Env) -> String {
        std::fs::read_to_string(evaluation_record_path(env)).expect("record")
    }

    /// REQ-25・REQ-27・#339: 下限基準比較の 3 つの判定（有意に上回る・有意差なし・判定不能）が
    /// 評価記録に残り、`evaluate` の出力 JSON は比較なしの場合と同一。`baseline_comparison` だけの定義の
    /// `package` は `verdict` に関わらず `judgment:null`・exit 0（#344）。
    /// majority は「予測に最も少ないラベル」にして、`b`・`c` を予測から具体値で決める。
    /// 証拠の種別: テストハーネス（偽ワーカー・固定 fixture ONNX・合成データ）。
    pub fn evaluate_records_baseline_comparison_three_verdicts() {
        let predicted = predicted_evaluation_labels();
        let (majority, in_predicted) = least_predicted(&predicted);
        let train = train_jsonl_with_majority(majority);
        let not_majority = 12 - in_predicted;
        assert!(not_majority >= 6, "{predicted:?}");

        // 有意に上回る: gold = 予測 → b = 多数派以外の行、c = 0、基準の正解は多数派の行。
        let env = baseline_env(
            "bcsig",
            &baseline_definition_text(BASELINE_ASSUMPTION_REQUIRED_7),
            &train,
            &predicted,
        );
        let stdout = env.ok(&EVALUATE_1);
        assert!(!stdout.contains("baseline"), "{stdout}");
        let record = evaluation_record(&env);
        assert!(
            record.contains(&baseline_fragment(
                majority,
                in_predicted,
                (not_majority, 0),
                7,
                "significantly_better"
            )),
            "{record}"
        );
        // 比較の無い定義・同じ評価データの出力と、キーも値も同一（出力は変えない）。
        let plain = baseline_env("bcplain", &definition_text(), &train, &predicted);
        assert_eq!(plain.ok(&EVALUATE_1), stdout);
        assert!(!evaluation_record(&plain).contains("baseline_comparison"));
        // 下限基準だけの定義は合否を出さない（`judgment:null`・exit 0。#344）。
        assert_eq!(env.ok(&PACKAGE), package_line(&env, C3_DIR, NULL_HEAD));

        // 有意差なし: gold = 多数派 → b = 0、c = 多数派以外の予測の行。
        let golds: Vec<String> = vec![majority.to_string(); 12];
        let env = baseline_env(
            "bcnot",
            &baseline_definition_text(BASELINE_ASSUMPTION_REQUIRED_7),
            &train,
            &golds,
        );
        env.ok(&EVALUATE_1);
        let record = evaluation_record(&env);
        assert!(
            record.contains(&baseline_fragment(
                majority,
                12,
                (0, not_majority),
                7,
                "not_significantly_better"
            )),
            "{record}"
        );
        // `baseline_comparison` だけの定義は verdict を合否に使わない（#344）。
        assert_eq!(env.ok(&PACKAGE), package_line(&env, C3_DIR, NULL_HEAD));

        // 判定不能: 必要件数 168 > 12 件。gold = 予測で p 値だけなら有意でも、合格扱いにしない。
        let env = baseline_env(
            "bcundet",
            &baseline_definition_text(BASELINE_ASSUMPTION_REQUIRED_168),
            &train,
            &predicted,
        );
        env.ok(&EVALUATE_1);
        let record = evaluation_record(&env);
        assert!(
            record.contains(&baseline_fragment(
                majority,
                in_predicted,
                (not_majority, 0),
                168,
                "undeterminable"
            )),
            "{record}"
        );
        // 判定不能でも `baseline_comparison` だけの定義は合否を出さない（#344）。
        assert_eq!(env.ok(&PACKAGE), package_line(&env, C3_DIR, NULL_HEAD));
    }

    /// 比較欄と `acceptance` を併記した定義 JSON（#344）。
    fn acceptance_and_baseline_definition_text(bp: u32, extra: &str) -> String {
        bp_definition_text(bp).replacen(
            r#""io":{"input":"bytes"}"#,
            &format!(r#""io":{{"input":"bytes"}},"baseline_comparison":{extra}"#),
            1,
        )
    }

    /// REQ-24・REQ-25・REQ-33・#344: `acceptance` と `baseline_comparison` を併記しても、`package` の合否は
    /// 正解率だけで決まる。`verdict` が有意差なし・判定不能でも、正解率が pass なら exit 0。
    /// 証拠の種別: テストハーネス（偽ワーカー・固定 fixture ONNX・合成データ）。
    pub fn package_judges_by_accuracy_only_when_baseline_comparison_coexists() {
        let predicted = predicted_evaluation_labels();
        let (majority, in_predicted) = least_predicted(&predicted);
        let not_majority = 12 - in_predicted;
        let train = train_jsonl_with_majority(majority);

        // 有意差なし（gold = 多数派）。正解率の基準は 0 なので pass。
        let golds: Vec<String> = vec![majority.to_string(); 12];
        let env = baseline_env(
            "bcnotacc",
            &acceptance_and_baseline_definition_text(0, BASELINE_ASSUMPTION_REQUIRED_7),
            &train,
            &golds,
        );
        env.ok(&EVALUATE_1);
        let record = evaluation_record(&env);
        assert!(
            record.contains(&baseline_fragment(
                majority,
                12,
                (0, not_majority),
                7,
                "not_significantly_better"
            )),
            "{record}"
        );
        assert_eq!(env.ok(&PACKAGE), package_line(&env, C3_DIR, PASS_HEAD));
        assert!(env.project_file("package/artifact.json").exists());

        // 判定不能（必要件数 168 > 12 件）。12/12 の Wilson 下限は 7500 bp 以上なので pass。
        let env = baseline_env(
            "bcundetacc",
            &acceptance_and_baseline_definition_text(7500, BASELINE_ASSUMPTION_REQUIRED_168),
            &train,
            &predicted,
        );
        env.ok(&EVALUATE_1);
        let record = evaluation_record(&env);
        assert!(
            record.contains(&baseline_fragment(
                majority,
                in_predicted,
                (not_majority, 0),
                168,
                "undeterminable"
            )),
            "{record}"
        );
        assert_eq!(env.ok(&PACKAGE), package_line(&env, C3_DIR, PASS_HEAD));
        assert!(env.project_file("package/artifact.json").exists());
    }

    /// REQ-27・#339: majority は train 分割のラベルだけから作る。train の多数派が `gamma`、評価データの
    /// 多数派が `alpha` の組で、記録の `majority_label` は `gamma`（評価データから作らない）。
    pub fn evaluate_majority_comes_from_train_not_evaluation() {
        let golds: Vec<String> = vec!["alpha".to_string(); 12];
        let env = baseline_env(
            "bcmajtrain",
            &baseline_definition_text(BASELINE_ASSUMPTION_REQUIRED_7),
            &train_jsonl_with_majority("gamma"),
            &golds,
        );
        env.ok(&EVALUATE_1);
        let record = evaluation_record(&env);
        assert!(
            record.contains("\"majority_label\":\"gamma\""),
            "majority must come from train: {record}"
        );
    }

    /// REQ-25・#339: `baseline_comparison` の無い定義では比較せず、評価記録にも欄が現れない
    /// （出力 JSON は従来どおり）。
    pub fn evaluate_without_baseline_comparison_keeps_record_and_output() {
        let env = eval_trained("bcnone");
        env.ok(&SELECT);
        let stdout = env.ok(&EVALUATE_1);
        assert!(!stdout.contains("baseline"), "{stdout}");
        let record = evaluation_record(&env);
        assert!(!record.contains("baseline_comparison"), "{record}");
        // 比較欄は無く、5 区分（#480）・校正（#477）の後に予測ファイルの sha256 束縛（#445）が続く。
        assert!(
            record.contains("\"abstain\":0,\"error\":0},\"calibration\":{\"temperature\":"),
            "{record}"
        );
        assert!(record.contains(",\"predictions_sha256\":\""), "{record}");
        env.ok(&PACKAGE);
    }

    /// REQ-27・#339: `package` は評価記録の比較欄の改変（`majority_label`・`b`・`c`・`verdict`・
    /// `required_n`・`baseline_correct`・欄の削除・欄の追加）を検出して止め、`package/`・
    /// `package.staging` を作らない。元に戻すと成功する。
    pub fn package_rejects_tampered_baseline_comparison() {
        let predicted = predicted_evaluation_labels();
        let (majority, in_predicted) = least_predicted(&predicted);
        let not_majority = 12 - in_predicted;
        let train = train_jsonl_with_majority(majority);
        let env = baseline_env(
            "bctamper",
            &baseline_definition_text(BASELINE_ASSUMPTION_REQUIRED_7),
            &train,
            &predicted,
        );
        env.ok(&EVALUATE_1);
        let record_path = evaluation_record_path(&env);
        let original = evaluation_record(&env);
        let fragment = baseline_fragment(
            majority,
            in_predicted,
            (not_majority, 0),
            7,
            "significantly_better",
        );
        assert!(original.contains(&fragment), "{original}");
        let other = LABELS.iter().find(|l| **l != majority).expect("other");
        let mismatch = "{\"code\":\"invalid_input\",\"message\":\"evaluation record does not match the package\"}\n";
        let b_plus_one = fragment.replacen(
            &format!("\"b\":{not_majority},"),
            &format!("\"b\":{},", not_majority + 1),
            1,
        );
        let tampered_fragments = [
            fragment.replacen(
                &format!("\"majority_label\":\"{majority}\""),
                &format!("\"majority_label\":\"{other}\""),
                1,
            ),
            b_plus_one.clone(),
            fragment.replacen("\"c\":0,", "\"c\":1,", 1),
            // b・c を同じ量だけずらす（件数は整合するが判定が食い違う）。
            b_plus_one.replacen("\"c\":0,", "\"c\":1,", 1),
            fragment.replacen("significantly_better", "not_significantly_better", 1),
            fragment.replacen("\"required_n\":7", "\"required_n\":6", 1),
            fragment.replacen(
                &format!("\"baseline_correct\":{in_predicted},"),
                &format!("\"baseline_correct\":{},", in_predicted + 1),
                1,
            ),
        ];
        for (i, tampered_fragment) in tampered_fragments.iter().enumerate() {
            assert_ne!(tampered_fragment, &fragment, "mutation {i}");
            std::fs::write(
                &record_path,
                original.replacen(&fragment, tampered_fragment, 1),
            )
            .expect("tamper");
            assert_eq!(
                env.fails(&PACKAGE, 64, "invalid_input"),
                mismatch,
                "mutation {i}"
            );
            assert!(!env.project_file("package").exists(), "mutation {i}");
            assert!(
                !env.project_file("package.staging").exists(),
                "mutation {i}"
            );
        }
        // 欄の削除（定義には欄がある）。
        std::fs::write(
            &record_path,
            original.replacen(&format!(",{fragment}"), "", 1),
        )
        .expect("tamper");
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            mismatch,
            "deleted"
        );
        assert!(!env.project_file("package").exists());
        std::fs::write(&record_path, &original).expect("restore");
        // 下限基準だけの定義は合否を出さない（`judgment:null`。#344）。
        assert_eq!(env.ok(&PACKAGE), package_line(&env, C3_DIR, NULL_HEAD));

        // 欄の追加（定義には欄が無い）。
        let env = baseline_env("bcadd", &definition_text(), &train, &predicted);
        env.ok(&EVALUATE_1);
        let record_path = evaluation_record_path(&env);
        let original = evaluation_record(&env);
        let added =
            original.trim_end().trim_end_matches('}').to_string() + &format!(",{fragment}}}\n");
        std::fs::write(&record_path, added).expect("tamper");
        assert_eq!(env.fails(&PACKAGE, 64, "invalid_input"), mismatch, "added");
        assert!(!env.project_file("package").exists());
        std::fs::write(&record_path, original).expect("restore");
        env.ok(&PACKAGE);
    }

    /// REQ-25・#339: 不正な `baseline_comparison`（範囲外・未知キー・`null`・欠落・`p_b <= p_c`・
    /// 和が 10000 超）は `register` が固定 message の `invalid_input` で拒否する。
    pub fn register_rejects_invalid_baseline_comparison() {
        let cases = [
            (
                r#"{"assumed_p_b_bp":10001,"assumed_p_c_bp":0,"power_bp":8000}"#,
                "definition field baseline_comparison.assumed_p_b_bp has an unsupported value",
            ),
            (
                r#"{"assumed_p_b_bp":1500,"assumed_p_c_bp":500,"power_bp":10000}"#,
                "definition field baseline_comparison.power_bp has an unsupported value",
            ),
            (
                r#"{"assumed_p_b_bp":500,"assumed_p_c_bp":500,"power_bp":8000}"#,
                "definition field baseline_comparison has an unsupported value",
            ),
            (
                r#"{"assumed_p_b_bp":5001,"assumed_p_c_bp":5000,"power_bp":8000}"#,
                "definition field baseline_comparison has an unsupported value",
            ),
            (
                r#"{"assumed_p_b_bp":1500,"assumed_p_c_bp":500,"power_bp":8000,"alpha":5}"#,
                "definition field baseline_comparison has an unknown key",
            ),
            (
                "null",
                "definition field baseline_comparison has wrong type: expected object, found null",
            ),
            (
                "{}",
                "definition field baseline_comparison.assumed_p_b_bp is missing",
            ),
        ];
        for (i, (extra, message)) in cases.iter().enumerate() {
            let env = Env::new(&format!("bcbad{i}"), false);
            std::fs::write(
                env.work.join("def").join("definition.json"),
                baseline_definition_text(extra),
            )
            .expect("definition");
            assert_eq!(
                env.fails(
                    &["register", "--definition", DEF, "--project-dir", "proj"],
                    64,
                    "invalid_input"
                ),
                format!("{{\"code\":\"invalid_input\",\"message\":\"{message}\"}}\n")
            );
        }
    }

    /// 評価データなしで `register → inspect → train 0 → train 1 → select` まで進め、`select` の stdout を返す（#481）。
    fn selected_env(case: &str, definition: &str, train: &str) -> (Env, String) {
        let env = Env::new(case, false);
        std::fs::write(env.work.join("def").join("train.jsonl"), train).expect("train");
        std::fs::write(env.work.join("def").join("definition.json"), definition)
            .expect("definition");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "1"]);
        let stdout = env.ok(&SELECT);
        (env, stdout)
    }

    fn selection_record(env: &Env) -> String {
        std::fs::read_to_string(env.project_file("selection_record.json")).expect("selection")
    }

    /// 選ばれる c3 の `select` の stdout（#481）。
    fn select_line(significance: &str) -> String {
        format!(
            "{{\"step\":\"select\",\"status\":\"ok\",\"candidate\":1,\"kind\":\"c3\",\"significance\":{significance}}}\n"
        )
    }

    /// `significance` の期待する JSON（族サイズは既定候補 c1・c3 の 2。#481）。
    fn significance_json(
        majority: &str,
        baseline_correct: u64,
        (b, c): (u64, u64),
        required_n: u64,
        verdict: &str,
    ) -> String {
        format!(
            "{{\"majority_label\":\"{majority}\",\"baseline_correct\":{baseline_correct},\"b\":{b},\"c\":{c},\"required_n\":{required_n},\"family_size\":2,\"verdict\":\"{verdict}\"}}"
        )
    }

    /// `train_jsonl_with_majority("gamma")`（110 件）の `significance`。validation は 11 件で alpha 3・beta 3・gamma 5
    /// （ラベルごとの件数割り当ては `split.json` の per_label で確認。決定的）。c3（常に正解）は b=6・c=0 で生の p=2×0.5^6=0.03125 だが、c1 を含む族サイズ 2 の
    /// Holm 補正で 0.0625 になり有意差なし（族サイズを効かせた既知解）。
    fn gamma_significance(required_n: u64, verdict: &str) -> String {
        significance_json("gamma", 5, (6, 0), required_n, verdict)
    }

    /// REQ-18・REQ-25・REQ-27・TASK-18.3・#481: `select` は定義に `baseline_comparison` があるときだけ、選定候補の
    /// validation での下限基準（train の majority）に対する有意性を Holm 補正（族サイズ = 既定候補 2 件）
    /// つきで stdout と選定記録に残す。判定（有意差なし・判定不能を含む）で選定候補・exit 0 は変わらない。
    /// 欄が無い定義では `significance:null` で、記録にキーは現れない。
    /// 証拠の種別: テストハーネス（偽ワーカー〔c1 は常に alpha・c3 は常に正解〕・固定 fixture ONNX・合成データ）。
    pub fn select_reports_significance_against_baseline() {
        let train = train_jsonl_with_majority("gamma");
        let (plain, stdout) = selected_env("selsigplain", &definition_text(), &train);
        assert_eq!(stdout, select_line("null"));
        let plain_record = selection_record(&plain);
        assert!(!plain_record.contains("significance"), "{plain_record}");

        let (env, stdout) = selected_env(
            "selsig",
            &baseline_definition_text(BASELINE_ASSUMPTION_REQUIRED_7),
            &train,
        );
        let expected = gamma_significance(7, "not_significantly_better");
        assert_eq!(stdout, select_line(&expected));
        // 記録は比較なしの定義の記録の末尾に同じ欄を足しただけ（選定の候補・正解数は変わらない）。
        assert_eq!(
            selection_record(&env),
            plain_record.replacen("}\n", &format!(",\"significance\":{expected}}}\n"), 1)
        );

        // 件数不足（必要件数 168 > 11 件）: 判定不能でも選定候補・exit 0 は変わらない。
        let (_, stdout) = selected_env(
            "selsigundet",
            &baseline_definition_text(BASELINE_ASSUMPTION_REQUIRED_168),
            &train,
        );
        assert_eq!(
            stdout,
            select_line(&gamma_significance(168, "undeterminable"))
        );

        // 有意に上回る: ラベルごとに 30 件を足した 200 件では validation が 20 件（alpha 6・beta 6・gamma 8。
        // `split.json` の per_label で確認）。c3 は b=12・c=0 で生の p=2×0.5^12≈0.00049、Holm 補正後も 0.05 未満。
        let more = train_jsonl()
            .replace("\"id\":\"", "\"id\":\"m-")
            .replace(" sample ", " more ")
            .replace("\"group_id\":\"g-", "\"group_id\":\"m-");
        let (_, stdout) = selected_env(
            "selsigbetter",
            &baseline_definition_text(BASELINE_ASSUMPTION_REQUIRED_7),
            &(train + &more),
        );
        assert_eq!(
            stdout,
            select_line(&significance_json(
                "gamma",
                8,
                (12, 0),
                7,
                "significantly_better"
            ))
        );
    }

    /// REQ-27・#481: `package` は選定をやり直して記録と完全一致を求めるため、選定記録の `significance` の
    /// 改変・削除を `invalid_input`（64）で止め、`package/` を作らない。元に戻すと成功する。
    pub fn package_rejects_tampered_selection_significance() {
        let (env, _) = selected_env(
            "selsigtamper",
            &baseline_definition_text(BASELINE_ASSUMPTION_REQUIRED_7),
            &train_jsonl_with_majority("gamma"),
        );
        let path = env.project_file("selection_record.json");
        let original = selection_record(&env);
        let expected = gamma_significance(7, "not_significantly_better");
        assert!(original.contains(&expected), "{original}");
        let mismatch = "{\"code\":\"invalid_input\",\"message\":\"selection record does not match the candidate\"}\n";
        let tampered = [
            original.replacen(
                "\"verdict\":\"not_significantly_better\"",
                "\"verdict\":\"significantly_better\"",
                1,
            ),
            original.replacen("\"b\":6,", "\"b\":7,", 1),
            original.replacen("\"family_size\":2,", "\"family_size\":1,", 1),
            original.replacen(
                "\"majority_label\":\"gamma\"",
                "\"majority_label\":\"alpha\"",
                1,
            ),
            original.replacen(&format!(",\"significance\":{expected}"), "", 1),
        ];
        for (i, t) in tampered.iter().enumerate() {
            assert_ne!(t, &original, "mutation {i}");
            std::fs::write(&path, t).expect("tamper");
            assert_eq!(
                env.fails(&PACKAGE, 64, "invalid_input"),
                mismatch,
                "mutation {i}"
            );
            assert!(!env.project_file("package").exists(), "mutation {i}");
        }
        std::fs::write(&path, &original).expect("restore");
        assert_eq!(env.ok(&PACKAGE), package_line(&env, C3_DIR, NULL_HEAD));
    }

    /// REQ-25・REQ-27・#339・#481: 定義は有効でも必要件数を算出できない仮定（`2/1/9999`）では、`select` は
    /// 選定記録を作らずに止まり、`evaluate` は最終 test の適用前に `invalid_input` で止まり、評価記録も台帳も
    /// 作らない（適用権を使い切らない）。
    pub fn evaluate_sample_size_failure_does_not_consume_apply_right() {
        let golds: Vec<String> = vec!["alpha".to_string(); 12];
        let env = baseline_env_trained(
            "bcnosize",
            &baseline_definition_text(r#"{"assumed_p_b_bp":2,"assumed_p_c_bp":1,"power_bp":9999}"#),
            &train_jsonl(),
            &golds,
        );
        let no_size = "{\"code\":\"invalid_input\",\"message\":\"baseline comparison sample size cannot be computed\"}\n";
        // `select` も同じ準備（#481）を通すため、選定記録を作らずに止まる（fail-closed）。
        assert_eq!(env.fails(&SELECT, 64, "invalid_input"), no_size);
        assert!(!env.project_file("selection_record.json").exists());
        // 選定記録を手で置いても、`evaluate` は選定の再計算（同じ準備）で適用前に止まる。
        std::fs::write(
            env.project_file("selection_record.json"),
            "{\"candidate_index\":1,\"candidate_id\":\"c3\",\"rule\":\"validation_accuracy_desc_then_candidate_order\",\"validation_correct\":9,\"validation_total\":9}\n",
        )
        .expect("selection record");
        assert_eq!(env.fails(&EVALUATE_1, 64, "invalid_input"), no_size);
        assert!(!evaluation_record_path(&env).exists());
        assert!(!env.project_file("final_test_ledger").exists());
    }
    /// REQ-27: 同じ候補への 2 回目の `evaluate` は固定 message の `invalid_input` で、記録は変わらない。
    /// 記録を消しても、台帳の適用ロックが再適用を拒否する。
    pub fn evaluate_twice_is_rejected() {
        let env = eval_trained("evaltwice");
        env.ok(&SELECT);
        env.ok(&EVALUATE_1);
        let record_path = env.project_file("candidates/1/evaluation_record.json");
        let original = std::fs::read(&record_path).expect("record");
        let expected = "{\"code\":\"invalid_input\",\"message\":\"candidate has already been evaluated on the frozen data\"}\n";
        assert_eq!(env.fails(&EVALUATE_1, 64, "invalid_input"), expected);
        assert_eq!(std::fs::read(&record_path).expect("record"), original);
        // 記録ファイルを消しても、台帳のロックが 2 回目の適用を拒否する（記録の削除で回避できない）。
        std::fs::remove_file(&record_path).expect("remove record");
        assert_eq!(env.fails(&EVALUATE_1, 64, "invalid_input"), expected);
        assert!(!record_path.exists());
    }

    /// REQ-27: 選定後に学習した候補が現れて選定が変わる場合、選定記録と再計算が食い違うため、
    /// `evaluate` は拒否する（最終 test の適用前に選定を確定させる）。
    pub fn evaluate_rejects_selection_record_out_of_date() {
        let env = eval_env_until(
            "evalafter",
            &[&["train", "--project-dir", "proj", "--candidate", "0"]],
        );
        env.ok(&SELECT);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "1"]);
        assert_eq!(
            env.fails(&EVALUATE_0, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"selection record does not match the candidate\"}\n"
        );
        assert!(!env.project_file("final_test_ledger").exists());
        assert!(
            !env.project_file("candidates/0/evaluation_record.json")
                .exists()
        );
    }

    /// REQ-27: 選定記録が別の候補へ書き換えられても、`evaluate` は再計算と不一致で拒否する。
    pub fn evaluate_rejects_rewritten_selection_record() {
        let env = eval_trained("evalrewrite");
        env.ok(&SELECT);
        let record = env.project_file("selection_record.json");
        let original = std::fs::read_to_string(&record).expect("selection record");
        std::fs::write(
            &record,
            original
                .replacen("\"candidate_index\":1", "\"candidate_index\":0", 1)
                .replacen("\"candidate_id\":\"c3\"", "\"candidate_id\":\"c1\"", 1),
        )
        .expect("tamper");
        assert_eq!(
            env.fails(&EVALUATE_0, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"selection record does not match the candidate\"}\n"
        );
        assert!(!env.project_file("final_test_ledger").exists());
    }

    /// REQ-27: 未学習の候補は選定できず（`pending`）評価もできない。`train --smoke` の候補は選定できても
    /// 評価できず、台帳にロックを作らない。
    pub fn evaluate_rejects_untrained_and_smoke_trained_candidates() {
        let env = eval_env_until("evalsmoke", &[]);
        assert_eq!(
            env.fails(&EVALUATE_0, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"candidate selection has not been recorded\"}\n"
        );
        env.ok(&[
            "train",
            "--project-dir",
            "proj",
            "--candidate",
            "0",
            "--smoke",
        ]);
        env.ok(&SELECT);
        assert_eq!(
            env.fails(&EVALUATE_0, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"smoke-trained candidate cannot be evaluated\"}\n"
        );
        assert!(!env.project_file("final_test_ledger").exists());
        assert!(
            !env.project_file("candidates/0/evaluation_record.json")
                .exists()
        );
    }

    /// REQ-27: 選定候補が評価済みでなければ `package` は拒否し、`package/`・ステージングを作らない
    /// （選定されていない候補は評価できないため、評価済みの別候補で代替できない）。
    pub fn package_rejects_when_selected_candidate_not_evaluated() {
        let env = eval_trained("pkgselnoeval");
        // select は validation だけで選ぶため candidate 1（c3）を選ぶ。
        assert_eq!(
            env.ok(&SELECT),
            "{\"step\":\"select\",\"status\":\"ok\",\"candidate\":1,\"kind\":\"c3\",\"significance\":null}\n"
        );
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"evaluation has not been completed\"}\n"
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
    }

    /// REQ-27: 評価完了記録が実体と一致していても、最終 test の台帳に適用完了が無ければ（台帳を消した・
    /// 記録だけを用意した）`package` は拒否し、`package/` を作らない（記録の偽造では公開できない）。
    pub fn package_rejects_record_without_ledger_completion() {
        let env = eval_trained("pkgnoledger");
        env.ok(&SELECT);
        env.ok(&EVALUATE_1);
        std::fs::remove_dir_all(env.project_file("final_test_ledger")).expect("remove ledger");
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"evaluation has not been completed\"}\n"
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
    }

    /// REQ-27: 評価完了記録のハッシュ・候補の値が実体と食い違う、または未知キーを含む場合、
    /// `package` は拒否し `package/` を作らない。元に戻せば成功する。
    pub fn package_rejects_tampered_evaluation_record() {
        let env = eval_trained("pkgtamper");
        env.ok(&SELECT);
        env.ok(&EVALUATE_1);
        let record_path = env.project_file("candidates/1/evaluation_record.json");
        let original = std::fs::read_to_string(&record_path).expect("record");
        let mismatch = "{\"code\":\"invalid_input\",\"message\":\"evaluation record does not match the package\"}\n";
        for key in [
            "onnx_sha256",
            "evaluation_sha256",
            "definition_sha256",
            "artifact_meta_sha256",
        ] {
            let marker = format!("\"{key}\":\"");
            let at = original.find(&marker).expect("key") + marker.len();
            let mut tampered = original.clone();
            let flipped = if original.as_bytes().get(at) == Some(&b'0') {
                "1"
            } else {
                "0"
            };
            tampered.replace_range(at..=at, flipped);
            std::fs::write(&record_path, tampered).expect("tamper");
            assert_eq!(env.fails(&PACKAGE, 64, "invalid_input"), mismatch, "{key}");
            assert!(!env.project_file("package").exists(), "{key}");
            assert!(!env.project_file("package.staging").exists(), "{key}");
        }
        let tampered = original.replacen("\"candidate_id\":\"c3\"", "\"candidate_id\":\"c1\"", 1);
        std::fs::write(&record_path, tampered).expect("tamper");
        assert_eq!(env.fails(&PACKAGE, 64, "invalid_input"), mismatch);
        // 構成 ID・評価件数・正解数の改変（他のハッシュが合っていても公開できない。REQ-27）。
        let config_marker = "\"config_id\":\"";
        let at = original.find(config_marker).expect("config_id") + config_marker.len();
        let mut other_config = original.clone();
        other_config.insert(at, 'x');
        std::fs::write(&record_path, other_config).expect("tamper");
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            mismatch,
            "config_id"
        );
        for key in ["total", "correct"] {
            let marker = format!("\"{key}\":");
            let at = original.find(&marker).expect("key") + marker.len();
            let end = at
                + original[at..]
                    .find(|c: char| !c.is_ascii_digit())
                    .expect("number end");
            let mut bumped = original.clone();
            // 評価件数・正解数を桁違いの値へ（`correct` は `total` を超え、`total` は評価件数と食い違う）。
            bumped.replace_range(at..end, "99999");
            std::fs::write(&record_path, bumped).expect("tamper");
            assert_eq!(env.fails(&PACKAGE, 64, "invalid_input"), mismatch, "{key}");
        }
        // REQ-24・#480: 型と意味の 5 区分の合計が評価件数と食い違う改変も公開できない。
        assert!(
            original.contains("\"type_meaning_quadrant\":"),
            "{original}"
        );
        let marker = "\"type_ok_meaning_ok\":";
        let at = original.find(marker).expect("quadrant") + marker.len();
        let end = at
            + original[at..]
                .find(|c: char| !c.is_ascii_digit())
                .expect("number end");
        let mut bumped = original.clone();
        bumped.replace_range(at..end, "99999");
        std::fs::write(&record_path, bumped).expect("tamper");
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            mismatch,
            "quadrant"
        );
        assert!(!env.project_file("package").exists());
        // REQ-22・#479: 保留の件数があるのに校正だけ消した改変も公開できない。
        let start = original.find(",\"calibration\":{").expect("calibration");
        let end = start + original[start..].find('}').expect("calibration end") + 1;
        let mut dropped = original.clone();
        dropped.replace_range(start..end, "");
        assert!(dropped.contains("\"abstention\":{"), "{dropped}");
        std::fs::write(&record_path, dropped).expect("tamper");
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            mismatch,
            "abstention"
        );
        let unknown = original.trim_end().trim_end_matches('}').to_string() + ",\"extra\":1}\n";
        std::fs::write(&record_path, unknown).expect("tamper");
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"evaluation record is invalid\"}\n"
        );
        assert!(!env.project_file("package").exists());
        std::fs::write(&record_path, original).expect("restore");
        env.ok(&PACKAGE);
    }

    /// REQ-27: 評価データがあるプロジェクトでは、smoke 学習の候補は `--allow-smoke` を付けても
    /// `package` できない（`--allow-smoke` が緩めるのは smoke 候補の拒否だけ。評価完了の確認は緩めない）。
    pub fn package_rejects_smoke_candidate_with_allow_smoke_when_evaluation_data_exists() {
        let env = eval_env_until("smokeevalpkg", &[]);
        env.ok(&[
            "train",
            "--project-dir",
            "proj",
            "--candidate",
            "0",
            "--smoke",
        ]);
        env.ok(&SELECT);
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"smoke-trained candidate cannot be packaged\"}\n"
        );
        assert_eq!(
            env.fails(
                &["package", "--project-dir", "proj", "--allow-smoke"],
                64,
                "invalid_input"
            ),
            "{\"code\":\"invalid_input\",\"message\":\"evaluation has not been completed\"}\n"
        );
        assert!(!env.project_file("package").exists());
        assert!(!env.project_file("package.staging").exists());
    }

    /// 候補 `index` の `result.json` の validation 予測を、すべて正解ラベル（id の先頭語）へ書き換える。
    /// `validation_predictions` の各要素は `{"id":"<label>-<n>","status":"ok","predicted_label":"<x>"}`。
    fn set_validation_predictions(env: &Env, index: usize, correct: bool) {
        let path = env.project_file(&format!("candidates/{index}/result.json"));
        let text = std::fs::read_to_string(&path).expect("result.json");
        let mut out = String::new();
        let mut rest = text.as_str();
        let key = "\"predicted_label\":\"";
        let mut rewritten = 0;
        while let Some(at) = rest.find(key) {
            let (head, tail) = rest.split_at(at + key.len());
            let id_start = head.rfind("\"id\":\"").expect("id before label") + 6;
            let id = &head[id_start..];
            let gold = id.split('-').next().expect("label prefix").to_string();
            let end = tail.find('"').expect("label end");
            let label = if correct { gold } else { "zzz".to_string() };
            out.push_str(head);
            out.push_str(&label);
            rest = &tail[end..];
            rewritten += 1;
        }
        out.push_str(rest);
        assert!(rewritten > 0, "no validation predictions rewritten");
        std::fs::write(&path, out).expect("write result.json");
    }

    /// REQ-27: 最初の `evaluate` で固定した選定と異なる選定（A を評価した後に validation 結果と選定記録を
    /// 書き換えて B を選ぶ）では、B の `evaluate` は台帳が拒否し最終 test へ適用させない。`package` も拒否する。
    pub fn evaluate_and_package_reject_selection_switched_after_first_evaluation() {
        let env = eval_trained("selswitch");
        // 既定の偽ワーカーでは candidate 1（c3）が選ばれる。A = candidate 1 を評価する。
        env.ok(&SELECT);
        env.ok(&EVALUATE_1);
        // validation 結果を書き換えて candidate 0（c1）が選ばれるようにし、選定記録も作り直す。
        set_validation_predictions(&env, 0, true);
        set_validation_predictions(&env, 1, false);
        std::fs::remove_file(env.project_file("selection_record.json")).expect("remove selection");
        assert_eq!(
            env.ok(&SELECT),
            "{\"step\":\"select\",\"status\":\"ok\",\"candidate\":0,\"kind\":\"c1\",\"significance\":null}\n"
        );
        assert_eq!(
            env.fails(&EVALUATE_0, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"selection differs from the one fixed at the first evaluation\"}\n"
        );
        assert!(
            !env.project_file("candidates/0/evaluation_record.json")
                .exists()
        );
        assert_eq!(
            env.fails(&PACKAGE, 64, "invalid_input")
                .matches('\n')
                .count(),
            1
        );
        assert!(!env.project_file("package").exists());
    }

    /// REQ-27: 選定記録の内容（ダイジェスト）が最初の `evaluate` の時点から変わると（同じ候補でも）、
    /// 再評価は台帳が選定の不一致として拒否し、`package` も固定した選定と一致しないため拒否する。
    /// 元に戻せば `package` は成功する。
    pub fn evaluate_and_package_reject_selection_digest_changed_after_first_evaluation() {
        let env = eval_trained("seldigest");
        env.ok(&SELECT);
        env.ok(&EVALUATE_1);
        let selection_path = env.project_file("selection_record.json");
        let original = std::fs::read(&selection_path).expect("selection record");
        // 意味は同じ（同じ候補・同じ値）だが、バイト列（ダイジェスト）が異なる記録。
        let mut altered = original.clone();
        altered.insert(0, b' ');
        std::fs::write(&selection_path, &altered).expect("alter selection");
        let differs = "{\"code\":\"invalid_input\",\"message\":\"selection differs from the one fixed at the first evaluation\"}\n";
        assert_eq!(env.fails(&PACKAGE, 64, "invalid_input"), differs);
        assert!(!env.project_file("package").exists());
        // 記録を消しても、台帳が固定した選定との不一致で拒否する（適用ロックより前の判定）。
        std::fs::remove_file(env.project_file("candidates/1/evaluation_record.json"))
            .expect("remove record");
        assert_eq!(env.fails(&EVALUATE_1, 64, "invalid_input"), differs);
        std::fs::write(&selection_path, &original).expect("restore selection");
    }

    /// 候補 0 の成果物へ `vocab.json` を置き、`recorded` が `Some` なら `artifact.json` にその sha256 を記録する。
    fn place_vocab(env: &Env, bytes: &[u8], recorded: Option<&[u8]>) {
        std::fs::write(env.project_file("candidates/0/model-c1/vocab.json"), bytes).expect("vocab");
        if let Some(hashed) = recorded {
            let meta = env.project_file("candidates/0/model-c1/artifact.json");
            let text = std::fs::read_to_string(&meta).expect("artifact.json");
            let hex = Sha256Digest::of_bytes(hashed).to_hex();
            let patched = text.replacen('{', &format!("{{\"vocab_sha256\":\"{hex}\","), 1);
            std::fs::write(&meta, patched).expect("patch artifact.json");
        }
    }

    /// 配布容量の目安（40MB）を超える、許可形式の語彙ファイル（約 45MB）。
    fn oversized_vocab() -> Vec<u8> {
        let mut out = String::from("{");
        for i in 0..3_000_000u32 {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!("\"t{i}\":{i}"));
        }
        out.push('}');
        out.into_bytes()
    }

    /// REQ-39・REQ-30: 語彙ファイルがあるのに記録ハッシュが無い・記録と不一致の候補は、選定時にも
    /// `invalid_input`（64）で止まり、選定記録を作らない（容量判定より前に完全性を確認する）。
    pub fn select_rejects_vocab_file_without_matching_recorded_hash() {
        let env = inspected("selvocabhash");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        place_vocab(&env, br#"{"a":0}"#, None);
        env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input");
        assert!(!env.project_file("selection_record.json").exists());
        // 記録ハッシュが別内容のもの。
        place_vocab(&env, br#"{"a":0}"#, Some(br#"{"b":1}"#));
        env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input");
        assert!(!env.project_file("selection_record.json").exists());
    }

    /// REQ-30・REQ-39: 容量超過で除外される候補にも整合性の確認が先に適用される。改ざんのない
    /// 超過候補は除外（全件除外で `pending`）になるが、validation 予測を改ざんした超過候補は
    /// 「除外」として扱わず `runtime_error`（70）で止まる。
    pub fn select_validates_candidate_before_capacity_exclusion() {
        let env = inspected("selexclorder");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let vocab = oversized_vocab();
        place_vocab(&env, &vocab, Some(&vocab));
        let out = env.fails(&["select", "--project-dir", "proj"], 12, "pending");
        assert!(out.contains("excluded"), "{out}");

        let result = env.project_file("candidates/0/result.json");
        let text = std::fs::read_to_string(&result).expect("result.json");
        let marker = "\"validation_predictions\":[{\"id\":\"";
        assert!(text.contains(marker), "{text}");
        std::fs::write(
            &result,
            text.replacen(marker, &format!("{marker}tampered-"), 1),
        )
        .expect("tamper");
        let (code, stdout) = env.run(&["select", "--project-dir", "proj"]);
        assert_eq!(code, 70, "{stdout}");
        assert!(stdout.contains("cannot score"), "{stdout}");
        assert!(!env.project_file("selection_record.json").exists());
    }

    /// REQ-30・REQ-39: 容量の目安を超える語彙も同じストリーミング検証を通す。ハッシュだけ合わせた
    /// 45MB の非 JSON は除外にせず `invalid_input`（64）で止まる。形式が正しい超過は除外（`pending`）、
    /// ハッシュ不一致・末尾に余分なデータがある場合も 64。
    pub fn select_oversized_vocab_is_validated_not_just_excluded() {
        let env = inspected("selbigvocab");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let garbage = vec![b'x'; 45_000_000];
        place_vocab(&env, &garbage, Some(&garbage));
        env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input");
        assert!(!env.project_file("selection_record.json").exists());

        let meta = env.project_file("candidates/0/model-c1/artifact.json");
        let vocab_path = env.project_file("candidates/0/model-c1/vocab.json");
        let replace_hash = |old: &[u8], new: &[u8]| {
            let text = std::fs::read_to_string(&meta).expect("artifact.json");
            let (old, new) = (
                Sha256Digest::of_bytes(old).to_hex(),
                Sha256Digest::of_bytes(new).to_hex(),
            );
            assert!(text.contains(&old), "{text}");
            std::fs::write(&meta, text.replace(&old, &new)).expect("patch");
        };
        // 正しい語彙（45MB 超）は除外される。
        let valid = oversized_vocab();
        std::fs::write(&vocab_path, &valid).expect("vocab");
        replace_hash(&garbage, &valid);
        let out = env.fails(&["select", "--project-dir", "proj"], 12, "pending");
        assert!(out.contains("vocab_package_over_guideline"), "{out}");
        // 末尾に余分なデータ。
        let mut trailing = valid.clone();
        trailing.extend_from_slice(b" x");
        std::fs::write(&vocab_path, &trailing).expect("vocab");
        replace_hash(&valid, &trailing);
        env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input");
        // ハッシュ不一致。
        replace_hash(&trailing, b"other");
        env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input");
        assert!(!env.project_file("selection_record.json").exists());
    }

    /// REQ-30・REQ-39: `model-c1/` 配下に置いた実配置の小さな語彙は、select・package・infer の
    /// 3 経路が同じ保持 fd 検証で通り、パッケージへ複写される。
    pub fn vocab_in_artifact_dir_passes_select_package_and_infer() {
        let env = inspected("vocabpipe");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let vocab = br#"{"a":0,"b":1}"#;
        place_vocab(&env, vocab, Some(vocab));
        env.ok(&["select", "--project-dir", "proj"]);
        env.ok(&["package", "--project-dir", "proj"]);
        assert_eq!(
            std::fs::read(env.project_file("package/vocab.json")).expect("packaged vocab"),
            vocab
        );
        env.ok(&[
            "infer",
            "--package",
            "proj/package",
            "--text",
            "alpha sample",
        ]);
    }

    /// REQ-30・REQ-39: 容量超過の候補にも ONNX の完全性確認が先に適用される。ONNX を改ざんした
    /// 超過候補（記録 sha256 と不一致・非 ONNX で記録ハッシュを合わせた場合）は「除外」にならず
    /// `invalid_input`（64）で止まる。
    pub fn select_verifies_onnx_before_capacity_exclusion() {
        let env = inspected("selonnxexcl");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let vocab = oversized_vocab();
        place_vocab(&env, &vocab, Some(&vocab));
        let onnx = env.project_file("candidates/0/model-c1/model.onnx");
        let original = std::fs::read(&onnx).expect("onnx");
        // 1 バイト追記（記録 sha256 と不一致）。
        let mut tampered = original.clone();
        tampered.push(0);
        std::fs::write(&onnx, &tampered).expect("tamper");
        env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input");
        assert!(!env.project_file("selection_record.json").exists());
        // 非 ONNX の内容へ差し替え、artifact.json の記録ハッシュも合わせる（形式の許可リストで拒否）。
        let junk = b"not an onnx model at all".to_vec();
        std::fs::write(&onnx, &junk).expect("junk");
        let meta = env.project_file("candidates/0/model-c1/artifact.json");
        let text = std::fs::read_to_string(&meta).expect("artifact.json");
        let old = Sha256Digest::of_bytes(&original).to_hex();
        let new = Sha256Digest::of_bytes(&junk).to_hex();
        assert!(text.contains(&old), "{text}");
        std::fs::write(&meta, text.replace(&old, &new)).expect("patch");
        env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input");
        assert!(!env.project_file("selection_record.json").exists());
    }

    /// REQ-30・REQ-39: 容量超過の候補にも `package` と同じ `load_backend` の確認が先に適用される。
    /// 形式は ONNX でハッシュも一致するが読み込めないモデルと、出力クラス数が定義の選択肢数と
    /// 食い違うモデル（2 択の定義に 3 クラスの fixture）は、除外にならず `invalid_input`（64）で止まる。
    pub fn select_loads_onnx_before_capacity_exclusion() {
        let env = inspected("selloadexcl");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let vocab = oversized_vocab();
        place_vocab(&env, &vocab, Some(&vocab));
        let onnx = env.project_file("candidates/0/model-c1/model.onnx");
        let original = std::fs::read(&onnx).expect("onnx");
        // ONNX の最小の形（形式判定は通る）だが、モデルとしては読み込めない。
        let broken = vec![0x08, 0x07, 0x3a, 0x05, 0x62, 0x03, 0x0a, 0x01, 0x78];
        std::fs::write(&onnx, &broken).expect("broken");
        let meta = env.project_file("candidates/0/model-c1/artifact.json");
        let text = std::fs::read_to_string(&meta).expect("artifact.json");
        let old = Sha256Digest::of_bytes(&original).to_hex();
        let new = Sha256Digest::of_bytes(&broken).to_hex();
        std::fs::write(&meta, text.replace(&old, &new)).expect("patch");
        assert_eq!(
            env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"model file cannot be loaded\"}\n"
        );
        assert!(!env.project_file("selection_record.json").exists());

        // 2 択の定義（fixture は 3 クラス）。
        let env = Env::new("selclasses", false);
        let two = definition_text().replace(
            r#",{"id":"gamma","display_name":"gamma","description":"dummy"}"#,
            "",
        );
        std::fs::write(env.work.join("def").join("definition.json"), two).expect("definition");
        let data: String = train_jsonl()
            .lines()
            .filter(|l| !l.contains("gamma"))
            .map(|l| format!("{l}\n"))
            .collect();
        std::fs::write(env.work.join("def").join("train.jsonl"), data).expect("data");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let vocab = oversized_vocab();
        place_vocab(&env, &vocab, Some(&vocab));
        assert_eq!(
            env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"model output size does not match definition\"}\n"
        );
        assert!(!env.project_file("selection_record.json").exists());
    }

    /// REQ-30・TASK-30.3: 全候補が容量超過で除外された `select` は `pending`（12）で、内部記録
    /// `selection_exclusions.json` に除外結果（`selection_record.json` の `excluded_candidates` と同じ
    /// 要素の形）を残す（選定記録は作らない）。再実行では置き換わり、選定が成功すると削除される。
    pub fn select_all_excluded_writes_exclusions_record_and_success_removes_it() {
        let env = inspected("selexclrec");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let vocab = oversized_vocab();
        place_vocab(&env, &vocab, Some(&vocab));
        let record = env.project_file("selection_exclusions.json");
        let expected = |stdout: &str| {
            let total: u64 = stdout
                .split("vocab_package_over_guideline (")
                .nth(1)
                .and_then(|t| t.split(' ').next())
                .and_then(|n| n.parse().ok())
                .expect("total bytes in message");
            format!(
                "{{\"excluded_candidates\":[{{\"candidate_index\":0,\"candidate_id\":\"c1\",\"reason\":\"vocab_package_over_guideline\",\"total_bytes\":{total},\"guideline_bytes\":40000000}}]}}\n"
            )
        };
        let out = env.fails(&["select", "--project-dir", "proj"], 12, "pending");
        assert_eq!(
            std::fs::read_to_string(&record).expect("record"),
            expected(&out)
        );
        assert!(!env.project_file("selection_record.json").exists());
        // 再実行でも（既存があっても）同じ内容で置き換わり、一時ファイルは残らない。
        let out = env.fails(&["select", "--project-dir", "proj"], 12, "pending");
        assert_eq!(
            std::fs::read_to_string(&record).expect("record"),
            expected(&out)
        );
        assert!(!env.project_file("selection_exclusions.json.tmp").exists());
        // 小さな正しい語彙へ差し替えると選定に成功し、古い除外結果は消える。
        let small = br#"{"a":0}"#;
        std::fs::write(env.project_file("candidates/0/model-c1/vocab.json"), small).expect("vocab");
        let meta = env.project_file("candidates/0/model-c1/artifact.json");
        let text = std::fs::read_to_string(&meta).expect("artifact.json");
        let (old, new) = (
            Sha256Digest::of_bytes(&vocab).to_hex(),
            Sha256Digest::of_bytes(small).to_hex(),
        );
        std::fs::write(&meta, text.replace(&old, &new)).expect("patch");
        env.ok(&["select", "--project-dir", "proj"]);
        assert!(!record.exists());
        assert!(env.project_file("selection_record.json").is_file());
        // 選定記録が残っていれば、次の select は除外の計算に入らず拒否される（挙動は変えない）。
        assert_eq!(
            env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"selection record already exists\"}\n"
        );
    }

    /// REQ-39: 語彙ファイルの形式不正は、原因が分かる `vocab file is invalid`（64）で報告する。
    pub fn select_reports_invalid_vocab_with_dedicated_message() {
        let env = inspected("selbadvocab");
        env.ok(&["train", "--project-dir", "proj", "--candidate", "0"]);
        let bad = br#"{"a":0} x"#;
        place_vocab(&env, bad, Some(bad));
        assert_eq!(
            env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"vocab file is invalid\"}\n"
        );
    }

    /// 偽ワーカーが起動する孫プロセス（`_worker` 役）の argv（#484）。
    pub const FAKE_GRANDCHILD_ARG: &str = "--fake-grandchild";

    /// 孫プロセス本体: lifeline（stdin）の EOF＝親（supervisor 役）の終了まで待って終わる（実際の `_worker` の
    /// lifeline と同じく、親が消えたら自ら終了する）。
    pub fn run_fake_grandchild() -> ! {
        let mut sink = Vec::new();
        let _ = std::io::Read::read_to_end(&mut std::io::stdin(), &mut sink);
        std::process::exit(0);
    }
    // ---- qwen2_lora（追加学習）の 7 工程（REQ-41・REQ-33・REQ-39・#628） ----

    /// `fixtures/qwen2_parity` の選択肢（宣言順。採点グラフの選択肢表と同じ順）。
    const QWEN2_LABELS: [&str; 8] = ["red", "tan", "sky", "map", "fox", "owl", "gem", "ink"];
    /// `qwen2_lora` の既定設定（`fixtures/train_contract/kind_defaults.json` と同じ具体値）。
    const QWEN2_CONFIG: [(&str, &str); 9] = [
        ("lora_rank", "8"),
        ("lora_scale", "20.0"),
        ("lora_dropout", "0.0"),
        ("lora_num_layers", "8"),
        ("lr", "0.0001"),
        ("iters", "300"),
        ("batch_size", "4"),
        ("max_seq_length", "512"),
        ("dtype", "\"bfloat16\""),
    ];
    /// cwd（`work/`）配下のベースモデルのディレクトリ。
    const BASE_MODEL_DIR: &str = "bm";
    const SELECT_QWEN2: [&str; 5] = ["select", "--project-dir", "proj", "--kind", "qwen2_lora"];
    const EVALUATE_QWEN2: [&str; 5] = ["evaluate", "--project-dir", "proj", "--candidate", "2"];
    const TRAIN_QWEN2: [&str; 9] = [
        "train",
        "--project-dir",
        "proj",
        "--candidate",
        "2",
        "--kind",
        "qwen2_lora",
        "--base-model-dir",
        BASE_MODEL_DIR,
    ];

    /// 偽の `qwen2_lora` 学習: `fixtures/qwen2_parity` の自己完結パッケージ（採点グラフ・shard・tokenizer）を
    /// 置き、`artifact.json` の `config` を「既定値＋要求の設定」に、`max_bytes` を要求の値に替えて返す。
    /// validation 予測は入力の先頭の語（合成データの正解ラベル）。ベースモデルは読まない（場所と照合は CLI）。
    fn run_fake_qwen2_worker(request: &TrainRequest, out_dir: &str) -> ! {
        let parity = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/qwen2_parity");
        for f in ["model.onnx", "weights-00000.bin", "tokenizer.json"] {
            std::fs::copy(parity.join(f), Path::new(out_dir).join(f)).expect("copy parity file");
        }
        let mut config: BTreeMap<String, String> = QWEN2_CONFIG
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        for (k, v) in request.config() {
            config.insert(k.clone(), v.to_string());
        }
        let config: Vec<String> = config.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
        let text = std::fs::read_to_string(parity.join("artifact.json")).expect("parity artifact");
        let start = text.find("\"config\": {").expect("config");
        let end = start + text[start..].find("\n  },").expect("config end") + "\n  }".len();
        let artifact = format!(
            "{}\"config\": {{{}}}{}",
            &text[..start],
            config.join(","),
            &text[end..]
        )
        .replace(
            "\"max_bytes\": 64",
            &format!("\"max_bytes\": {}", request.max_bytes()),
        )
        .replace('\n', "");
        std::fs::write(Path::new(out_dir).join("artifact.json"), &artifact).expect("artifact");
        let predictions: Vec<String> = request
            .validation_inputs()
            .unwrap_or_default()
            .iter()
            .map(|v| {
                let first = v.input().split(' ').next().unwrap_or("red");
                let label = match eight_labels_winner(request) {
                    Some(w) if w != "qwen2_lora" => "red",
                    _ => first,
                };
                format!(
                    r#"{{"id":"{}","status":"ok","predicted_label":"{label}"}}"#,
                    v.id()
                )
            })
            .collect();
        println!(
            r#"{{"status":"ok","artifact_dir":"{out_dir}","artifact":{artifact},"empty_input_ids":[0],"validation_predictions":[{}]}}"#,
            predictions.join(",")
        );
        std::process::exit(0);
    }

    /// `dir` に最小のベースモデル 3 ファイル（形式検査を通る safetensors・tokenizer JSON と任意の
    /// config.json）を置き、定義の `base_model` の JSON を返す。偽ワーカーは読まない（CLI の照合用）。
    fn write_base_model(dir: &Path) -> String {
        std::fs::create_dir_all(dir).expect("base model dir");
        let header = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend_from_slice(header.as_bytes());
        weights.extend_from_slice(&[0; 4]);
        let files: [(&str, Vec<u8>); 3] = [
            ("config.json", br#"{"model_type":"qwen2"}"#.to_vec()),
            ("model.safetensors", weights),
            (
                "tokenizer.json",
                br#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]}}"#.to_vec(),
            ),
        ];
        let sha: Vec<String> = files
            .iter()
            .map(|(name, bytes)| {
                std::fs::write(dir.join(name), bytes).expect("base model file");
                format!(r#""{name}":"{}""#, Sha256Digest::of_bytes(bytes).to_hex())
            })
            .collect();
        format!(
            r#"{{"name":"tiny-synthetic","sha256":{{{}}},"license":"MIT","origin":"https://example.com/tiny"}}"#,
            sha.join(",")
        )
    }

    /// `qwen2_lora` 用の作業ディレクトリ（8 ラベル・評価データあり・`work/bm/` に合成のベースモデル）を
    /// `register`・`inspect` まで進める。`with_base_model` が偽なら定義に `base_model` を書かない。
    fn qwen2_inspected(case: &str, with_base_model: bool) -> Env {
        let env = Env::new(case, true);
        let base_model = write_base_model(&env.work.join(BASE_MODEL_DIR));
        let options: Vec<String> = QWEN2_LABELS
            .iter()
            .map(|l| format!(r#"{{"id":"{l}","display_name":"{l}","description":"dummy"}}"#))
            .collect();
        let base_model = if with_base_model {
            format!(r#","base_model":{base_model}"#)
        } else {
            String::new()
        };
        std::fs::write(
            env.work.join(DEF),
            format!(
                r#"{{"schema":"fandhe-edge-model-definition/v1","name":"pipeline_e2e_qwen2","version":1,"judgment_type":"single_select","options":[{}],"io":{{"input":"bytes"}}{base_model}}}"#,
                options.join(",")
            ),
        )
        .expect("definition");
        let rows = |prefix: &str, n: usize| {
            let mut out = String::new();
            for i in 0..n {
                for l in QWEN2_LABELS {
                    out.push_str(&format!(
                        r#"{{"id":"{prefix}{l}-{i}","input":"{l} {l}{} {prefix}sample {i}","output":{{"intent":"{l}"}},"group_id":"{prefix}g-{l}-{i}"}}"#,
                        i % 4
                    ));
                    out.push('\n');
                }
            }
            out
        };
        std::fs::write(env.work.join("def/train.jsonl"), rows("", 15)).expect("train");
        std::fs::write(env.work.join("def/evaluation.jsonl"), rows("e-", 2)).expect("evaluation");
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env
    }

    /// REQ-41・REQ-33・REQ-39・#628: `train --kind qwen2_lora --base-model-dir` が CLI から完走し、学習リクエストに
    /// 定義の同一性・来歴と照合済みの場所が入る（偽ワーカー＋parity fixture。証拠種別: テストハーネス）。
    ///
    /// 7 工程すべてが tokenizer 入力表現（`qwen2_lora`）に接続済み（#662）。`select` の選定・`evaluate` の評価記録に
    /// 続き、`package` が shard と tokenizer.json を含む自己完結パッケージを作り、`infer` の予測が
    /// `fixtures/qwen2_parity/cases.json` の学習側の予測と全件一致する（REQ-28・REQ-41）。
    pub fn qwen2_lora_runs_all_seven_stages() {
        let env = qwen2_inspected("qwen2-full", true);
        assert_eq!(
            env.ok(&TRAIN_QWEN2),
            "{\"step\":\"train\",\"status\":\"ok\",\"candidate\":2,\"kind\":\"qwen2_lora\"}\n"
        );
        // 学習リクエストには定義の同一性・来歴と、照合済みの場所（正準化した絶対パス）が入る。
        let request =
            std::fs::read_to_string(env.project_file("candidates/2/request.json")).expect("req");
        let dir = std::fs::canonicalize(env.work.join(BASE_MODEL_DIR)).expect("canonical");
        for part in [
            format!("\"base_model_dir\":\"{}\"", dir.display()),
            "\"base_model_name\":\"tiny-synthetic\"".to_string(),
            "\"base_model_license\":\"MIT\"".to_string(),
            "\"base_model_origin\":\"https://example.com/tiny\"".to_string(),
            "\"base_model_sha256\":{\"config.json\":\"".to_string(),
        ] {
            assert!(request.contains(&part), "{part}: {request}");
        }
        // 保存済みリクエストの照合（`base_model_dir` の例外を含む）を通り、構造検査と容量計測を経て選定される。
        assert_eq!(
            env.ok(&SELECT_QWEN2),
            "{\"step\":\"select\",\"status\":\"ok\",\"candidate\":2,\"kind\":\"qwen2_lora\",\"significance\":null}\n"
        );
        assert!(env.project_file("selection_record.json").is_file());
        // 評価: shard・tokenizer.json を含む自己完結パッケージで校正と凍結 test への適用が通る（REQ-27・REQ-41）。
        let evaluated = env.ok(&EVALUATE_QWEN2);
        assert!(
            evaluated.starts_with("{\"step\":\"evaluate\",\"status\":\"ok\""),
            "{evaluated}"
        );
        assert!(
            env.project_file("candidates/2/evaluation_record.json")
                .is_file()
        );
        // 1 件ごとの予測: 評価データの件数（8 ラベル × 2）ぶん、評価データの順に、行の形（id・status・
        // predicted_label・scores〔選択肢 ID をキーとする〕）で書かれる（REQ-27・REQ-41・#445）。
        let predictions =
            std::fs::read_to_string(env.project_file("candidates/2/evaluation_predictions.jsonl"))
                .expect("predictions");
        let lines: Vec<&str> = predictions.lines().collect();
        let expected_ids: Vec<String> = (0..2)
            .flat_map(|i| QWEN2_LABELS.iter().map(move |l| format!("e-{l}-{i}")))
            .collect();
        assert_eq!(lines.len(), expected_ids.len(), "{predictions}");
        let scores_keys = QWEN2_LABELS
            .iter()
            .map(|l| format!("\"{l}\":"))
            .collect::<Vec<_>>();
        for (line, id) in lines.iter().zip(&expected_ids) {
            let head = format!("{{\"id\":\"{id}\",\"status\":\"ok\",\"predicted_label\":\"");
            assert!(line.starts_with(&head), "{line}");
            let scores = line.split_once("\"scores\":{").expect("scores").1;
            let mut at = 0;
            for key in &scores_keys {
                let found = scores[at..].find(key.as_str()).expect(key);
                at += found + key.len();
            }
            assert!(line.ends_with("}}"), "{line}");
        }
        // 適用権は 1 回限り（REQ-27）。
        assert_eq!(
            env.fails(&EVALUATE_QWEN2, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"candidate has already been evaluated on the frozen data\"}\n"
        );
        // 配布: shard（重み）と tokenizer.json（語彙・特徴量変換）を持つ自己完結パッケージを公開する
        // （容量の 5 区分は据え置きで、shard は weights、tokenizer.json は vocab_or_feature_transform。REQ-30・REQ-41）。
        let packaged = env.ok(&["package", "--project-dir", "proj"]);
        assert!(
            packaged.starts_with("{\"step\":\"package\",\"status\":\"ok\""),
            "{packaged}"
        );
        // weights は ONNX 本体＋ shard 1 件、語彙・特徴量変換は tokenizer.json 1 件。
        let component = |key: &str| {
            let rest = packaged.split(key).nth(1).expect("component");
            rest.split('}').next().expect("component end").to_string()
        };
        assert!(
            component("\"weights\":{").ends_with("\"file_count\":2"),
            "{packaged}"
        );
        assert!(
            component("\"vocab_or_feature_transform\":{").ends_with("\"file_count\":1"),
            "{packaged}"
        );
        for f in [
            "weights-00000.bin",
            "tokenizer.json",
            "model.onnx",
            "artifact.json",
            "definition.json",
        ] {
            assert!(env.project_file(&format!("package/{f}")).is_file(), "{f}");
        }
        // 配布した shard・tokenizer.json は候補の成果物と同じバイト列（複写後の再照合を通っている）。
        let artifact_dir = qwen2_artifact_dir(&env);
        for f in ["weights-00000.bin", "tokenizer.json", "model.onnx"] {
            assert_eq!(
                std::fs::read(artifact_dir.join(f)).expect("source"),
                std::fs::read(env.project_file(&format!("package/{f}"))).expect("package"),
                "{f}"
            );
        }
        // 推論: 学習側（MLX 内推論）の予測ラベルと全件一致する（`--input-file` と単体。REQ-28・REQ-41）。
        let cases = crate::qwen2_cases::load_cases();
        assert_eq!(cases.len(), 120);
        let predicted = |line: &str| {
            let key = "\"predicted_label\":\"";
            let start = line.find(key).expect("label key") + key.len();
            line[start..].split('"').next().expect("label").to_string()
        };
        let jsonl: String = cases
            .iter()
            .enumerate()
            .map(|(i, c)| format!("{{\"id\":\"{i}\",\"input\":\"{}\"}}\n", c.raw_input))
            .collect();
        std::fs::write(env.work.join("cases.jsonl"), jsonl).expect("cases");
        let (code, lines) = env.run(&[
            "infer",
            "--package",
            "proj/package",
            "--input-file",
            "cases.jsonl",
        ]);
        assert_eq!(code, 0, "{lines}");
        assert_eq!(lines.lines().count(), cases.len());
        let mismatched: Vec<&str> = cases
            .iter()
            .zip(lines.lines())
            .filter(|(c, l)| QWEN2_LABELS.get(c.label).copied() != Some(predicted(l).as_str()))
            .map(|(c, _)| c.name.as_str())
            .collect();
        assert!(mismatched.is_empty(), "batch labels differ: {mismatched:?}");
        for (c, batch_line) in cases.iter().zip(lines.lines()).take(8) {
            let text = c.raw_input.replace("\\t", "\t");
            let (code, one) = env.run(&["infer", "--package", "proj/package", "--text", &text]);
            // 評価で校正が同梱されるため、棄権（abstain）の行は exit 12（保留）でも予測ラベルは出る。
            assert!(matches!(code, 0 | 12), "{}: {one}", c.name);
            assert_eq!(
                QWEN2_LABELS.get(c.label).copied(),
                Some(predicted(&one).as_str()),
                "{}",
                c.name
            );
            assert_eq!(predicted(&one), predicted(batch_line), "{}", c.name);
        }
    }

    /// `select` 後の `qwen2_lora` の成果物ディレクトリ（`artifact.json` があるもの）。
    fn qwen2_artifact_dir(env: &Env) -> std::path::PathBuf {
        std::fs::read_dir(env.project_file("candidates/2"))
            .expect("candidate dir")
            .map(|e| e.expect("entry").path())
            .find(|p| p.join("artifact.json").is_file())
            .expect("artifact dir")
    }

    /// REQ-41・REQ-18・#628: `train --all --kind qwen2_lora --base-model-dir` は既定候補の後ろに `qwen2_lora` を
    /// 学習し、`evaluated` として記録する（証拠種別: テストハーネス）。
    pub fn qwen2_lora_train_all_with_base_model_dir() {
        let env = qwen2_inspected("qwen2-all", true);
        let out = env.ok(&[
            "train",
            "--project-dir",
            "proj",
            "--all",
            "--kind",
            "qwen2_lora",
            "--base-model-dir",
            BASE_MODEL_DIR,
        ]);
        assert!(
            out.contains("{\"candidate\":2,\"kind\":\"qwen2_lora\",\"result\":\"evaluated\""),
            "{out}"
        );
        assert!(env.project_file("candidates/2/result.json").is_file());
    }

    /// REQ-41・REQ-39・#628: ベースモデルの場所・定義・実ファイルの不整合は `train` が 64 で止め、候補
    /// ディレクトリを作らず学習ワーカーも起動しない（証拠種別: テストハーネス）。
    pub fn qwen2_lora_train_rejects_bad_base_model_before_side_effects() {
        let env = qwen2_inspected("qwen2-reject", true);
        let outside = env.base.join("outside-bm");
        write_base_model(&outside);
        std::os::unix::fs::symlink(&outside, env.work.join("bm-link")).expect("symlink");
        let with_dir = |dir: &str| -> Vec<String> {
            let mut args: Vec<String> = TRAIN_QWEN2.iter().map(|s| (*s).to_string()).collect();
            if let Some(last) = args.last_mut() {
                *last = dir.to_string();
            }
            args
        };
        let outside_s = outside.to_str().expect("utf8").to_string();
        let cases: Vec<(Vec<String>, &str)> = vec![
            (with_dir(&outside_s), "path rejected: path_escapes_root"),
            (
                with_dir("../outside-bm"),
                "path rejected: path_escapes_root",
            ),
            (with_dir("bm-link"), "path rejected: path_escapes_root"),
            (
                TRAIN_QWEN2[..7].iter().map(|s| (*s).to_string()).collect(),
                "base model directory is required for qwen2_lora",
            ),
            (
                [
                    "train",
                    "--project-dir",
                    "proj",
                    "--candidate",
                    "0",
                    "--base-model-dir",
                    BASE_MODEL_DIR,
                ]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
                "option --base-model-dir requires --kind qwen2_lora",
            ),
        ];
        let check = |args: &[String], message: &str| {
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            assert_eq!(
                env.fails(&args, 64, "invalid_input"),
                format!("{{\"code\":\"invalid_input\",\"message\":\"{message}\"}}\n")
            );
            assert!(!env.project_file("candidates/2").exists(), "{message}");
            assert!(!env.project_file("candidates/0").exists(), "{message}");
        };
        for (args, message) in &cases {
            check(args, message);
        }
        let own: Vec<String> = TRAIN_QWEN2.iter().map(|s| (*s).to_string()).collect();
        // 1 バイトの改変（形式は保つ）と欠落。
        let tok = env.work.join(BASE_MODEL_DIR).join("tokenizer.json");
        let original = std::fs::read(&tok).expect("tokenizer");
        let mut changed = original.clone();
        changed.insert(changed.len() - 1, b' ');
        std::fs::write(&tok, &changed).expect("write");
        check(&own, "base model file sha256 mismatch");
        std::fs::write(&tok, &original).expect("restore");
        let weights = env.work.join(BASE_MODEL_DIR).join("model.safetensors");
        std::fs::rename(&weights, env.work.join("moved.safetensors")).expect("move");
        check(&own, "base model file rejected: path_unresolvable");

        // 定義に `base_model` が無い。
        let env = qwen2_inspected("qwen2-nodecl", false);
        let args: Vec<&str> = TRAIN_QWEN2.to_vec();
        assert_eq!(
            env.fails(&args, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"base model is not declared in the definition\"}\n"
        );
        assert!(!env.project_file("candidates/2").exists());
    }

    /// REQ-41・REQ-27・#628・#662: 後工程は学習リクエストの同一性（`base_model_sha256` 等）を定義から組んで厳密に
    /// 照合し、場所（`base_model_dir`）だけは保存値を写して比べる（証拠種別: テストハーネス）。
    pub fn qwen2_lora_select_matches_identity_but_not_location() {
        let env = qwen2_inspected("qwen2-select", true);
        env.ok(&TRAIN_QWEN2);
        let files = ["candidates/2/request.json", "candidates/2/result.json"];
        let originals: Vec<String> = files
            .iter()
            .map(|f| std::fs::read_to_string(env.project_file(f)).expect("read"))
            .collect();
        let rewrite = |from: &str, to: &str| {
            for (f, text) in files.iter().zip(&originals) {
                assert!(text.contains(from), "{f}");
                let path = env.project_file(f);
                let mut perms = std::fs::metadata(&path).expect("meta").permissions();
                #[allow(clippy::permissions_set_readonly_false)]
                perms.set_readonly(false);
                std::fs::set_permissions(&path, perms).expect("perms");
                std::fs::write(&path, text.replace(from, to)).expect("write");
            }
        };
        let select = SELECT_QWEN2;
        // 同一性の改変（名前）は request と結果の両方を揃えても拒否する。
        rewrite(
            "\"base_model_name\":\"tiny-synthetic\"",
            "\"base_model_name\":\"other\"",
        );
        assert_eq!(
            env.fails(&select, 64, "invalid_input"),
            "{\"code\":\"invalid_input\",\"message\":\"train request does not match the candidate\"}\n"
        );
        // 場所だけの違い（プロジェクトを別の機械で読む等）は照合を通る。
        let dir = std::fs::canonicalize(env.work.join(BASE_MODEL_DIR)).expect("canonical");
        rewrite(
            &format!("\"base_model_dir\":\"{}\"", dir.display()),
            "\"base_model_dir\":\"/elsewhere/bm\"",
        );
        // 照合を通って選定される（同一性の改変とは別の結果になることが、場所の違いが照合を通った証拠になる。
        // `select` は tokenizer 表現に接続済み。#662-a）。
        assert_eq!(
            env.ok(&select),
            "{\"step\":\"select\",\"status\":\"ok\",\"candidate\":2,\"kind\":\"qwen2_lora\",\"significance\":null}\n"
        );
    }

    /// `qwen2_lora` を `train`・`select` まで進める（偽ワーカー）。成果物のディレクトリ名を返す。
    fn qwen2_selected(case: &str) -> (Env, std::path::PathBuf) {
        let env = qwen2_inspected(case, true);
        env.ok(&TRAIN_QWEN2);
        env.ok(&SELECT_QWEN2);
        let artifact = qwen2_artifact_dir(&env);
        (env, artifact)
    }

    /// 読み取り専用の成果物ファイルを `bytes` で置き換える（テストによる改変の模擬）。
    fn overwrite(path: &Path, bytes: &[u8]) {
        let _ = std::fs::remove_file(path);
        std::fs::write(path, bytes).expect("overwrite");
    }

    /// REQ-27・REQ-39・REQ-41・#662: `select` 後に成果物を改変・差し替えた `qwen2_lora` は `evaluate` が適用権を
    /// 使う前に 64 で止める（評価記録も予測も作らない）。shard の 1 バイト改変・`artifact.json` の shard sha256 の
    /// 改変はランタイムの読み込み時照合、tokenizer.json の改変は記録 sha256 との照合、shard の symlink 化は
    /// 経路の閉じ込めで拒否される（証拠種別: テストハーネス）。
    pub fn qwen2_lora_evaluate_rejects_tampered_members() {
        let stopped = |env: &Env, message: Option<&str>| {
            let out = env.fails(&EVALUATE_QWEN2, 64, "invalid_input");
            if let Some(message) = message {
                assert_eq!(
                    out,
                    format!("{{\"code\":\"invalid_input\",\"message\":\"{message}\"}}\n")
                );
            }
            assert!(
                !env.project_file("candidates/2/evaluation_record.json")
                    .exists()
            );
            assert!(
                !env.project_file("candidates/2/evaluation_predictions.jsonl")
                    .exists()
            );
        };
        // (a) shard の 1 バイト改変。
        let (env, dir) = qwen2_selected("qwen2-tamper-shard");
        let mut shard = std::fs::read(dir.join("weights-00000.bin")).expect("shard");
        shard[0] ^= 1;
        overwrite(&dir.join("weights-00000.bin"), &shard);
        stopped(&env, Some("model file cannot be loaded"));
        // (b) tokenizer.json の改変（`artifact.json` の記録 sha256 と不一致）。
        let (env, dir) = qwen2_selected("qwen2-tamper-tokenizer");
        let mut tokenizer = std::fs::read(dir.join("tokenizer.json")).expect("tokenizer");
        tokenizer.push(b' ');
        overwrite(&dir.join("tokenizer.json"), &tokenizer);
        stopped(
            &env,
            Some("package tokenizer does not match its recorded hash"),
        );
        // (c) `artifact.json` の shard sha256 の改変（メタデータの改変は選定後に検出される）。
        let (env, dir) = qwen2_selected("qwen2-tamper-meta");
        let meta = std::fs::read_to_string(dir.join("artifact.json")).expect("meta");
        let shard_sha =
            Sha256Digest::of_bytes(&std::fs::read(dir.join("weights-00000.bin")).expect("shard"))
                .to_hex();
        assert!(meta.contains(&shard_sha), "shard sha256 is recorded");
        overwrite(
            &dir.join("artifact.json"),
            meta.replace(&shard_sha, &"0".repeat(64)).as_bytes(),
        );
        stopped(&env, Some("model file cannot be loaded"));
        // (d) shard の symlink 化（プロジェクトの外を指す）は経路の閉じ込めで拒否する。
        let (env, dir) = qwen2_selected("qwen2-symlink-shard");
        let outside = env.base.join("outside.bin");
        std::fs::write(&outside, b"outside").expect("outside");
        std::fs::remove_file(dir.join("weights-00000.bin")).expect("remove shard");
        std::os::unix::fs::symlink(&outside, dir.join("weights-00000.bin")).expect("symlink");
        stopped(&env, Some("path rejected: path_escapes_root"));
        // (e) shard の欠落。
        let (env, dir) = qwen2_selected("qwen2-missing-shard");
        std::fs::remove_file(dir.join("weights-00000.bin")).expect("remove shard");
        stopped(&env, Some("path rejected: path_unresolvable"));
    }

    /// `qwen2_lora` を `train`・`select`・`evaluate` まで進める（偽ワーカー）。成果物のディレクトリを返す。
    fn qwen2_evaluated(case: &str) -> (Env, std::path::PathBuf) {
        let (env, dir) = qwen2_selected(case);
        env.ok(&EVALUATE_QWEN2);
        (env, dir)
    }

    /// REQ-27・REQ-39・REQ-41・#662: `evaluate` の後に成果物を改変した `qwen2_lora` は `package` が 64 で止め、
    /// `package/`・ステージング・版管理台帳を作らない。shard の 1 バイト改変・`artifact.json` の shard sha256 の改変・
    /// tokenizer.json の改変・shard の欠落が対象（証拠種別: テストハーネス）。
    pub fn qwen2_lora_package_rejects_tampered_members() {
        let stopped = |env: &Env, message: &str| {
            let out = env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input");
            assert_eq!(
                out,
                format!("{{\"code\":\"invalid_input\",\"message\":\"{message}\"}}\n")
            );
            for f in ["package", "package.staging", "version_ledger.json"] {
                assert!(!env.project_file(f).exists(), "{f}");
            }
        };
        // (a) shard の 1 バイト改変（ランタイムの読み込み時照合）。
        let (env, dir) = qwen2_evaluated("qwen2-pkg-shard");
        let mut shard = std::fs::read(dir.join("weights-00000.bin")).expect("shard");
        shard[0] ^= 1;
        overwrite(&dir.join("weights-00000.bin"), &shard);
        stopped(&env, "model file cannot be loaded");
        // (b) `artifact.json` の shard sha256 の改変。
        let (env, dir) = qwen2_evaluated("qwen2-pkg-meta");
        let meta = std::fs::read_to_string(dir.join("artifact.json")).expect("meta");
        let shard_sha =
            Sha256Digest::of_bytes(&std::fs::read(dir.join("weights-00000.bin")).expect("shard"))
                .to_hex();
        overwrite(
            &dir.join("artifact.json"),
            meta.replace(&shard_sha, &"0".repeat(64)).as_bytes(),
        );
        stopped(&env, "model file cannot be loaded");
        // (c) tokenizer.json の改変（記録 sha256 と不一致）。
        let (env, dir) = qwen2_evaluated("qwen2-pkg-tokenizer");
        let mut tokenizer = std::fs::read(dir.join("tokenizer.json")).expect("tokenizer");
        tokenizer.push(b' ');
        overwrite(&dir.join("tokenizer.json"), &tokenizer);
        stopped(&env, "package tokenizer does not match its recorded hash");
        // (d) shard の欠落。
        let (env, dir) = qwen2_evaluated("qwen2-pkg-missing");
        std::fs::remove_file(dir.join("weights-00000.bin")).expect("remove shard");
        stopped(&env, "path rejected: path_unresolvable");
    }

    /// REQ-27・REQ-39・REQ-41・#662: `evaluate` の後に、新しい shard の内容と、その sha256 に書き換えた
    /// `artifact.json` を両方置く（内部で整合した差し替え）と、`package` は評価記録との照合で 64 で止め、
    /// `package/`・ステージング・版管理台帳を作らない（証拠種別: テストハーネス）。
    pub fn qwen2_lora_package_rejects_consistent_swap_after_evaluate() {
        let (env, dir) = qwen2_evaluated("qwen2-pkg-swap");
        let old = std::fs::read(dir.join("weights-00000.bin")).expect("shard");
        let old_sha = Sha256Digest::of_bytes(&old).to_hex();
        let mut swapped = old;
        swapped[0] ^= 1;
        let new_sha = Sha256Digest::of_bytes(&swapped).to_hex();
        let meta = std::fs::read_to_string(dir.join("artifact.json")).expect("meta");
        assert!(meta.contains(&old_sha), "shard sha256 is recorded");
        overwrite(&dir.join("weights-00000.bin"), &swapped);
        overwrite(
            &dir.join("artifact.json"),
            meta.replace(&old_sha, &new_sha).as_bytes(),
        );
        let out = env.fails(&["package", "--project-dir", "proj"], 64, "invalid_input");
        assert_eq!(
            out,
            "{\"code\":\"invalid_input\",\"message\":\"evaluation record does not match the package\"}\n"
        );
        for f in ["package", "package.staging", "version_ledger.json"] {
            assert!(!env.project_file(f).exists(), "{f}");
        }
    }

    /// REQ-39・REQ-41・#662: `select` が検出するのは shard の欠落と symlink 化（経路の閉じ込め）まで。
    /// 同じサイズの改変は `select` では検出せず、`evaluate` 以降のランタイムの照合で止まる。
    pub fn qwen2_lora_select_rejects_tampered_members() {
        let env = qwen2_inspected("qwen2-select-tamper", true);
        env.ok(&TRAIN_QWEN2);
        let dir = std::fs::read_dir(env.project_file("candidates/2"))
            .expect("candidate dir")
            .map(|e| e.expect("entry").path())
            .find(|p| p.join("artifact.json").is_file())
            .expect("artifact dir");
        let shard = dir.join("weights-00000.bin");
        let outside = env.base.join("outside.bin");
        std::fs::write(&outside, b"outside").expect("outside");
        let original = std::fs::read(&shard).expect("shard");
        std::fs::remove_file(&shard).expect("remove shard");
        std::os::unix::fs::symlink(&outside, &shard).expect("symlink");
        env.fails(&SELECT_QWEN2, 64, "invalid_input");
        std::fs::remove_file(&shard).expect("remove symlink");
        env.fails(&SELECT_QWEN2, 64, "invalid_input");
        assert!(!env.project_file("selection_record.json").exists());
        // 復元すれば通る（上の拒否が改変によるものであることの対照）。
        std::fs::write(&shard, original).expect("restore");
        env.ok(&SELECT_QWEN2);
    }

    /// REQ-39・REQ-41・#662: `select` は shard を 1 ファイルごとの上限（`MAX_SHARD_FILE_BYTES`）で fstat 検査する。
    /// 上限を 1 バイト超えると 20 `limit_exceeded`、ちょうどなら中身を読まずに（疎ファイルなので読めば
    /// 2 GiB の読み込みになる）通る。shard の中身の sha256 は `select` では見ない（`evaluate` 以降）。
    /// 疎ファイルを作れないファイルシステムでは領域を食うため、本テストは疎ファイル対応の環境
    /// （macOS の APFS・Linux の ext4/tmpfs）を前提にする。
    pub fn qwen2_lora_select_checks_shard_size_limit() {
        use fandhe_edge_guard::split_files::MAX_SHARD_FILE_BYTES;
        let env = qwen2_inspected("qwen2-shard-limit", true);
        env.ok(&TRAIN_QWEN2);
        let dir = std::fs::read_dir(env.project_file("candidates/2"))
            .expect("candidate dir")
            .map(|e| e.expect("entry").path())
            .find(|p| p.join("artifact.json").is_file())
            .expect("artifact dir");
        let shard = dir.join("weights-00000.bin");
        let sparse = |len: u64| {
            std::fs::remove_file(&shard).expect("remove shard");
            std::fs::File::create(&shard)
                .and_then(|f| f.set_len(len))
                .expect("sparse shard");
        };
        sparse(MAX_SHARD_FILE_BYTES + 1);
        env.fails(&SELECT_QWEN2, 20, "limit_exceeded");
        assert!(!env.project_file("selection_record.json").exists());
        sparse(MAX_SHARD_FILE_BYTES);
        env.ok(&SELECT_QWEN2);
        assert!(env.project_file("selection_record.json").is_file());
    }

    // ---- autoregressive の 7 工程と候補番号の固定（REQ-19b・REQ-33・#697） ----

    /// REQ-19b・REQ-33・#697: `--kind autoregressive` の候補は番号 3 に固定され（2 は欠番）、評価データありで
    /// 7 工程が exit 0 で完走する（`fixtures/onnx_parity/ar.onnx`。証拠種別: テストハーネス）。
    pub fn autoregressive_runs_all_seven_stages() {
        let env = Env::new("ar-full", true);
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        assert_eq!(
            env.ok(&[
                "train",
                "--project-dir",
                "proj",
                "--candidate",
                "3",
                "--kind",
                "autoregressive"
            ]),
            "{\"step\":\"train\",\"status\":\"ok\",\"candidate\":3,\"kind\":\"autoregressive\"}\n"
        );
        assert!(env.project_file("candidates/3/result.json").is_file());
        assert!(!env.project_file("candidates/2").exists());
        assert_eq!(
            env.ok(&[
                "select",
                "--project-dir",
                "proj",
                "--kind",
                "autoregressive"
            ]),
            "{\"step\":\"select\",\"status\":\"ok\",\"candidate\":3,\"kind\":\"autoregressive\",\"significance\":null}\n"
        );
        let record = std::fs::read_to_string(env.project_file("selection_record.json")).expect("r");
        assert!(record.contains("\"candidate_index\":3"), "{record}");
        assert!(
            record.contains("\"explicit_kinds\":[\"autoregressive\"]"),
            "{record}"
        );
        let out = env.ok(&["evaluate", "--project-dir", "proj", "--candidate", "3"]);
        assert!(
            out.starts_with("{\"step\":\"evaluate\",\"status\":\"ok\",\"candidate\":3,\"kind\":\"autoregressive\","),
            "{out}"
        );
        let package = env.ok(&PACKAGE);
        assert!(
            package.starts_with("{\"step\":\"package\",\"status\":\"ok\""),
            "{package}"
        );
        let text = env.ok(&[
            "infer",
            "--package",
            "proj/package",
            "--text",
            "alpha sample 1",
        ]);
        assert!(
            text.starts_with("{\"id\":\"input\",\"status\":\"ok\""),
            "{text}"
        );
    }

    /// REQ-19b・REQ-21・#697: 欠番（autoregressive だけのときの 2）・範囲外・`--kind` なしの 3 は、
    /// `train`・`evaluate` とも `invalid_input`（64）。副作用（候補ディレクトリ）を残さない。
    pub fn autoregressive_undefined_candidate_numbers_are_rejected() {
        let env = Env::new("ar-gap", true);
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        for (candidate, kind) in [("2", true), ("4", true), ("3", false)] {
            let mut args = vec!["train", "--project-dir", "proj", "--candidate", candidate];
            if kind {
                args.extend(["--kind", "autoregressive"]);
            }
            let out = env.fails(&args, 64, "invalid_input");
            assert_eq!(
                out,
                "{\"code\":\"invalid_input\",\"message\":\"candidate index is out of range\"}\n"
            );
            assert!(!env.project_file("candidates").exists());
        }
        env.ok(&[
            "train",
            "--project-dir",
            "proj",
            "--candidate",
            "3",
            "--kind",
            "autoregressive",
        ]);
        env.ok(&[
            "select",
            "--project-dir",
            "proj",
            "--kind",
            "autoregressive",
        ]);
        for candidate in ["2", "4"] {
            env.fails(
                &[
                    "evaluate",
                    "--project-dir",
                    "proj",
                    "--candidate",
                    candidate,
                ],
                64,
                "invalid_input",
            );
        }
        assert!(!env.project_file("final_test_ledger").exists());
    }

    /// REQ-19b・REQ-18・REQ-25・#697: `train --all --kind autoregressive` は候補 0・1・3 を学習し、出力の
    /// `candidate` と保存先 `candidates/3` が固定番号になる。`select` は欠番を含む集合で選び（c3=1）、
    /// 欠番 2 のディレクトリがあれば拒否する。
    pub fn autoregressive_train_all_and_select_use_fixed_numbers() {
        let env = Env::new("ar-all", true);
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        let out = env.ok(&[
            "train",
            "--project-dir",
            "proj",
            "--all",
            "--kind",
            "autoregressive",
        ]);
        assert!(
            out.contains("{\"candidate\":3,\"kind\":\"autoregressive\",\"result\":\"evaluated\""),
            "{out}"
        );
        assert!(out.contains("{\"candidate\":1,\"kind\":\"c3\""), "{out}");
        assert!(env.project_file("candidates/3/result.json").is_file());
        assert!(!env.project_file("candidates/2").exists());
        std::fs::create_dir(env.project_file("candidates/2")).expect("stray");
        env.fails(
            &[
                "select",
                "--project-dir",
                "proj",
                "--kind",
                "autoregressive",
            ],
            64,
            "invalid_input",
        );
        std::fs::remove_dir(env.project_file("candidates/2")).expect("rm");
        assert_eq!(
            env.ok(&[
                "select",
                "--project-dir",
                "proj",
                "--kind",
                "autoregressive"
            ]),
            "{\"step\":\"select\",\"status\":\"ok\",\"candidate\":1,\"kind\":\"c3\",\"significance\":null}\n"
        );
    }

    /// 偽ワーカーが c1・c3・autoregressive に 8 選択肢の fixture を使う目印（プロジェクト直下。#699）。
    /// 中身は「validation 予測が正解になる種類」の名前で、ほかの種類は固定ラベル `red` を返して外す。
    const EIGHT_LABELS_MARKER: &str = "eight_labels_fixture";

    /// 目印の中身（正解を返す種類）。目印が無ければ `None`。
    fn eight_labels_winner(request: &TrainRequest) -> Option<String> {
        std::fs::read_to_string(
            Path::new(request.root())
                .join("../..")
                .join(EIGHT_LABELS_MARKER),
        )
        .ok()
    }

    /// REQ-19b・REQ-18・REQ-24・REQ-25・REQ-33・#699: 両方の明示指定専用の種類を指定すると、選択肢 8 つの
    /// fixture で 7 工程が exit 0 で通り、候補番号は 0・1・2・3 に固定され、選定記録の `candidate_index` と
    /// evaluate の `candidate` が一致する（証拠種別: テストハーネス）。
    pub fn autoregressive_with_qwen2_lora_uses_numbers_0_to_3() {
        mixed_kinds_pass_fixed_number(3, "autoregressive");
    }

    /// REQ-19b・REQ-18・REQ-24・REQ-25・REQ-33・#699: 同じ両指定で qwen2_lora（番号 2）が選ばれる場合も、
    /// select・evaluate・package・infer が番号 2 で通る。
    pub fn mixed_kinds_select_qwen2_lora_number_2() {
        mixed_kinds_pass_fixed_number(2, "qwen2_lora");
    }

    /// 両指定の 7 工程。`winner` だけ validation 予測が正解になり、番号 `number` で選ばれることを確かめる。
    fn mixed_kinds_pass_fixed_number(number: usize, winner: &str) {
        let env = qwen2_inspected(&format!("mixed-{winner}"), true);
        std::fs::write(env.project_file(EIGHT_LABELS_MARKER), winner).expect("marker");
        let kinds = ["--kind", "qwen2_lora", "--kind", "autoregressive"];
        let mut train = vec![
            "train",
            "--project-dir",
            "proj",
            "--all",
            "--base-model-dir",
            BASE_MODEL_DIR,
        ];
        train.extend(kinds);
        let out = env.ok(&train);
        for n in 0..4 {
            assert!(out.contains(&format!("{{\"candidate\":{n},")), "{out}");
            assert!(
                env.project_file(&format!("candidates/{n}/result.json"))
                    .is_file()
            );
        }
        let mut select = vec!["select", "--project-dir", "proj"];
        select.extend(kinds);
        let selected = env.ok(&select);
        let record = std::fs::read_to_string(env.project_file("selection_record.json")).expect("r");
        assert!(
            record.contains("\"explicit_kinds\":[\"qwen2_lora\",\"autoregressive\"]"),
            "{record}"
        );
        assert!(
            record.contains(&format!("\"candidate_index\":{number},")),
            "{record}"
        );
        assert!(
            selected.starts_with(&format!(
                "{{\"step\":\"select\",\"status\":\"ok\",\"candidate\":{number},\"kind\":\"{winner}\","
            )),
            "{selected}"
        );
        let evaluated = env.ok(&[
            "evaluate",
            "--project-dir",
            "proj",
            "--candidate",
            &number.to_string(),
        ]);
        assert!(
            evaluated.starts_with(&format!(
                "{{\"step\":\"evaluate\",\"status\":\"ok\",\"candidate\":{number},"
            )),
            "{evaluated}"
        );
        let package = env.ok(&PACKAGE);
        assert!(
            package.starts_with("{\"step\":\"package\",\"status\":\"ok\""),
            "{package}"
        );
        let text = env.ok(&[
            "infer",
            "--package",
            "proj/package",
            "--text",
            "red sample 1",
        ]);
        assert!(
            text.starts_with("{\"id\":\"input\",\"status\":\"ok\""),
            "{text}"
        );
    }

    /// REQ-19b・REQ-25・#697: autoregressive で学習した後に `--kind` なしで select すると、
    /// 集合外の `candidates/3` を stray として 64 で拒否する。
    pub fn autoregressive_select_without_kind_rejects_stray_candidate_3() {
        let env = Env::new("ar-stray", true);
        env.ok(&["register", "--definition", DEF, "--project-dir", "proj"]);
        env.ok(&["inspect", "--project-dir", "proj"]);
        env.ok(&[
            "train",
            "--project-dir",
            "proj",
            "--all",
            "--kind",
            "autoregressive",
        ]);
        assert!(env.project_file("candidates/3").is_dir());
        env.fails(&["select", "--project-dir", "proj"], 64, "invalid_input");
    }

    /// 偽ワーカー本体。`launch_script` の中身は使わず、学習リクエストの内容だけで動く。
    pub fn run_fake_worker(request_path: &str) -> ! {
        let bytes = std::fs::read(request_path).expect("read request");
        let request = TrainRequest::from_json_slice(&bytes).expect("valid request");
        let out_dir = format!("{}/{}", request.root(), request.out_dir());
        // キャンセルの模擬（#484）: 目印があれば supervisor 役として、lifeline（孫の stdin）の書き込み端を
        // 握ったまま孫を起動し、pid をプロジェクト直下へ書いてから stdin の EOF（Rust 側の協調キャンセル）を
        // 待つ。EOF を受けたら supervisor と同じ所定のキャンセル応答（exit 70）を返して終わる（`out_dir` は
        // 予約しない＝残置なし）。孫は lifeline の EOF で自ら終了する（このプロセスは孫を止めない）。
        let project_dir = Path::new(request.root()).join("../..");
        if project_dir.join("cancel_worker").exists() {
            let mut grandchild = Command::new(std::env::current_exe().expect("current exe"))
                .arg(FAKE_GRANDCHILD_ARG)
                .env_clear()
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn grandchild");
            let lifeline = grandchild.stdin.take();
            let tmp = project_dir.join("grandchild.pid.tmp");
            std::fs::write(&tmp, grandchild.id().to_string()).expect("write pid");
            std::fs::rename(&tmp, project_dir.join(GRANDCHILD_PID_FILE)).expect("publish pid");
            std::thread::spawn(move || {
                let _ = grandchild.wait();
            });
            let mut sink = Vec::new();
            let _ = std::io::Read::read_to_end(&mut std::io::stdin(), &mut sink);
            print!(
                r#"{{"status":"error","code":"runtime_error","message":"training cancelled by caller"}}"#
            );
            drop(lifeline);
            std::process::exit(70);
        }
        std::fs::create_dir(&out_dir).expect("create out dir");
        // 失敗の模擬: プロジェクト直下に目印があれば、出力の残骸を残して異常終了する
        // （`root` は `<project>/candidates/<N>`）。
        if Path::new(request.root()).join("../../fail_worker").exists() {
            std::fs::write(format!("{out_dir}/partial.bin"), b"debris").expect("debris");
            std::process::exit(1);
        }
        // 学習ワーカー自身の時間上限超過の模擬（#486）: 目印があれば即座に `limit_exceeded`（終了コード 20）を返す。
        if Path::new(request.root())
            .join("../../limit_worker")
            .exists()
        {
            print!(
                r#"{{"status":"error","code":"limit_exceeded","message":"worker exceeded the time limit"}}"#
            );
            std::process::exit(20);
        }
        // 持ち時間切れの模擬（`train --all`・#482）: 目印があれば c3 は持ち時間を使い切ってから
        // 学習ワーカーと同じ形の `limit_exceeded`（終了コード 20）を返す。
        if request.kind() == "c3"
            && Path::new(request.root())
                .join("../../slow_c3_worker")
                .exists()
        {
            let limit_ms = u64::from(request.time_limit_seconds()) * 1000;
            std::thread::sleep(std::time::Duration::from_millis(limit_ms + 100));
            print!(
                r#"{{"status":"error","code":"limit_exceeded","message":"worker exceeded the time limit"}}"#
            );
            std::process::exit(20);
        }
        if request.kind() == "qwen2_lora" {
            run_fake_qwen2_worker(&request, &out_dir);
        }
        // 8 選択肢の fixture の選択（#699）: プロジェクト直下に目印があれば `onnx_parity_8labels` を置く。
        // 既定は 3 選択肢の `onnx_parity`。
        let winner = eight_labels_winner(&request);
        let eight_labels = winner.is_some();
        let onnx_src = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(if eight_labels {
                "onnx_parity_8labels"
            } else {
                "onnx_parity"
            })
            .join(if request.kind() == "autoregressive" {
                "ar.onnx".to_string()
            } else {
                format!("{}.onnx", request.kind())
            });
        let onnx = std::fs::read(&onnx_src).expect("fixture onnx");
        std::fs::write(format!("{out_dir}/model.onnx"), &onnx).expect("write onnx");
        let sha = Sha256Digest::of_bytes(&onnx).to_hex();
        let labels: Vec<String> = request
            .label_order()
            .as_slice()
            .iter()
            .map(|l| format!("\"{l}\""))
            .collect();
        let labels = labels.join(",");
        let default_config = match request.kind() {
            "c1" => C1_CONFIG,
            "autoregressive" => AR_CONFIG,
            _ => C3_CONFIG,
        };
        // 結果の `config` は「既定値を要求の設定で上書きしたもの」。`train --smoke` は `epochs` を 1 にする。
        let config = if request.config().get("epochs").is_some_and(|e| e == 1) {
            default_config
                .replace("\"epochs\":30", "\"epochs\":1")
                .replace("\"epochs\":40", "\"epochs\":1")
        } else {
            default_config.to_string()
        };
        let (kind, version, max_bytes) =
            (request.kind(), request.kind_version(), request.max_bytes());
        // 空入力の前処理の食い違いの模擬（REQ-23・TASK-23.2・#476）: プロジェクト直下に目印があれば
        // 推論ランタイムと異なる（詰め物 2 個の）トークン列を返す。通常は `[0]`。
        let empty_input_ids = if Path::new(request.root())
            .join("../../diverge_empty_input")
            .exists()
        {
            "[0,0]"
        } else {
            "[0]"
        };
        std::fs::write(
            format!("{out_dir}/artifact.json"),
            format!(
                r#"{{"kind":"{kind}","kind_version":{version},"max_bytes":{max_bytes},"label_order":[{labels}],"onnx_file":"model.onnx","onnx_sha256":"{sha}"}}"#
            ),
        )
        .expect("write artifact.json");
        let predictions: Vec<String> = request
            .validation_inputs()
            .unwrap_or_default()
            .iter()
            .map(|v| {
                // 8 選択肢の fixture では入力の先頭の語が正解ラベル（合成データ）。
                let label = if let Some(w) = &winner {
                    if w == kind {
                        v.input().split(' ').next().unwrap_or("red")
                    } else {
                        "red"
                    }
                } else if kind == "c3" {
                    v.input().split(' ').next().unwrap_or("alpha")
                } else {
                    "alpha"
                };
                format!(
                    r#"{{"id":"{}","status":"ok","predicted_label":"{label}"}}"#,
                    v.id()
                )
            })
            .collect();
        println!(
            r#"{{"status":"ok","artifact_dir":"{out_dir}","artifact":{{"kind":"{kind}","kind_version":{version},"selector_version":"0.1","config":{config},"label_order":[{labels}],"output_type":"choice","max_bytes":{max_bytes},"onnx_file":"model.onnx","onnx_sha256":"{sha}","created_utc":"2026-09-30T00:00:00Z","candidate_label":"{kind}"}},"empty_input_ids":{empty_input_ids},"validation_predictions":[{}]}}"#,
            predictions.join(",")
        );
        std::process::exit(0);
    }
}

#[cfg(unix)]
fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().collect();
    // `run_train` の固定 argv: [program, "-I", launch_script, "train", "--request", path, ...]
    if args.get(1).map(String::as_str) == Some("-I")
        && args.get(3).map(String::as_str) == Some("train")
        && args.get(4).map(String::as_str) == Some("--request")
    {
        let request = args.get(5).expect("request path");
        suite::run_fake_worker(request);
    }
    if args.get(1).map(String::as_str) == Some(suite::FAKE_GRANDCHILD_ARG) {
        suite::run_fake_grandchild();
    }
    let tests: &[(&str, fn())] = &[
        (
            "qwen2_lora_runs_all_seven_stages",
            suite::qwen2_lora_runs_all_seven_stages,
        ),
        (
            "qwen2_lora_package_rejects_tampered_members",
            suite::qwen2_lora_package_rejects_tampered_members,
        ),
        (
            "qwen2_lora_package_rejects_consistent_swap_after_evaluate",
            suite::qwen2_lora_package_rejects_consistent_swap_after_evaluate,
        ),
        (
            "qwen2_lora_evaluate_rejects_tampered_members",
            suite::qwen2_lora_evaluate_rejects_tampered_members,
        ),
        (
            "qwen2_lora_select_rejects_tampered_members",
            suite::qwen2_lora_select_rejects_tampered_members,
        ),
        (
            "qwen2_lora_select_checks_shard_size_limit",
            suite::qwen2_lora_select_checks_shard_size_limit,
        ),
        (
            "qwen2_lora_train_all_with_base_model_dir",
            suite::qwen2_lora_train_all_with_base_model_dir,
        ),
        (
            "qwen2_lora_train_rejects_bad_base_model_before_side_effects",
            suite::qwen2_lora_train_rejects_bad_base_model_before_side_effects,
        ),
        (
            "qwen2_lora_select_matches_identity_but_not_location",
            suite::qwen2_lora_select_matches_identity_but_not_location,
        ),
        (
            "autoregressive_runs_all_seven_stages",
            suite::autoregressive_runs_all_seven_stages,
        ),
        (
            "autoregressive_undefined_candidate_numbers_are_rejected",
            suite::autoregressive_undefined_candidate_numbers_are_rejected,
        ),
        (
            "autoregressive_train_all_and_select_use_fixed_numbers",
            suite::autoregressive_train_all_and_select_use_fixed_numbers,
        ),
        (
            "mixed_kinds_select_qwen2_lora_number_2",
            suite::mixed_kinds_select_qwen2_lora_number_2,
        ),
        (
            "autoregressive_with_qwen2_lora_uses_numbers_0_to_3",
            suite::autoregressive_with_qwen2_lora_uses_numbers_0_to_3,
        ),
        (
            "autoregressive_select_without_kind_rejects_stray_candidate_3",
            suite::autoregressive_select_without_kind_rejects_stray_candidate_3,
        ),
        (
            "full_pipeline_completes_without_evaluation_data",
            suite::full_pipeline_completes_without_evaluation_data,
        ),
        (
            "evaluation_data_is_frozen_and_read_only",
            suite::evaluation_data_is_frozen_and_read_only,
        ),
        (
            "full_pipeline_completes_with_evaluation_data",
            suite::full_pipeline_completes_with_evaluation_data,
        ),
        (
            "req29_issue492_evaluate_outputs_diagnostics",
            suite::req29_issue492_evaluate_outputs_diagnostics,
        ),
        (
            "evaluate_calibration_ignores_frozen_test_labels",
            suite::evaluate_calibration_ignores_frozen_test_labels,
        ),
        (
            "evaluate_abstention_counts_out_of_scope_within_answered",
            suite::evaluate_abstention_counts_out_of_scope_within_answered,
        ),
        (
            "package_rejects_abstention_record_without_out_of_scope_label",
            suite::package_rejects_abstention_record_without_out_of_scope_label,
        ),
        (
            "infer_abstains_with_packaged_calibration_like_evaluate",
            suite::infer_abstains_with_packaged_calibration_like_evaluate,
        ),
        (
            "infer_rejects_tampered_calibration",
            suite::infer_rejects_tampered_calibration,
        ),
        (
            "evaluate_keeps_model_and_evaluation_hashes",
            suite::evaluate_keeps_model_and_evaluation_hashes,
        ),
        (
            "evaluate_saves_per_record_predictions",
            suite::evaluate_saves_per_record_predictions,
        ),
        (
            "evaluate_stops_before_acquiring_when_predictions_exist",
            suite::evaluate_stops_before_acquiring_when_predictions_exist,
        ),
        (
            "evaluate_correct_matches_infer_on_package",
            suite::evaluate_correct_matches_infer_on_package,
        ),
        (
            "package_judges_acceptance_pass_fail_undeterminable",
            suite::package_judges_acceptance_pass_fail_undeterminable,
        ),
        (
            "package_with_acceptance_but_no_evaluation_data_is_undeterminable",
            suite::package_with_acceptance_but_no_evaluation_data_is_undeterminable,
        ),
        (
            "package_rejects_acceptance_changed_after_evaluate",
            suite::package_rejects_acceptance_changed_after_evaluate,
        ),
        (
            "package_latency_limit_1us_is_limit_exceeded",
            suite::package_latency_limit_1us_is_limit_exceeded,
        ),
        (
            "package_latency_limit_large_is_ok",
            suite::package_latency_limit_large_is_ok,
        ),
        (
            "package_capacity_limit_from_definition_is_limit_exceeded",
            suite::package_capacity_limit_from_definition_is_limit_exceeded,
        ),
        (
            "register_rejects_invalid_limits",
            suite::register_rejects_invalid_limits,
        ),
        (
            "package_rejects_limits_changed_after_evaluate",
            suite::package_rejects_limits_changed_after_evaluate,
        ),
        (
            "register_rejects_invalid_acceptance",
            suite::register_rejects_invalid_acceptance,
        ),
        (
            "evaluate_records_baseline_comparison_three_verdicts",
            suite::evaluate_records_baseline_comparison_three_verdicts,
        ),
        (
            "evaluate_majority_comes_from_train_not_evaluation",
            suite::evaluate_majority_comes_from_train_not_evaluation,
        ),
        (
            "evaluate_without_baseline_comparison_keeps_record_and_output",
            suite::evaluate_without_baseline_comparison_keeps_record_and_output,
        ),
        (
            "package_judges_by_accuracy_only_when_baseline_comparison_coexists",
            suite::package_judges_by_accuracy_only_when_baseline_comparison_coexists,
        ),
        (
            "package_rejects_tampered_baseline_comparison",
            suite::package_rejects_tampered_baseline_comparison,
        ),
        (
            "register_rejects_invalid_baseline_comparison",
            suite::register_rejects_invalid_baseline_comparison,
        ),
        (
            "select_reports_significance_against_baseline",
            suite::select_reports_significance_against_baseline,
        ),
        (
            "package_rejects_tampered_selection_significance",
            suite::package_rejects_tampered_selection_significance,
        ),
        (
            "evaluate_sample_size_failure_does_not_consume_apply_right",
            suite::evaluate_sample_size_failure_does_not_consume_apply_right,
        ),
        (
            "evaluate_twice_is_rejected",
            suite::evaluate_twice_is_rejected,
        ),
        (
            "evaluate_rejects_selection_record_out_of_date",
            suite::evaluate_rejects_selection_record_out_of_date,
        ),
        (
            "evaluate_rejects_rewritten_selection_record",
            suite::evaluate_rejects_rewritten_selection_record,
        ),
        (
            "evaluate_rejects_untrained_and_smoke_trained_candidates",
            suite::evaluate_rejects_untrained_and_smoke_trained_candidates,
        ),
        (
            "package_rejects_when_selected_candidate_not_evaluated",
            suite::package_rejects_when_selected_candidate_not_evaluated,
        ),
        (
            "package_rejects_record_without_ledger_completion",
            suite::package_rejects_record_without_ledger_completion,
        ),
        (
            "package_rejects_smoke_candidate_with_allow_smoke_when_evaluation_data_exists",
            suite::package_rejects_smoke_candidate_with_allow_smoke_when_evaluation_data_exists,
        ),
        (
            "evaluate_and_package_reject_selection_switched_after_first_evaluation",
            suite::evaluate_and_package_reject_selection_switched_after_first_evaluation,
        ),
        (
            "evaluate_and_package_reject_selection_digest_changed_after_first_evaluation",
            suite::evaluate_and_package_reject_selection_digest_changed_after_first_evaluation,
        ),
        (
            "package_rejects_tampered_evaluation_record",
            suite::package_rejects_tampered_evaluation_record,
        ),
        (
            "evaluate_stops_on_frozen_hash_mismatch",
            suite::evaluate_stops_on_frozen_hash_mismatch,
        ),
        (
            "inspect_rejects_empty_evaluation_data_without_freeze_record",
            suite::inspect_rejects_empty_evaluation_data_without_freeze_record,
        ),
        (
            "stages_require_their_predecessors",
            suite::stages_require_their_predecessors,
        ),
        (
            "register_rejects_existing_and_escaping_paths",
            suite::register_rejects_existing_and_escaping_paths,
        ),
        (
            "req16_inspect_reports_contradiction_and_metadata_counts_on_stderr",
            suite::req16_inspect_reports_contradiction_and_metadata_counts_on_stderr,
        ),
        (
            "req16_inspect_detects_gold_json_in_original_key_order",
            suite::req16_inspect_detects_gold_json_in_original_key_order,
        ),
        (
            "req16_inspect_clean_data_reports_nothing_on_stderr",
            suite::req16_inspect_clean_data_reports_nothing_on_stderr,
        ),
        (
            "inspect_rejects_empty_validation_split_without_split_record",
            suite::inspect_rejects_empty_validation_split_without_split_record,
        ),
        (
            "req34_failed_job_is_kept_reported_and_restarted_from_scratch",
            suite::req34_failed_job_is_kept_reported_and_restarted_from_scratch,
        ),
        (
            "req34_running_job_blocks_train_until_owner_is_lost",
            suite::req34_running_job_blocks_train_until_owner_is_lost,
        ),
        (
            "req34_issue484_cancel_stops_running_train_and_descendants",
            suite::req34_issue484_cancel_stops_running_train_and_descendants,
        ),
        (
            "req34_issue484_cancel_outcomes_follow_job_record",
            suite::req34_issue484_cancel_outcomes_follow_job_record,
        ),
        (
            "req34_issue484_cancel_aborts_train_all",
            suite::req34_issue484_cancel_aborts_train_all,
        ),
        (
            "req34_issue486_limit_exceeded_job_is_reported_as_interrupted",
            suite::req34_issue486_limit_exceeded_job_is_reported_as_interrupted,
        ),
        (
            "req34_issue486_train_all_interrupted_by_process_failure",
            suite::req34_issue486_train_all_interrupted_by_process_failure,
        ),
        (
            "req39_status_check_lock_held_by_another_process_times_out",
            suite::req39_status_check_lock_held_by_another_process_times_out,
        ),
        (
            "train_all_trains_every_candidate_within_budget",
            suite::train_all_trains_every_candidate_within_budget,
        ),
        (
            "train_all_rejects_invalid_arguments_and_existing_outputs",
            suite::train_all_rejects_invalid_arguments_and_existing_outputs,
        ),
        (
            "train_all_budget_reached_for_every_candidate_is_limit_exceeded",
            suite::train_all_budget_reached_for_every_candidate_is_limit_exceeded,
        ),
        (
            "train_all_candidate_time_limit_keeps_evaluated_candidate",
            suite::train_all_candidate_time_limit_keeps_evaluated_candidate,
        ),
        (
            "req23_train_detects_empty_input_preprocessing_divergence",
            suite::req23_train_detects_empty_input_preprocessing_divergence,
        ),
        (
            "train_seed_override_is_recorded_and_split_is_unchanged",
            suite::train_seed_override_is_recorded_and_split_is_unchanged,
        ),
        (
            "train_seed_override_reaches_evaluation_record",
            suite::train_seed_override_reaches_evaluation_record,
        ),
        (
            "poc26_clones_are_scored_from_the_original",
            suite::poc26_clones_are_scored_from_the_original,
        ),
        (
            "req26_issue488_evaluate_compares_with_previous_project",
            suite::req26_issue488_evaluate_compares_with_previous_project,
        ),
        (
            "req26_issue489_previous_comparison_on_different_data_and_labels",
            suite::req26_issue489_previous_comparison_on_different_data_and_labels,
        ),
        (
            "req26_issue490_seed_run_projects_report_reproducibility",
            suite::req26_issue490_seed_run_projects_report_reproducibility,
        ),
        (
            "req26_issue490_previous_and_seed_runs_together",
            suite::req26_issue490_previous_and_seed_runs_together,
        ),
        (
            "train_seed_record_tamper_is_rejected",
            suite::train_seed_record_tamper_is_rejected,
        ),
        (
            "train_seed_default_uses_split_seed",
            suite::train_seed_default_uses_split_seed,
        ),
        (
            "inspect_seed_is_recorded_and_used_by_train",
            suite::inspect_seed_is_recorded_and_used_by_train,
        ),
        (
            "inspect_rejects_invalid_records",
            suite::inspect_rejects_invalid_records,
        ),
        (
            "infer_rejects_tampered_package",
            suite::infer_rejects_tampered_package,
        ),
        (
            "req39_issue491_package_records_ledger_and_infer_verifies_it",
            suite::req39_issue491_package_records_ledger_and_infer_verifies_it,
        ),
        (
            "req39_issue491_package_previous_project_dir_carries_ledger",
            suite::req39_issue491_package_previous_project_dir_carries_ledger,
        ),
        (
            "req39_issue491_package_rejects_candidate_with_definition_sha256",
            suite::req39_issue491_package_rejects_candidate_with_definition_sha256,
        ),
        (
            "select_rejects_request_validation_not_matching_split",
            suite::select_rejects_request_validation_not_matching_split,
        ),
        (
            "package_rejects_mismatched_selection_and_metadata",
            suite::package_rejects_mismatched_selection_and_metadata,
        ),
        (
            "train_stops_on_frozen_hash_mismatch_without_outputs",
            suite::train_stops_on_frozen_hash_mismatch_without_outputs,
        ),
        (
            "select_stops_on_frozen_hash_mismatch_without_outputs",
            suite::select_stops_on_frozen_hash_mismatch_without_outputs,
        ),
        (
            "package_stops_on_frozen_hash_mismatch_without_outputs",
            suite::package_stops_on_frozen_hash_mismatch_without_outputs,
        ),
        (
            "later_stages_stop_when_freeze_record_is_missing",
            suite::later_stages_stop_when_freeze_record_is_missing,
        ),
        (
            "register_places_evaluation_data_via_write_probe",
            suite::register_places_evaluation_data_via_write_probe,
        ),
        (
            "select_rejects_request_not_matching_default_candidate",
            suite::select_rejects_request_not_matching_default_candidate,
        ),
        (
            "package_rejects_selection_record_rewritten_to_other_candidate",
            suite::package_rejects_selection_record_rewritten_to_other_candidate,
        ),
        (
            "package_rejects_non_onnx_model_with_matching_hash",
            suite::package_rejects_non_onnx_model_with_matching_hash,
        ),
        (
            "package_rejects_artifact_kind_version_mismatch",
            suite::package_rejects_artifact_kind_version_mismatch,
        ),
        (
            "select_rejects_request_root_outside_candidate_dir",
            suite::select_rejects_request_root_outside_candidate_dir,
        ),
        (
            "package_rejects_request_root_outside_candidate_dir",
            suite::package_rejects_request_root_outside_candidate_dir,
        ),
        (
            "package_rejects_artifact_dir_outside_candidate_dir",
            suite::package_rejects_artifact_dir_outside_candidate_dir,
        ),
        (
            "package_is_rejected_when_evaluation_data_exists_but_not_completed",
            suite::package_is_rejected_when_evaluation_data_exists_but_not_completed,
        ),
        (
            "package_rejects_smoke_trained_candidate_unless_allowed",
            suite::package_rejects_smoke_trained_candidate_unless_allowed,
        ),
        (
            "train_device_option_is_recorded_in_request",
            suite::train_device_option_is_recorded_in_request,
        ),
        (
            "select_and_package_reject_request_fields_beyond_kind_and_seed",
            suite::select_and_package_reject_request_fields_beyond_kind_and_seed,
        ),
        (
            "select_rejects_vocab_file_without_matching_recorded_hash",
            suite::select_rejects_vocab_file_without_matching_recorded_hash,
        ),
        (
            "select_validates_candidate_before_capacity_exclusion",
            suite::select_validates_candidate_before_capacity_exclusion,
        ),
        (
            "select_oversized_vocab_is_validated_not_just_excluded",
            suite::select_oversized_vocab_is_validated_not_just_excluded,
        ),
        (
            "select_verifies_onnx_before_capacity_exclusion",
            suite::select_verifies_onnx_before_capacity_exclusion,
        ),
        (
            "vocab_in_artifact_dir_passes_select_package_and_infer",
            suite::vocab_in_artifact_dir_passes_select_package_and_infer,
        ),
        (
            "select_loads_onnx_before_capacity_exclusion",
            suite::select_loads_onnx_before_capacity_exclusion,
        ),
        (
            "select_all_excluded_writes_exclusions_record_and_success_removes_it",
            suite::select_all_excluded_writes_exclusions_record_and_success_removes_it,
        ),
        (
            "select_reports_invalid_vocab_with_dedicated_message",
            suite::select_reports_invalid_vocab_with_dedicated_message,
        ),
        (
            "infer_out_writes_same_bytes_and_summary",
            suite::infer_out_writes_same_bytes_and_summary,
        ),
        (
            "infer_out_of_scope_label_marks_rows_and_exits_11",
            suite::infer_out_of_scope_label_marks_rows_and_exits_11,
        ),
        (
            "infer_out_rejects_unsafe_targets",
            suite::infer_out_rejects_unsafe_targets,
        ),
        (
            "infer_out_failure_leaves_no_file",
            suite::infer_out_failure_leaves_no_file,
        ),
    ];
    let mut failed = 0;
    for (name, test) in tests {
        match std::panic::catch_unwind(test) {
            Ok(()) => println!("test {name} ... ok"),
            Err(_) => {
                println!("test {name} ... FAILED");
                failed += 1;
            }
        }
    }
    println!(
        "\ntest result: {} passed; {failed} failed",
        tests.len() - failed
    );
    if failed == 0 {
        std::process::ExitCode::SUCCESS
    } else {
        std::process::ExitCode::FAILURE
    }
}

#[cfg(not(unix))]
fn main() {}
