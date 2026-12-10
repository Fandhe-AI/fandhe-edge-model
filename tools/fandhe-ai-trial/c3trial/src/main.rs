//! #895: fandhe-ai 0.17.2 で C3 を学習し validation を予測する。1 step の内訳も測る。
//!
//! 入力は data/（バイト id とラベル番号は `prepare_data.py`、初期重みと各 epoch の並びは
//! `mlx_side.py export-init` が書く）。骨格は fandhe-ai の `examples/c3_train_breakdown.rs`。
//! Metal の転送回数は macOS でだけ数える。
//!
//! 使い方:
//!   c3trial train   --data D --seed S --device cpu|metal|cuda --out F [--no-dropout --max-steps N]
//!   c3trial profile --data D --device cpu|metal|cuda --steps N --warmup W --out F

use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

use fandhe_ai::nn::loss::Reduction;
use fandhe_ai::optim::{AdamW, AdamWConfig};
use fandhe_ai::{Device, Tape, Tensor, Var};
use fandhe_ai_autodiff::backward_breakdown::BackwardPhase;
use fandhe_ai_tensor_core::diag_timer::{DiagKind, DiagTimerSnapshot};

type Err = Box<dyn std::error::Error>;

const BATCH: usize = 64;
const VOCAB: usize = 257;
const EMB: usize = 64;
const CH: usize = 128;
const KERNELS: [usize; 3] = [3, 5, 7];
const CLASSES: usize = 9;
const EPOCHS: usize = 40;
const PAD_NEG: f32 = -1e9;

/// 4 バイト単位の little-endian 列を読む。長さが 4 の倍数でなければ失敗する。
fn read_le<T>(p: &str, f: fn([u8; 4]) -> T) -> Result<Vec<T>, Err> {
    let b = std::fs::read(p)?;
    let (words, rest) = b.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(format!("{p}: size is not a multiple of 4").into());
    }
    Ok(words.iter().map(|w| f(*w)).collect())
}
fn read_i32(p: &str) -> Result<Vec<i32>, Err> {
    read_le(p, i32::from_le_bytes)
}
fn read_f32(p: &str) -> Result<Vec<f32>, Err> {
    read_le(p, f32::from_le_bytes)
}

struct Data {
    ids: Vec<i32>,
    t: usize,
    labels: Vec<i32>,
    val_ids: Vec<i32>,
    t_val: usize,
}

fn meta_usize(meta: &str, key: &str) -> Result<usize, Err> {
    let i = meta.find(&format!("\"{key}\"")).ok_or("meta key")?;
    let rest = meta.get(i + key.len() + 3..).ok_or("meta value")?;
    let num: String = rest
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    Ok(num.parse()?)
}

/// data/ を読み、以降の添字が範囲内に収まるよう件数・id・ラベルを確かめる。
fn load(dir: &str) -> Result<Data, Err> {
    let meta = std::fs::read_to_string(format!("{dir}/meta.json"))?;
    let d = Data {
        ids: read_i32(&format!("{dir}/train_ids.i32"))?,
        t: meta_usize(&meta, "t_train")?,
        labels: read_i32(&format!("{dir}/train_labels.i32"))?,
        val_ids: read_i32(&format!("{dir}/val_ids.i32"))?,
        t_val: meta_usize(&meta, "t_val")?,
    };
    let ok_ids = |v: &[i32], t: usize| {
        t > 0 && v.len().is_multiple_of(t) && v.iter().all(|&x| (0..VOCAB as i32).contains(&x))
    };
    if !ok_ids(&d.ids, d.t)
        || !ok_ids(&d.val_ids, d.t_val)
        || d.ids.len() / d.t != d.labels.len()
        || !d.labels.iter().all(|&y| (0..CLASSES as i32).contains(&y))
    {
        return Err("data/ is inconsistent; rerun prepare_data.py".into());
    }
    Ok(d)
}

/// 各 epoch の並び（`EPOCHS` 回分の 0..n の行番号）を読む。
fn read_order(dir: &str, seed: u64, n: usize) -> Result<Vec<usize>, Err> {
    let v = read_i32(&format!("{dir}/order_{seed}.i32"))?;
    if v.len() != EPOCHS * n {
        return Err(format!("order_{seed}.i32: expected {} rows", EPOCHS * n).into());
    }
    v.into_iter()
        .map(|r| {
            usize::try_from(r)
                .ok()
                .filter(|&r| r < n)
                .ok_or_else(|| "order row out of range".into())
        })
        .collect()
}

/// MLX と同じ初期重み。順序: emb, (conv w [CH,EMB,k], conv b) x3, fc w [CH*3,CLASSES], fc b。
fn init_params(dir: &str, seed: u64) -> Result<Vec<Tensor<f32>>, Err> {
    let v = read_f32(&format!("{dir}/init_{seed}.f32"))?;
    let mut shapes: Vec<Vec<usize>> = vec![vec![VOCAB, EMB]];
    for k in KERNELS {
        shapes.push(vec![CH, EMB, k]);
        shapes.push(vec![CH]);
    }
    shapes.push(vec![CH * 3, CLASSES]);
    shapes.push(vec![CLASSES]);
    let mut off = 0;
    let mut out = Vec::new();
    for s in shapes {
        let n: usize = s.iter().product();
        let part = v.get(off..off + n).ok_or("init file too short")?;
        out.push(Tensor::from_slice(part, &s)?);
        off += n;
    }
    if off != v.len() {
        return Err("init file too long".into());
    }
    Ok(out)
}

/// 行 `rows` の id `[B, T]` と加算マスク `[B, 1, T]`（詰め物 id=0 の位置だけ PAD_NEG）。
fn gather(ids: &[i32], t: usize, rows: &[usize]) -> Result<(Tensor<i32>, Tensor<f32>), Err> {
    let mut x = Vec::with_capacity(rows.len() * t);
    for &r in rows {
        x.extend_from_slice(&ids[r * t..(r + 1) * t]);
    }
    let m: Vec<f32> = x
        .iter()
        .map(|&v| if v > 0 { 0.0 } else { PAD_NEG })
        .collect();
    Ok((
        Tensor::from_slice(&x, &[rows.len(), t])?,
        Tensor::from_slice(&m, &[rows.len(), 1, t])?,
    ))
}

/// 順伝播（logits）。`dropout` が 0 か `train` が偽なら dropout は恒等。
fn forward<'t>(
    leaves: &[Var<'t>],
    ids: &Tensor<i32>,
    mask: &Var<'t>,
    dropout: f32,
    train: bool,
    prof: &mut Prof,
) -> Result<Var<'t>, Err> {
    let emb = leaves[0].embedding(ids, Some(0))?;
    let x = emb.transpose(1, 2)?;
    prof.end("fwd_embedding", Some(&x));
    let mut pooled = Vec::new();
    for (i, k) in KERNELS.iter().enumerate() {
        let c = x.conv1d(&leaves[1 + 2 * i], Some(&leaves[2 + 2 * i]), 1, k / 2, 1, 1)?;
        prof.end("fwd_conv1d", Some(&c));
        let mx = c.relu().add(mask)?.max(Some(2))?;
        prof.end("fwd_relu_mask_max", Some(&mx));
        pooled.push(mx);
    }
    let mut feat = Var::cat(&pooled, 1)?;
    if dropout > 0.0 {
        feat = feat.dropout(dropout, train)?;
    }
    let logits = feat.matmul(&leaves[7])?.add(&leaves[8])?;
    prof.end("fwd_cat_dropout_linear", Some(&logits));
    Ok(logits)
}

/// 区間の累積時間（マイクロ秒）。区間境界で結果をホストへ読み出して同期する（観測負荷あり）。
struct Prof {
    on: bool,
    acc: BTreeMap<&'static str, f64>,
    t0: Instant,
}
impl Prof {
    fn new(on: bool) -> Self {
        Prof {
            on,
            acc: BTreeMap::new(),
            t0: Instant::now(),
        }
    }
    fn start(&mut self) {
        if self.on {
            self.t0 = Instant::now();
        }
    }
    fn end(&mut self, name: &'static str, sync: Option<&Var<'_>>) {
        if !self.on {
            return;
        }
        if let Some(v) = sync {
            let _ = v.to_tensor();
        }
        *self.acc.entry(name).or_insert(0.0) += self.t0.elapsed().as_secs_f64() * 1e6;
        self.t0 = Instant::now();
    }
}

struct BdStep {
    snap: fandhe_ai_autodiff::backward_breakdown::BackwardBreakdownSnapshot,
    backward_us: f64,
    #[cfg(target_os = "macos")]
    metal: fandhe_ai_backend_metal::fixed_cost_diag::FixedCostCountersSnapshot,
}

struct StepOut {
    loss: f32,
    step_us: f64,
    sections: BTreeMap<&'static str, f64>,
    bd: Option<BdStep>,
}

// 1 step の入力（重み・最適化器・データ・行）と計測の切り替えを呼び出し側がそのまま渡す。
// 呼び出しは train と profile の 2 か所だけで、構造体にまとめても読みやすくならないため抑止する
#[allow(clippy::too_many_arguments)]
fn train_step(
    device: Device,
    params: &mut Vec<Tensor<f32>>,
    opt: &mut AdamW,
    data: &Data,
    rows: &[usize],
    dropout: f32,
    prof_on: bool,
    bd_on: bool,
) -> Result<StepOut, Err> {
    let mut prof = Prof::new(prof_on);
    let t_start = Instant::now();
    prof.start();
    let (ids, mask_t) = gather(&data.ids, data.t, rows)?;
    let tg: Vec<i32> = rows.iter().map(|&r| data.labels[r]).collect();
    let targets = Tensor::from_slice(&tg, &[rows.len()])?;
    let tape: Tape = fandhe_ai::tape_for(device)?;
    prof.end("data_prep_tape", None);
    let leaves: Vec<Var<'_>> = params.iter().map(|p| tape.var(p)).collect();
    let mask = tape.var_no_grad(&mask_t);
    prof.end("leaf_upload", leaves.last());
    let logits = forward(&leaves, &ids, &mask, dropout, true, &mut prof)?;
    let loss = logits.cross_entropy_loss(&targets, 1, Reduction::Mean)?;
    prof.end("fwd_loss", Some(&loss));

    let (grads, bd) = if bd_on {
        let _ = fandhe_ai_autodiff::backward_breakdown::__diagnostic_backward_breakdown_take();
        #[cfg(target_os = "macos")]
        let m0 =
            fandhe_ai_backend_metal::fixed_cost_diag::__diagnostic_fixed_cost_counters_snapshot();
        let guard = fandhe_ai_autodiff::backward_breakdown::__diagnostic_backward_breakdown_scope();
        let tb = Instant::now();
        let grads = tape.backward(&loss)?;
        let backward_us = tb.elapsed().as_secs_f64() * 1e6;
        drop(guard);
        let snap = fandhe_ai_autodiff::backward_breakdown::__diagnostic_backward_breakdown_take();
        #[cfg(target_os = "macos")]
        let metal =
            fandhe_ai_backend_metal::fixed_cost_diag::__diagnostic_fixed_cost_counters_snapshot()
                .delta_since(&m0);
        (
            grads,
            Some(BdStep {
                snap,
                backward_us,
                #[cfg(target_os = "macos")]
                metal,
            }),
        )
    } else {
        (tape.backward(&loss)?, None)
    };
    prof.end("backward", None);
    let mut g: Vec<Tensor<f32>> = Vec::with_capacity(leaves.len());
    for l in &leaves {
        g.push(grads.get(l)?.ok_or("gradient is missing")?.clone());
    }
    prof.end("grad_readout", None);
    let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> = params.iter().zip(g.iter()).collect();
    let updated = opt.step(&pairs)?;
    prof.end("adamw_update", None);
    let loss_value = loss.to_tensor().get(&[]).ok_or("loss is not a scalar")?;
    drop(grads);
    drop((loss, logits, mask, leaves));
    drop(tape);
    prof.end("teardown", None);
    *params = updated;
    zero_row0(&mut params[0])?;
    prof.end("pad_zero", None);
    Ok(StepOut {
        loss: loss_value,
        step_us: t_start.elapsed().as_secs_f64() * 1e6,
        sections: prof.acc,
        bd,
    })
}

fn zero_row0(emb: &mut Tensor<f32>) -> Result<(), Err> {
    let mut v = emb
        .as_slice()
        .ok_or("embedding is not contiguous")?
        .to_vec();
    v[..EMB].iter_mut().for_each(|x| *x = 0.0);
    *emb = Tensor::from_slice(&v, &[VOCAB, EMB])?;
    Ok(())
}

fn predict(device: Device, params: &[Tensor<f32>], data: &Data) -> Result<Vec<usize>, Err> {
    let n = data.val_ids.len() / data.t_val;
    let mut out = Vec::with_capacity(n);
    let mut prof = Prof::new(false);
    for start in (0..n).step_by(BATCH) {
        let rows: Vec<usize> = (start..(start + BATCH).min(n)).collect();
        let (ids, mask_t) = gather(&data.val_ids, data.t_val, &rows)?;
        let tape = fandhe_ai::tape_for(device)?;
        let leaves: Vec<Var<'_>> = params.iter().map(|p| tape.var_no_grad(p)).collect();
        let mask = tape.var_no_grad(&mask_t);
        let logits = forward(&leaves, &ids, &mask, 0.0, false, &mut prof)?.to_tensor();
        let v = logits.as_slice().ok_or("logits are not contiguous")?;
        for row in v.as_chunks::<CLASSES>().0 {
            // 同点は先頭側（numpy argmax と同じ）
            let mut best = 0;
            for (j, x) in row.iter().enumerate() {
                if *x > row[best] {
                    best = j;
                }
            }
            out.push(best);
        }
    }
    Ok(out)
}

fn dev_name(device: Device) -> &'static str {
    match device {
        Device::Cpu => "cpu",
        #[cfg(target_os = "macos")]
        Device::Metal => "metal",
        _ => "cuda",
    }
}

fn arg<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
}

/// profile の (steps, warmup, warmup + steps)。0 回の計測と合計の溢れは出力を作る前に拒む。
fn profile_counts(args: &[String]) -> Result<(usize, usize, usize), Err> {
    let steps: usize = arg(args, "--steps").unwrap_or("70").parse()?;
    if steps == 0 {
        return Err("--steps must be at least 1".into());
    }
    let warmup: usize = arg(args, "--warmup").unwrap_or("10").parse()?;
    let total = warmup
        .checked_add(steps)
        .ok_or("--warmup + --steps overflows")?;
    Ok((steps, warmup, total))
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[(v.len() - 1) / 2]
}

fn main() -> Result<(), Err> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).ok_or("mode")?.clone();
    if mode != "train" && mode != "profile" {
        return Err(format!("unknown mode: {mode} (expected train or profile)").into());
    }
    let dir = arg(&args, "--data").unwrap_or("data").to_string();
    let device = match arg(&args, "--device").unwrap_or("cpu") {
        "cpu" => Device::Cpu,
        #[cfg(target_os = "macos")]
        "metal" => Device::Metal,
        "cuda" => Device::Cuda(0),
        d => return Err(format!("device {d}").into()),
    };
    let out_path = arg(&args, "--out").ok_or("--out")?.to_string();
    let max_steps: usize = arg(&args, "--max-steps")
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(usize::MAX);
    if max_steps == 0 {
        return Err("--max-steps must be at least 1".into());
    }
    let profile = if mode == "profile" {
        Some(profile_counts(&args)?)
    } else {
        None
    };
    let data = load(&dir)?;
    let n = data.labels.len();
    let lr_cfg = AdamWConfig {
        lr: 1e-3,
        weight_decay: 1e-4,
        ..AdamWConfig::default()
    };
    let mut out = std::fs::File::create(&out_path)?;

    if mode == "train" {
        let seed: u64 = arg(&args, "--seed").ok_or("--seed")?.parse()?;
        let no_dropout = args.iter().any(|a| a == "--no-dropout");
        let order = read_order(&dir, seed, n)?;
        fandhe_ai::manual_seed(seed);
        let mut params = init_params(&dir, seed)?;
        zero_row0(&mut params[0])?;
        let mut opt = AdamW::new(lr_cfg)?.with_bias_correction(false);
        let _ = fandhe_ai::tape_for(device)?; // デバイス初期化を計時の外へ出す
        let dropout = if no_dropout { 0.0 } else { 0.3 };
        let mut losses = Vec::new();
        let t0 = Instant::now();
        'outer: for e in 0..EPOCHS {
            let ord = &order[e * n..(e + 1) * n];
            for chunk in ord.chunks(BATCH) {
                if losses.len() >= max_steps {
                    break 'outer;
                }
                let rows = chunk.to_vec();
                let r = train_step(
                    device,
                    &mut params,
                    &mut opt,
                    &data,
                    &rows,
                    dropout,
                    false,
                    false,
                )?;
                if !r.loss.is_finite() {
                    return Err("loss became non-finite".into());
                }
                losses.push(r.loss);
            }
        }
        let train_s = t0.elapsed().as_secs_f64();
        let pred = predict(device, &params, &data)?;
        let dev = dev_name(device);
        let ls: Vec<String> = losses.iter().take(14).map(|l| format!("{l}")).collect();
        writeln!(
            out,
            "{{\"impl\":\"fandhe-ai-0.17.2-{dev}\",\"seed\":{seed},\"train_seconds\":{train_s},\"steps\":{},\"no_dropout\":{no_dropout},\"losses_first14\":[{}],\"loss_last\":{},\"pred\":{:?}}}",
            losses.len(),
            ls.join(","),
            losses.last().map_or("null".into(), |l| l.to_string()),
            pred
        )?;
        return Ok(());
    }

    // profile: seed 42 の並びで warmup の後 steps 回。層 0（計時のみ）→ 層 A（区間）→ 層 d（逆伝播内訳）を同じ step 列で順に測る。
    let (steps, warmup, total) = profile.ok_or("profile counts")?;
    let order = read_order(&dir, 42, n)?;
    let batches: Vec<Vec<usize>> = (0..EPOCHS)
        .flat_map(|e| {
            order[e * n..(e + 1) * n]
                .chunks(BATCH)
                .map(|c| c.to_vec())
                .collect::<Vec<_>>()
        })
        .filter(|b: &Vec<usize>| b.len() == BATCH)
        .collect();
    if batches.is_empty() {
        return Err(format!("profile needs at least {BATCH} training rows").into());
    }
    let dev = dev_name(device);
    for layer in ["0", "a", "d"] {
        fandhe_ai::manual_seed(42);
        let mut params = init_params(&dir, 42)?;
        zero_row0(&mut params[0])?;
        let mut opt = AdamW::new(lr_cfg)?.with_bias_correction(false);
        let mut times = Vec::new();
        let mut secs: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
        let mut bds = Vec::new();
        for s in 0..total {
            let r = train_step(
                device,
                &mut params,
                &mut opt,
                &data,
                &batches[s % batches.len()],
                0.3,
                layer == "a",
                layer == "d",
            )?;
            if s >= warmup {
                times.push(r.step_us);
                for (k, v) in r.sections {
                    secs.entry(k).or_default().push(v);
                }
                if let Some(b) = r.bd {
                    bds.push(b);
                }
            }
        }
        let sec_json: Vec<String> = secs
            .into_iter()
            .map(|(k, v)| format!("\"{k}\":{:.1}", median(v)))
            .collect();
        write!(
            out,
            "{{\"layer\":\"{layer}\",\"device\":\"{dev}\",\"seq_len\":{},\"steps\":{steps},\"step_us_median\":{:.1},\"sections_us_median\":{{{}}}",
            data.t,
            median(times),
            sec_json.join(",")
        )?;
        if layer == "d" {
            write!(out, ",{}", bd_json(&bds))?;
        }
        writeln!(out, "}}")?;
    }
    Ok(())
}

fn inner_json(items: &[&DiagTimerSnapshot]) -> String {
    let mut parts = Vec::new();
    for k in DiagKind::ALL {
        let i = k as usize;
        let us = median(items.iter().map(|d| d.ns[i] as f64 / 1e3).collect());
        let c = median(items.iter().map(|d| d.count[i] as f64).collect());
        if us > 0.0 || c > 0.0 {
            parts.push(format!(
                "\"{}\":{{\"us\":{us:.1},\"count\":{c:.0}}}",
                k.name()
            ));
        }
    }
    parts.join(",")
}

fn bd_json(steps: &[BdStep]) -> String {
    let mut phases = Vec::new();
    for ph in BackwardPhase::ALL {
        let i = ph as usize;
        let us = median(
            steps
                .iter()
                .map(|s| s.snap.phase_ns[i] as f64 / 1e3)
                .collect(),
        );
        let inner: Vec<&DiagTimerSnapshot> = steps.iter().map(|s| &s.snap.phase_inner[i]).collect();
        phases.push(format!(
            "\"{}\":{{\"us\":{us:.1},\"inner\":{{{}}}}}",
            ph.name(),
            inner_json(&inner)
        ));
    }
    let mut labels: Vec<String> = Vec::new();
    for st in steps {
        for l in &st.snap.vjp_by_label {
            if !labels.contains(&l.label) {
                labels.push(l.label.clone());
            }
        }
    }
    let vjp: Vec<String> = labels
        .iter()
        .map(|lab| {
            let us = median(
                steps
                    .iter()
                    .map(|s| {
                        s.snap
                            .vjp_by_label
                            .iter()
                            .find(|x| &x.label == lab)
                            .map_or(0.0, |x| x.ns as f64 / 1e3)
                    })
                    .collect(),
            );
            format!("\"{lab}\":{us:.1}")
        })
        .collect();
    let total_inner: Vec<&DiagTimerSnapshot> = steps.iter().map(|s| &s.snap.total_inner).collect();
    format!(
        "\"backward_wall_us\":{:.1},\"total_inner\":{{{}}},\"phases\":{{{}}},\"vjp_by_label_us\":{{{}}}{}",
        median(steps.iter().map(|s| s.backward_us).collect()),
        inner_json(&total_inner),
        phases.join(","),
        vjp.join(","),
        metal_json(steps)
    )
}

#[cfg(target_os = "macos")]
fn metal_json(steps: &[BdStep]) -> String {
    let m = |f: fn(&fandhe_ai_backend_metal::fixed_cost_diag::FixedCostCountersSnapshot) -> u64| {
        median(steps.iter().map(|s| f(&s.metal) as f64).collect())
    };
    format!(
        ",\"metal_counters\":{{\"host_uploads\":{:.0},\"upload_bytes\":{:.0},\"host_downloads\":{:.0},\"download_bytes\":{:.0}}}",
        m(|c| c.host_uploads),
        m(|c| c.upload_bytes),
        m(|c| c.host_downloads),
        m(|c| c.download_bytes)
    )
}

#[cfg(not(target_os = "macos"))]
fn metal_json(_: &[BdStep]) -> String {
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn profile_rejects_zero_steps() {
        let e = profile_counts(&args(&["c3trial", "profile", "--steps", "0"])).unwrap_err();
        assert_eq!(e.to_string(), "--steps must be at least 1");
    }

    #[test]
    fn profile_rejects_overflowing_total() {
        let a = args(&[
            "c3trial",
            "profile",
            "--warmup",
            "18446744073709551615",
            "--steps",
            "1",
        ]);
        let e = profile_counts(&a).unwrap_err();
        assert_eq!(e.to_string(), "--warmup + --steps overflows");
    }

    #[test]
    fn profile_counts_defaults() {
        assert_eq!(
            profile_counts(&args(&["c3trial", "profile"])).unwrap(),
            (70, 10, 80)
        );
    }
}
