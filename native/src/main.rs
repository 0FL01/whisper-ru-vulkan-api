mod frontend;
mod segmentation;

use anyhow::{Context, Result, anyhow, ensure};
use frontend::{BANDS, Frontend, HOP, WINDOW};
use half::f16;
use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use sentencepiece_rs::SentencePieceProcessor;
use serde::Serialize;
use std::{
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

const MAX_PCM: usize = 100 * 1024 * 1024;
const VAD_WINDOW: usize = 1000;
const VAD_BATCH: usize = 32;
const COLD_UNPACKED_MAX_SAMPLES: usize = 5 * 16_000;
const MODEL_REVISION: &str = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8";

#[derive(Serialize)]
struct TextSegment {
    start: f64,
    end: f64,
    text: String,
}

struct Args {
    bundle: PathBuf,
    lib: PathBuf,
    normalizer: PathBuf,
    optimized: bool,
    always_prepack: bool,
    vad: Option<segmentation::VadOptions>,
    language: [f16; 32],
}
fn args() -> Result<Args> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: asr-once MODEL_DIR ORT_1_32_SO NORMALIZE_PY [--preoptimized [--always-prepack]] [--no-vad] [--language TAG] < audio.pcm";
    let bundle = args.next().context(usage)?.into();
    let lib = args.next().context(usage)?.into();
    let normalizer = args.next().context(usage)?.into();
    let mut optimized = false;
    let mut always_prepack = false;
    let mut vad = segmentation::VadOptions::default();
    let mut no_vad = false;
    let mut language = language_vector("ru-en")?;
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--preoptimized") if !optimized => optimized = true,
            Some("--always-prepack") if !always_prepack => always_prepack = true,
            Some("--no-vad") => no_vad = true,
            Some("--language") => {
                language =
                    language_vector(&args.next().context("missing language")?.to_string_lossy())?
            }
            Some("--threshold") => vad.threshold = number(&mut args)?.clamp(0.0, 1.0),
            Some("--silence-ms") => vad.silence = number(&mut args)?.max(0.0) / 1000.0,
            Some("--speech-ms") => vad.speech = number(&mut args)?.max(0.0) / 1000.0,
            Some("--pad-ms") => vad.pad = number(&mut args)?.max(0.0) / 1000.0,
            _ => return Err(anyhow!(usage)),
        }
    }
    ensure!(!always_prepack || optimized, "{usage}");
    Ok(Args {
        bundle,
        lib,
        normalizer,
        optimized,
        always_prepack,
        vad: (!no_vad).then_some(vad),
        language,
    })
}

fn number(args: &mut impl Iterator<Item = std::ffi::OsString>) -> Result<f64> {
    let text = args.next().context("missing numeric option")?;
    Ok(match text.to_str().context("invalid numeric option")? {
        "nan" => f64::NAN,
        "inf" => f64::INFINITY,
        "-inf" => f64::NEG_INFINITY,
        s => s.parse()?,
    })
}

fn language_vector(tag: &str) -> Result<[f16; 32]> {
    let mut language = [f16::ZERO; 32];
    match tag {
        "ru-en" => language[1..3].fill(f16::from_f32(0.5)),
        "en" => language[2] = f16::ONE,
        "auto" => language[0] = f16::ONE,
        _ => return Err(anyhow!("unsupported language: {tag}")),
    }
    Ok(language)
}

fn report(event: &str) {
    eprintln!("{{\"event\":\"{event}\"}}");
}
fn mark(stage: &str, start: Instant) {
    if std::env::var_os("ASR_ONCE_TIMING").is_some() {
        eprintln!(
            "{{\"stage\":\"{stage}\",\"ms\":{:.3}}}",
            start.elapsed().as_secs_f64() * 1000.0
        );
    }
}

fn session(
    env: &ort::environment::Environment,
    dir: &Path,
    name: &str,
    threads: usize,
    optimized: bool,
    prepack: bool,
) -> Result<Session> {
    let t = Instant::now();
    let opt = if optimized {
        GraphOptimizationLevel::Disable
    } else {
        GraphOptimizationLevel::All
    };
    let s = Session::builder(env)?
        .with_intra_threads(threads)
        .map_err(|e| anyhow!("{e}"))?
        .with_inter_threads(1)
        .map_err(|e| anyhow!("{e}"))?
        .with_optimization_level(opt)
        .map_err(|e| anyhow!("{e}"))?
        .with_config_entry(
            "session.disable_prepacking",
            if prepack { "0" } else { "1" },
        )
        .map_err(|e| anyhow!("{e}"))?
        .with_config_entry("session.force_spinning_stop", "1")
        .map_err(|e| anyhow!("{e}"))?
        .with_config_entry(
            "session.intra_op.allow_spinning",
            if threads > 2 { "1" } else { "0" },
        )
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(dir.join(format!("{name}.onnx")))
        .with_context(|| format!("load {name}"))?;
    mark(name, t);
    Ok(s)
}

fn vad(frontend: &Frontend, sess: &mut Session, audio: &[f32]) -> Result<Vec<f32>> {
    let n = frontend::frames(audio.len());
    let mut probs = Vec::new();
    let mut begin = 0;
    while begin < n {
        let remain = n - begin;
        let (batch, width) = if remain >= VAD_WINDOW {
            ((remain / VAD_WINDOW).min(VAD_BATCH), VAD_WINDOW)
        } else {
            (1, remain)
        };
        let mut batch_feats = Vec::with_capacity(batch * BANDS * width);
        for idx in 0..batch {
            let start = (begin + idx * width) * HOP;
            let end = start + (width - 1) * HOP + WINDOW;
            let (_, features) = frontend.compute(&audio[start..end])?;
            batch_feats.extend(features);
        }
        let result = sess.run(ort::inputs![
            "features" => Tensor::from_array(([batch,BANDS,width],batch_feats))?,
            "lengths" => Tensor::from_array(([batch],vec![width as i64;batch]))?,
        ])?;
        let (_, logits) = result["logits"].try_extract_tensor::<f32>()?;
        probs.extend(logits.iter().map(|x| 1.0 / (1.0 + (-x).exp())));
        begin += batch * width;
    }
    Ok(probs)
}

fn short_single_segment(pieces: &[segmentation::Segment]) -> bool {
    matches!(pieces, [p] if p.end - p.start <= COLD_UNPACKED_MAX_SAMPLES)
}

fn recognize(a: &Args, audio: &[f32]) -> Result<Vec<TextSegment>> {
    if audio.is_empty() || (a.vad.is_some() && audio.len() < WINDOW) {
        return Ok(Vec::new());
    }
    ensure!(
        std::fs::read_to_string(a.bundle.join("revision"))?.trim() == MODEL_REVISION,
        "unexpected model revision"
    );
    ensure!(
        std::fs::read_to_string(a.bundle.join("encoder_precision"))?.trim() == "mixed-attn8",
        "expected mixed-attn8 bundle"
    );
    if a.optimized {
        ensure!(
            std::fs::read_to_string(a.bundle.join("cpu_optimized"))?.trim() == "onnxruntime=1.32.0",
            "--preoptimized expects a bundle from native/prepare.py"
        );
    }
    report("loading");
    let t = Instant::now();
    let env = ort::init_from(&a.lib)?.with_name("asr-once").build()?;
    mark("ort", t);
    ensure!(
        ort::info().contains("1.32.0") || ort::info().contains("fab30a4"),
        "expected pinned ORT 1.32.0: {}",
        ort::info()
    );
    let frontend = Frontend::new();
    let pieces = if let Some(options) = &a.vad {
        let mut v = session(&env, &a.bundle, "vad", 2, false, true)?;
        let t = Instant::now();
        let pieces = segmentation::segments(&vad(&frontend, &mut v, audio)?, audio.len(), options)?;
        mark("vad_infer", t);
        pieces
    } else {
        segmentation::full_context(audio.len())
    };
    if pieces.is_empty() {
        return Ok(Vec::new());
    }
    // A one-shot short segment does not amortize copying and packing every
    // matrix. Multiple segments reuse the packed weights; pack once for them.
    let prepack = !a.optimized || a.always_prepack || !short_single_segment(&pieces);
    if std::env::var_os("ASR_ONCE_TIMING").is_some() {
        eprintln!("{{\"encoder_prepack\":{prepack}}}");
    }
    let mut e = session(&env, &a.bundle, "rnnt_encoder", 8, a.optimized, prepack)?;
    let mut d = session(&env, &a.bundle, "rnnt_advance", 2, false, true)?;
    let tokenizer = SentencePieceProcessor::open(a.bundle.join("rnnt_e2e_tokenizer.model"))
        .map_err(|e| anyhow!("{e}"))?;
    report("recognizing");
    let t = Instant::now();
    let mut decoded = Vec::with_capacity(pieces.len());
    for p in pieces {
        let wave = &audio[p.start..p.end];
        let mut padding = [0.0; WINDOW];
        let wave = if wave.len() < WINDOW {
            padding[..wave.len()].copy_from_slice(wave);
            &padding
        } else {
            wave
        };
        let (frames, features) = frontend.compute(wave)?;
        let features = features.into_iter().map(f16::from_f32).collect::<Vec<_>>();
        let enc = e.run(ort::inputs![
            "audio_signal" => Tensor::from_array(([1,BANDS,frames],features))?,
            "length" => Tensor::from_array(([1],vec![frames as i64]))?,
            "language_vector" => Tensor::from_array(([1,32],a.language.to_vec()))?,
        ])?;
        let adv = d.run(
            ort::inputs!["projected" => &enc["head_outputs"], "lengths" => &enc["encoded_len"]],
        )?;
        let (shape, tokens) = adv["tokens"].try_extract_tensor::<i64>()?;
        ensure!(
            shape.len() == 3 && shape[1..] == [1, 1],
            "unexpected RNN-T output shape: {shape:?}"
        );
        let ids = tokens
            .iter()
            .copied()
            .filter_map(|x| usize::try_from(x).ok())
            .collect::<Vec<_>>();
        let text = tokenizer.decode_ids(&ids).map_err(|e| anyhow!("{e}"))?;
        if !text.is_empty() {
            decoded.push(TextSegment {
                start: p.start_sec,
                end: p.end_sec,
                text,
            });
        }
    }
    mark("infer", t);
    Ok(decoded)
}

fn normalize(helper: &Path, segments: &[TextSegment]) -> Result<Vec<u8>> {
    if segments.is_empty() {
        return Ok(br#"{"text":"","segments":[]}"#.to_vec());
    }
    let input = serde_json::to_vec(segments)?;
    let mut child = Command::new("python3")
        .arg("-B")
        .arg(helper)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let written = child
        .stdin
        .take()
        .context("missing normalizer stdin")?
        .write_all(&input);
    let output = child.wait_with_output()?;
    written?;
    ensure!(
        output.status.success(),
        "dictionary process exited with {}",
        output.status
    );
    Ok(output.stdout)
}

fn run() -> Result<()> {
    let start = Instant::now();
    let a = args()?;
    let mut input = Vec::new();
    io::stdin()
        .take(if a.normalizer == Path::new("-") {
            u64::MAX
        } else {
            (MAX_PCM + 1) as u64
        })
        .read_to_end(&mut input)?;
    ensure!(
        (a.normalizer == Path::new("-") || input.len() <= MAX_PCM) && input.len().is_multiple_of(2),
        "expected <=100 MiB S16_LE PCM"
    );
    let audio = input
        .chunks_exact(2)
        .map(|p| f32::from(i16::from_le_bytes([p[0], p[1]])) / 32768.0)
        .collect::<Vec<_>>();
    drop(input);
    let segments = recognize(&a, &audio)?;
    // HTTP already owns the dictionary; avoid launching a second Python process.
    let result = if a.normalizer == Path::new("-") {
        serde_json::to_vec(&segments)?
    } else {
        normalize(&a.normalizer, &segments)?
    };
    mark("total_before_output", start);
    io::stdout().write_all(&result)?;
    println!();
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!(
                "{}",
                serde_json::json!({"event":"error","message":format!("{e:#}")})
            );
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(samples: usize) -> segmentation::Segment {
        segmentation::Segment {
            start: 0,
            end: samples,
            start_sec: 0.0,
            end_sec: samples as f64 / 16_000.0,
        }
    }

    #[test]
    fn unpacked_path_requires_one_short_speech_segment() {
        assert!(short_single_segment(&[piece(80_000)]));
        assert!(!short_single_segment(&[piece(80_001)]));
        assert!(!short_single_segment(&[piece(16_000), piece(16_000)]));
        assert!(!short_single_segment(&[]));
    }
}
