//! Adapted from gigastt 6e1769d (MIT); thresholds match this repository.

use anyhow::{Context, Result, ensure};

const RATE: usize = 16_000;
const STEP_SECONDS: f64 = 0.04;
const MAX_SEGMENT_SAMPLES: usize = 30 * RATE;

pub struct Segment {
    pub start: usize,
    pub end: usize,
    pub start_sec: f64,
    pub end_sec: f64,
}

pub const MAX_SEGMENT_SECONDS: f64 = 30.0;

pub struct VadOptions {
    pub threshold: f64,
    pub silence: f64,
    pub speech: f64,
    pub pad: f64,
}

impl Default for VadOptions {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            silence: 0.1,
            speech: 0.25,
            pad: 0.03,
        }
    }
}

pub(super) fn speech_intervals(
    probs: &[f32],
    duration: f64,
    options: &VadOptions,
) -> Vec<(f64, f64)> {
    let silence_steps = (options.silence / STEP_SECONDS - 1e-9).ceil() as usize;
    let steps_per_sec = 1.0 / STEP_SECONDS;
    let mut speech = Vec::new();
    let mut start = None;
    let mut pending_end = None;

    for (step, &p) in probs.iter().enumerate() {
        // The author widens float32 via Python ndarray.tolist before comparison.
        let p = f64::from(p);
        if p >= options.threshold {
            pending_end = None;
            start.get_or_insert(step);
            continue;
        }
        if p < (options.threshold - 0.15).max(0.0)
            && let Some(first) = start
        {
            let last = *pending_end.get_or_insert(step);
            if step - last + 1 >= silence_steps {
                if (last - first) as f64 * STEP_SECONDS > options.speech {
                    speech.push((first as f64 / steps_per_sec, last as f64 / steps_per_sec));
                }
                start = None;
                pending_end = None;
            }
        }
    }
    if let Some(first) = start {
        let first = first as f64 / steps_per_sec;
        if duration - first > options.speech {
            speech.push((first, duration));
        }
    }
    speech
}

fn min_probability_cuts(
    start: f64,
    end: f64,
    probs: &[f32],
    limit: f64,
    cuts: &mut Vec<f64>,
) -> Result<()> {
    let steps_per_sec = 1.0 / STEP_SECONDS;
    let margin = 0.1 * MAX_SEGMENT_SECONDS;
    if end - start <= limit {
        return Ok(());
    }
    let parts = ((end - start) / limit).ceil();
    let lo = ((start + margin) * steps_per_sec - 1e-9).ceil() as usize;
    let hi = ((end - margin) * steps_per_sec - 1e-9).ceil() as usize;
    let mut minimum: Option<(usize, f32)> = None;
    for step in lo..hi {
        let at = step as f64 / steps_per_sec;
        if ((at - start) / limit).ceil() + ((end - at) / limit).ceil() != parts {
            continue;
        }
        let p = *probs
            .get(step)
            .context("VAD cut outside the probability grid")?;
        if minimum.is_none_or(|(_, best)| p < best) {
            minimum = Some((step, p));
        }
    }
    if let Some((step, _)) = minimum {
        let at = step as f64 / steps_per_sec;
        min_probability_cuts(start, at, probs, limit, cuts)?;
        cuts.push(at);
        min_probability_cuts(at, end, probs, limit, cuts)?;
    } else {
        cuts.extend((1..parts as usize).map(|q| start + (end - start) * q as f64 / parts));
    }
    Ok(())
}

pub(super) fn segments(
    probs: &[f32],
    samples: usize,
    options: &VadOptions,
) -> Result<Vec<Segment>> {
    ensure!(
        probs.iter().all(|p| (0.0..=1.0).contains(p)),
        "invalid VAD probability"
    );
    let duration = samples as f64 / RATE as f64;
    let gap = options.silence.min(1.0);
    let pad = options.pad.min(2.0);
    let limit = MAX_SEGMENT_SECONDS - (2.0 * pad).max(gap) - 1e-3;
    let mut unmerged = Vec::new();
    for (start, end) in speech_intervals(probs, duration, options) {
        let mut cuts = Vec::new();
        min_probability_cuts(start, end, probs, limit, &mut cuts)?;
        let mut previous = start;
        for cut in cuts.into_iter().chain([end]) {
            unmerged.push((previous, cut));
            previous = cut;
        }
    }

    let mut groups: Vec<(usize, usize)> = Vec::new();
    for q in 0..unmerged.len() {
        if let Some((_, last)) = groups.last_mut()
            && unmerged[q].0 - unmerged[*last].1 <= gap + 1e-9
        {
            *last = q;
        } else {
            groups.push((q, q));
        }
    }

    let mut plan: Vec<Segment> = Vec::new();
    let mut add = |start: f64, end: f64| -> Result<()> {
        let (start_sec, end_sec) = (start, end);
        let start = (start * RATE as f64).round_ties_even() as usize;
        let end = (end * RATE as f64).round_ties_even() as usize;
        ensure!(
            start < end && end <= samples && end - start <= MAX_SEGMENT_SAMPLES,
            "VAD segment is outside source or exceeds 30 seconds"
        );
        plan.push(Segment {
            start,
            end,
            start_sec,
            end_sec,
        });
        Ok(())
    };
    for (i, j) in groups {
        let mut start = (unmerged[i].0 - pad).max(0.0);
        let end = (unmerged[j].1 + pad).min(duration);
        let mut k = i;
        while end - start > MAX_SEGMENT_SECONDS + 1e-9 {
            // Match the author's tuple-max: pause, midpoint, then later index.
            let mut best: Option<(f64, f64, usize)> = None;
            for m in k..j {
                let left = unmerged[m].1;
                let right = unmerged[m + 1].0;
                let middle = (left + right) / 2.0;
                if middle - start > MAX_SEGMENT_SECONDS + 1e-9 {
                    break;
                }
                let item = (right - left, middle, m);
                if best.is_none_or(|b| item > b) {
                    best = Some(item);
                }
            }
            let (_, middle, m) = best.context("no duration-safe VAD split")?;
            add(start, middle)?;
            (start, k) = (middle, m + 1);
        }
        add(start, end)?;
    }
    Ok(plan)
}

pub fn full_context(samples: usize) -> Vec<Segment> {
    (0..samples)
        .step_by(MAX_SEGMENT_SAMPLES)
        .map(|start| {
            let end = (start + MAX_SEGMENT_SAMPLES).min(samples);
            Segment {
                start,
                end,
                start_sec: start as f64 / RATE as f64,
                end_sec: end as f64 / RATE as f64,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_and_sub_threshold_duration_produce_no_segments() {
        assert!(
            segments(&[0.0; 25], RATE, &VadOptions::default())
                .unwrap()
                .is_empty()
        );
        let mut probs = [0.0; 25];
        probs[2..7].fill(0.9);
        assert!(
            segments(&probs, RATE, &VadOptions::default())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn speech_has_source_padding() {
        let mut probs = [0.0; 25];
        probs[3..15].fill(0.9);
        let result = segments(&probs, RATE, &VadOptions::default()).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!((result[0].start, result[0].end), (1_440, 10_080));
    }
}
