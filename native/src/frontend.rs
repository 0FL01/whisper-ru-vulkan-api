//! 16 kHz log-mel frontend; coefficient source: gigastt 6e1769d (see LICENSE-gigastt).
use anyhow::Result;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub const WINDOW: usize = 320;
pub const HOP: usize = 160;
pub const BANDS: usize = 64;
const BINS: usize = WINDOW / 2 + 1;
const COEFFICIENTS: &[u8; (WINDOW + BANDS * BINS) * 4] = include_bytes!("frontend.f32le");

pub struct Frontend {
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    mel: Vec<(usize, Vec<f32>)>,
}

impl Frontend {
    pub fn new() -> Self {
        let coeff = COEFFICIENTS
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect::<Vec<_>>();
        let mel = coeff[WINDOW..]
            .chunks_exact(BINS)
            .map(|row| {
                let start = row.iter().position(|&w| w != 0.0).unwrap();
                let end = row.iter().rposition(|&w| w != 0.0).unwrap();
                (start, row[start..=end].to_vec())
            })
            .collect();
        Self {
            fft: RealFftPlanner::new().plan_fft_forward(WINDOW),
            window: coeff[..WINDOW].to_vec(),
            mel,
        }
    }

    pub fn compute(&self, audio: &[f32]) -> Result<(usize, Vec<f32>)> {
        let frames = frames(audio.len());
        let mut features = vec![0.0; BANDS * frames];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = [0.0; BINS];
        for (frame, wave) in audio.windows(WINDOW).step_by(HOP).enumerate() {
            for (dst, (x, w)) in input.iter_mut().zip(wave.iter().zip(&self.window)) {
                *dst = x * w;
            }
            self.fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)?;
            for (dst, bin) in power.iter_mut().zip(&spectrum) {
                *dst = bin.norm_sqr();
            }
            for (i, (start, weights)) in self.mel.iter().enumerate() {
                let energy = weights
                    .iter()
                    .zip(&power[*start..])
                    .map(|(a, b)| a * b)
                    .sum::<f32>();
                features[i * frames + frame] = energy.clamp(1e-9, 1e9).ln();
            }
        }
        Ok((frames, features))
    }
}

pub fn frames(samples: usize) -> usize {
    samples.checked_sub(WINDOW).map_or(0, |n| n / HOP + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_grid_without_center_padding() {
        assert_eq!(
            [0, 319, 320, 479, 480, 16000].map(frames),
            [0, 0, 1, 1, 2, 99]
        );
    }

    #[test]
    fn silence_uses_log_floor() {
        let (count, features) = Frontend::new().compute(&[0.0; 640]).unwrap();
        assert_eq!(features.len(), count * BANDS);
        assert!(features.iter().all(|&x| x == 1e-9f32.ln()));
    }
}
