//! Scores are floats where they are measured and integers in the model. The rules only compare a score with thresholds,
//! so any mapping that keeps each such comparison is exact. The model's own numbers stay where they are: 0.6 (the
//! recovery floor) is 600 and 1.0 is 1000; the configured thresholds get codes between, and a score gets the code of the
//! threshold it equals, or one just above the highest threshold below it.

const FIXED: [(f64, u64); 3] = [(0.0, 0), (0.6, 600), (1.0, 1000)];
const MAX_THRESHOLDS: usize = 64;

#[derive(Clone, Debug)]
pub struct Scale {
    /// Ascending, with ascending codes at least two apart.
    marks: Vec<(f64, u64)>,
}

fn unit(x: f64) -> bool {
    (0.0..=1.0).contains(&x)
}

impl Scale {
    /// `None` for a threshold outside 0..=1 (NaN included), or more of them than there is room for.
    pub fn new(thresholds: &[f64]) -> Option<Scale> {
        if thresholds.len() > MAX_THRESHOLDS || !thresholds.iter().all(|&t| unit(t)) {
            return None;
        }
        let mut marks = FIXED.to_vec();
        for span in FIXED.windows(2) {
            let ((lo, lo_code), (hi, hi_code)) = (span[0], span[1]);
            let mut inside: Vec<f64> = thresholds.iter().copied().filter(|&t| t > lo && t < hi).collect();
            inside.sort_by(f64::total_cmp);
            inside.dedup();
            let step = (hi_code - lo_code) / (inside.len() as u64 + 1);
            marks.extend(inside.into_iter().zip((1..).map(|i| lo_code + i * step)));
        }
        marks.sort_by(|a, b| a.0.total_cmp(&b.0));
        Some(Scale { marks })
    }

    /// `None` for a value outside 0..=1.
    pub fn code(&self, x: f64) -> Option<u64> {
        if !unit(x) {
            return None;
        }
        let (mark, code) = *self.marks.iter().rev().find(|(m, _)| *m <= x)?;
        Some(if mark == x { code } else { code + 1 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_comparison_with_a_threshold_is_kept() {
        let thresholds = [0.15, 0.150_000_000_000_000_02, 0.05, 0.9, 0.6];
        let scale = Scale::new(&thresholds).unwrap();
        let mut values = vec![0.0, 1.0, 0.6, 0.7, 0.149_999_999_999_999_99, 0.3];
        for t in thresholds {
            values.extend([t, f64::from_bits(t.to_bits() - 1), f64::from_bits(t.to_bits() + 1)]);
        }
        for &x in &values {
            for &t in thresholds.iter().chain(&[0.0, 0.6, 1.0]) {
                let (a, b) = (scale.code(x).unwrap(), scale.code(t).unwrap());
                assert_eq!(a.cmp(&b), x.total_cmp(&t), "{x} against {t}");
            }
        }
        assert!(scale.code(1.000_001).is_none() && scale.code(f64::NAN).is_none());
        assert!(Scale::new(&[1.5]).is_none());
    }
}
