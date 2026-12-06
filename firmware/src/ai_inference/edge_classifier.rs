// firmware/src/ai_inference/edge_classifier.rs
// 10 DSP features -> MLP(10-24-12-4) -> softmax. Weights are compiled-in consts (no ONNX runtime on the MCU).
// Feature extraction (Welch PSD, harmonicity, DEMON ...) is defined in core/uwmesh/edge_ai.py::features;
// the hydrophone front-end must produce the same 10 numbers in the same order.
use super::model_weights as w;

pub const N_FEATURES: usize = w::N_IN;
pub const CLASS_AMBIENT: usize = 0;
pub const CLASS_BIOLOGIC: usize = 1;
pub const CLASS_SURFACE_SHIP: usize = 2;
pub const CLASS_SUBMARINE: usize = 3;

pub type Features = [f32; N_FEATURES];
pub type Probs = [f32; 4];

fn dense(input: &[f32], weights: &[f32], bias: &[f32], out: &mut [f32], relu: bool) {
    let n_out = out.len();
    for o in 0..n_out {
        let mut s = bias[o];
        for i in 0..input.len() {
            s += input[i] * weights[i * n_out + o]; // W stored [in][out], row-major
        }
        out[o] = if relu && s < 0.0 { 0.0 } else { s };
    }
}

pub fn infer(f: &Features) -> Probs {
    let mut x = [0f32; N_FEATURES];
    for i in 0..N_FEATURES {
        x[i] = (f[i] - w::MU[i]) / w::SD[i];
    }
    let mut h1 = [0f32; w::L0_OUT];
    let mut h2 = [0f32; w::L1_OUT];
    let mut z = [0f32; w::L2_OUT];
    dense(&x, &w::L0_W, &w::L0_B, &mut h1, true);
    dense(&h1, &w::L1_W, &w::L1_B, &mut h2, true);
    dense(&h2, &w::L2_W, &w::L2_B, &mut z, false);
    let mut m = z[0];
    for v in z.iter() {
        if *v > m {
            m = *v;
        }
    }
    let mut sum = 0f32;
    let mut p = [0f32; 4];
    for i in 0..4 {
        p[i] = (z[i] - m).exp();
        sum += p[i];
    }
    for i in 0..4 {
        p[i] /= sum;
    }
    p
}

/// N-of-M temporal confirmation: alert only if >= 3 of the last 4 windows say "submarine" with p >= 0.80.
/// Kills one-off false alarms and, more importantly, avoids a (non-silent) transmission on noise.
pub struct Confirmer {
    hist: [bool; 4],
    idx: usize,
}

impl Confirmer {
    pub const N: usize = 3;
    pub const P_MIN: f32 = 0.80;
    pub fn new() -> Self {
        Self { hist: [false; 4], idx: 0 }
    }
    pub fn update(&mut self, p: &Probs) -> bool {
        let mut best = 0usize;
        for i in 1..4 {
            if p[i] > p[best] {
                best = i;
            }
        }
        self.hist[self.idx] = best == CLASS_SUBMARINE && p[CLASS_SUBMARINE] >= Self::P_MIN;
        self.idx = (self.idx + 1) % 4;
        self.hist.iter().filter(|b| **b).count() >= Self::N
    }
    pub fn reset(&mut self) {
        self.hist = [false; 4];
        self.idx = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn confirmer_needs_persistence() {
        let mut c = Confirmer::new();
        let p: Probs = [0.0, 0.0, 0.0, 0.95];
        assert!(!c.update(&p));
        assert!(!c.update(&p));
        assert!(c.update(&p));
    }
}
