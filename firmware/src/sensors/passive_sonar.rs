// firmware/src/sensors/passive_sonar.rs
// Passive hydrophone front-end. The node NEVER drives a transducer here (stealth).
// `DspHydrophone` turns an 8 s sample window (16384 samples @ 2048 Hz) into the 10 classifier features with the real
// DSP in crate::dsp. On hardware the samples come from the ADC DMA buffer; the host build replays recorded windows
// (firmware/test_data/*.f32, produced by the Python reference generator) so the full chain runs end to end.
use crate::dsp::features::{extract, N};
use crate::ai_inference::edge_classifier::Features;

pub trait SampleSource {
    /// Next 8 s window of hydrophone samples (length N).
    fn next_samples(&mut self) -> Vec<f32>;
}

pub trait FeatureSource {
    fn next_window(&mut self) -> Features;
}

fn load(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Replays ambient noise, with a submarine pass during windows [pass_start, pass_start + pass_len).
pub struct ReplayAdc {
    ambient: Vec<f32>,
    sub: Vec<f32>,
    window: u32,
    pass_start: u32,
    pass_len: u32,
}

impl ReplayAdc {
    pub fn new(pass_start: u32, pass_len: u32) -> Self {
        let ambient = load(include_bytes!("../../test_data/sig_ambient.f32"));
        let sub = load(include_bytes!("../../test_data/sig_sub.f32"));
        assert_eq!(ambient.len(), N);
        assert_eq!(sub.len(), N);
        Self { ambient, sub, window: 0, pass_start, pass_len }
    }
}

impl SampleSource for ReplayAdc {
    fn next_samples(&mut self) -> Vec<f32> {
        let w = self.window;
        self.window += 1;
        if w >= self.pass_start && w < self.pass_start + self.pass_len {
            self.sub.clone()
        } else {
            self.ambient.clone()
        }
    }
}

pub struct DspHydrophone<S: SampleSource> {
    adc: S,
}

impl<S: SampleSource> DspHydrophone<S> {
    pub fn new(adc: S) -> Self {
        Self { adc }
    }
}

impl<S: SampleSource> FeatureSource for DspHydrophone<S> {
    fn next_window(&mut self) -> Features {
        let x = self.adc.next_samples();
        extract(&x).expect("ADC window must be 16384 samples")
    }
}
