// Hydrophone DSP: radix-2 FFT + the 10 features the edge classifier expects.
// Mirrors core/uwmesh/edge_ai.py::features (float64 reference) and core/uwmesh/dsp_ref_f32.py (float32 mirror of this code).
pub mod features;
pub mod fft;
#[cfg(test)]
mod kat_tests;
