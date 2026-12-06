// firmware/src/dsp/features.rs - the 10 hydrophone features (order must match core/uwmesh/edge_ai.py FEATURE_NAMES):
// log_centroid, flatness, tonal_prom_db, log_peak_hz, harmonicity, lowband_ratio, kurtosis(log10), peak_hz_std,
// bb_excess_db, demon_prom_db.
// Window: 8 s at 2048 Hz = 16384 samples. Uses std Vec buffers (host build); on the MCU use static buffers (~200 KB RAM).
use super::fft::fft;

pub const FS: usize = 2048;
pub const N: usize = 16384;
pub const N_FEATURES: usize = 10;

fn hann(m: usize) -> Vec<f32> {
    (0..m)
        .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (m as f64 - 1.0)).cos()) as f32)
        .collect()
}

/// Welch PSD (Hann, 50 % overlap), returns nper/2+1 bins of averaged |X|^2 (+1e-12 like the reference).
fn welch(x: &[f32], nper: usize) -> Vec<f64> {
    let hop = nper / 2;
    let w = hann(nper);
    let bins = nper / 2 + 1;
    let mut acc = vec![0f64; bins];
    let mut nseg = 0usize;
    let mut i = 0usize;
    let mut re = vec![0f32; nper];
    let mut im = vec![0f32; nper];
    while i + nper <= x.len() {
        for k in 0..nper {
            re[k] = x[i + k] * w[k];
            im[k] = 0.0;
        }
        fft(&mut re, &mut im, false);
        for k in 0..bins {
            acc[k] += (re[k] as f64) * (re[k] as f64) + (im[k] as f64) * (im[k] as f64);
        }
        nseg += 1;
        i += hop;
    }
    for v in acc.iter_mut() {
        *v = *v / nseg as f64 + 1e-12;
    }
    acc
}

fn median(a: &[f64]) -> f64 {
    let mut v: Vec<f64> = a.to_vec();
    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn argmax_first(a: &[f64]) -> usize {
    let mut b = 0usize;
    for i in 1..a.len() {
        if a[i] > a[b] {
            b = i; // strict '>' keeps the first maximum, like numpy.argmax
        }
    }
    b
}

pub fn extract(x: &[f32]) -> Option<[f32; N_FEATURES]> {
    if x.len() != N {
        return None;
    }
    let p = welch(x, 1024);
    let df = FS as f64 / 1024.0; // 2 Hz
    // band 5..500 Hz -> bins 3..=250
    let pb: Vec<f64> = (3..=250).map(|k| p[k]).collect();
    let fb: Vec<f64> = (3..=250).map(|k| k as f64 * df).collect();
    let tot: f64 = pb.iter().sum();
    let centroid: f64 = pb.iter().zip(fb.iter()).map(|(a, f)| a * f).sum::<f64>() / tot;
    let mean_p = tot / pb.len() as f64;
    let mean_log: f64 = pb.iter().map(|v| v.ln()).sum::<f64>() / pb.len() as f64;
    let flat = mean_log.exp() / mean_p;
    let k = argmax_first(&pb);
    let lo = if k >= 12 { k - 12 } else { 0 };
    let hi = (k + 13).min(pb.len());
    let prom = 10.0 * (pb[k] / (median(&pb[lo..hi]) + 1e-12)).log10();
    // harmonicity: best comb over f0 = 5.0 .. 79.5 Hz (step 0.5), up to 8 harmonics below 500 Hz
    let mut best = 0f64;
    for step in 0..150 {
        let f0 = 5.0 + 0.5 * step as f64;
        let mut e = 0f64;
        for h in 1..=8 {
            let hs = f0 * h as f64;
            if hs >= 500.0 {
                break;
            }
            let i = (hs / df + 0.5).floor() as usize; // round half up
            let a = if i >= 1 { i - 1 } else { 0 };
            let b = (i + 2).min(p.len());
            let mut m = p[a];
            for q in a..b {
                if p[q] > m {
                    m = p[q];
                }
            }
            e += m;
        }
        let r = e / tot;
        if r > best {
            best = r;
        }
    }
    let num: f64 = p[5..=50].iter().sum();
    let den: f64 = p[5..=500].iter().sum();
    let low = num / den;
    // kurtosis (population)
    let mean_x: f64 = x.iter().map(|v| *v as f64).sum::<f64>() / N as f64;
    let (mut m2, mut m4) = (0f64, 0f64);
    for v in x.iter() {
        let d = *v as f64 - mean_x;
        m2 += d * d;
        m4 += d * d * d * d;
    }
    m2 /= N as f64;
    m4 /= N as f64;
    let kurt = m4 / (m2 * m2 + 1e-12);
    // peak-frequency wobble over 8 one-second windows (5..300 Hz at 4 Hz resolution -> bins 2..=75)
    let mut pks = [0f64; 8];
    for w in 0..8 {
        let p2 = welch(&x[w * FS..(w + 1) * FS], 512);
        let seg = &p2[2..=75];
        pks[w] = (2 + argmax_first(seg)) as f64 * (FS as f64 / 512.0);
    }
    let mpk: f64 = pks.iter().sum::<f64>() / 8.0;
    let pk_std = (pks.iter().map(|v| (v - mpk) * (v - mpk)).sum::<f64>() / 8.0).sqrt();
    // broadband excess: mean(100..800 Hz bins 50..=400) over median(300..900 Hz bins 150..=450)
    let reference = median(&p[150..=450]);
    let meanbb: f64 = p[50..=400].iter().sum::<f64>() / 351.0;
    let bb = 10.0 * (meanbb / (reference + 1e-12) + 1e-12).log10();
    // DEMON: band-pass 100..800 Hz via FFT, envelope = x^2, remove mean, Hann, spectrum, prominence 1..15 Hz (bins 8..=120)
    let mut re = x.to_vec();
    let mut im = vec![0f32; N];
    fft(&mut re, &mut im, false);
    for kk in 0..N {
        let fq = (kk.min(N - kk)) as f64 * (FS as f64 / N as f64);
        if fq < 100.0 || fq > 800.0 {
            re[kk] = 0.0;
            im[kk] = 0.0;
        }
    }
    fft(&mut re, &mut im, true);
    let mut env: Vec<f64> = re.iter().map(|v| (*v as f64) * (*v as f64)).collect();
    let menv: f64 = env.iter().sum::<f64>() / N as f64;
    for v in env.iter_mut() {
        *v -= menv;
    }
    for n in 0..N {
        let wn = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (N as f64 - 1.0)).cos();
        re[n] = (env[n] * wn) as f32;
        im[n] = 0.0;
    }
    fft(&mut re, &mut im, false);
    let e: Vec<f64> = (8..=120).map(|k| (re[k] as f64).powi(2) + (im[k] as f64).powi(2)).collect();
    let emax = e.iter().cloned().fold(f64::MIN, f64::max);
    let demon = 10.0 * (emax / (median(&e) + 1e-12)).log10();
    Some([
        centroid.log10() as f32,
        flat as f32,
        prom as f32,
        fb[k].log10() as f32,
        best as f32,
        low as f32,
        kurt.log10() as f32,
        pk_std as f32,
        bb as f32,
        demon as f32,
    ])
}
