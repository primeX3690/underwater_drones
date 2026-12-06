// firmware/src/dsp/fft.rs - in-place iterative radix-2 complex FFT (f32).
// Twiddles are computed per stage in f64 and rounded to f32. On a target without enough RAM/time for sin_cos,
// replace them with a const table (same values).

pub fn fft(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    assert!(n.is_power_of_two() && im.len() == n, "FFT length must be a power of two");
    // bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let ang = sign * 2.0 * std::f64::consts::PI / (len as f64);
        for k in 0..half {
            let (s, c) = (ang * k as f64).sin_cos();
            let (wr, wi) = (c as f32, s as f32);
            let mut i = k;
            while i < n {
                let j2 = i + half;
                let tr = re[j2] * wr - im[j2] * wi;
                let ti = re[j2] * wi + im[j2] * wr;
                re[j2] = re[i] - tr;
                im[j2] = im[i] - ti;
                re[i] += tr;
                im[i] += ti;
                i += len;
            }
        }
        len <<= 1;
    }
    if inverse {
        let s = 1.0f32 / n as f32;
        for v in re.iter_mut() {
            *v *= s;
        }
        for v in im.iter_mut() {
            *v *= s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn impulse_and_roundtrip() {
        let mut re = vec![0f32; 16];
        let mut im = vec![0f32; 16];
        re[0] = 1.0;
        fft(&mut re, &mut im, false);
        for k in 0..16 {
            assert!((re[k] - 1.0).abs() < 1e-6 && im[k].abs() < 1e-6);
        }
        let mut a: Vec<f32> = (0..64).map(|i| ((i * 7 % 13) as f32) - 6.0).collect();
        let orig = a.clone();
        let mut b = vec![0f32; 64];
        fft(&mut a, &mut b, false);
        fft(&mut a, &mut b, true);
        for i in 0..64 {
            assert!((a[i] - orig[i]).abs() < 1e-4);
        }
    }
    #[test]
    fn sine_peaks_in_right_bin() {
        let n = 256;
        let mut re: Vec<f32> = (0..n).map(|i| (2.0 * std::f32::consts::PI * 10.0 * i as f32 / n as f32).sin()).collect();
        let mut im = vec![0f32; n];
        fft(&mut re, &mut im, false);
        let mut best = 1;
        for k in 1..n / 2 {
            if re[k] * re[k] + im[k] * im[k] > re[best] * re[best] + im[best] * im[best] {
                best = k;
            }
        }
        assert_eq!(best, 10);
    }
}
