// firmware/src/network/time_sync.rs
// Two-way time-of-flight sync. The old version mixed u64 nanoseconds with m/s (distance came out 1e9x off)
// and could panic on unsigned underflow. This one uses f64 seconds and a least-squares skew fit.
// Accuracy needed is milliseconds (alert ordering / TDOA), not nanoseconds.

/// NTP-style math. Returns (offset of peer clock relative to ours, one-way delay), seconds.
pub fn offset_and_delay(t1: f64, t2: f64, t3: f64, t4: f64) -> (f64, f64) {
    let delay = ((t4 - t1) - (t3 - t2)) / 2.0;
    let offset = ((t2 - t1) + (t3 - t4)) / 2.0;
    (offset, delay)
}

pub fn range_m(delay_s: f64, sound_speed_mps: f64) -> f64 {
    delay_s * sound_speed_mps
}

const N: usize = 24;

pub struct UnderwaterClock {
    t: [f64; N], // local times of exchanges
    o: [f64; N], // measured offsets
    n: usize,
}

impl UnderwaterClock {
    pub fn new() -> Self {
        Self { t: [0.0; N], o: [0.0; N], n: 0 }
    }

    pub fn add_exchange(&mut self, local_time: f64, offset: f64) {
        if self.n == N {
            for i in 1..N {
                self.t[i - 1] = self.t[i];
                self.o[i - 1] = self.o[i];
            }
            self.n -= 1;
        }
        self.t[self.n] = local_time;
        self.o[self.n] = offset;
        self.n += 1;
    }

    /// (offset at reference time, skew, reference time)
    pub fn fit(&self) -> (f64, f64, f64) {
        if self.n == 0 {
            return (0.0, 0.0, 0.0);
        }
        let t0 = self.t[self.n - 1];
        if self.n == 1 {
            return (self.o[0], 0.0, t0);
        }
        let nf = self.n as f64;
        let (mut mx, mut my) = (0.0, 0.0);
        for i in 0..self.n {
            mx += self.t[i] - t0;
            my += self.o[i];
        }
        mx /= nf;
        my /= nf;
        let (mut sxx, mut sxy) = (0.0, 0.0);
        for i in 0..self.n {
            let dx = (self.t[i] - t0) - mx;
            sxx += dx * dx;
            sxy += dx * (self.o[i] - my);
        }
        let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
        (my - slope * mx, slope, t0)
    }

    pub fn predicted_offset(&self, local_time: f64) -> f64 {
        let (o0, skew, t0) = self.fit();
        o0 + skew * (local_time - t0)
    }

    /// Our best estimate of network time given our local reading (peer offset = peer - us, so subtract).
    pub fn synchronized_time(&self, local_time: f64) -> f64 {
        local_time - self.predicted_offset(local_time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovers_range_and_offset() {
        // true: delay 4.0 s one-way, peer clock +0.8 s ahead, 0.5 s turnaround
        let (t1, t2, t3, t4) = (100.0, 100.0 + 4.0 + 0.8, 100.0 + 4.0 + 0.5 + 0.8, 100.0 + 8.5);
        let (off, d) = offset_and_delay(t1, t2, t3, t4);
        assert!((off - 0.8).abs() < 1e-9);
        assert!((d - 4.0).abs() < 1e-9);
        assert!((range_m(d, 1490.0) - 5960.0).abs() < 1e-6);
    }
    #[test]
    fn skew_is_estimated() {
        let mut c = UnderwaterClock::new();
        for k in 0..12 {
            let t = 600.0 * k as f64;
            c.add_exchange(t, 0.8 + 35e-6 * t);
        }
        assert!((c.fit().1 - 35e-6).abs() < 1e-9);
    }
}
