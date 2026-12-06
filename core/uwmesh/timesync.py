"""Layer 2 - underwater time sync by two-way time-of-flight (no GPS, no ns hardware clocks).

Physical clocks at nodes are cheap oscillators (tens of ppm). Instead of nanosecond hardware
sync we (1) exchange timestamped packets, (2) remove propagation delay using a sound-speed
profile, (3) fit offset + skew by least squares over many exchanges, and (4) hold over between
rare check-ins. Needed accuracy is ~ms (alert ordering / TDOA), not ns.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import random

@dataclass
class HardwareClock:
    """True time t -> local reading = (1+skew)*t + offset + jitter."""
    skew_ppm: float = 20.0
    offset_s: float = 0.0
    jitter_s: float = 50e-6

    def read(self, t_true: float, rng: random.Random | None = None) -> float:
        j = (rng.gauss(0, self.jitter_s) if rng else 0.0)
        return (1 + self.skew_ppm * 1e-6) * t_true + self.offset_s + j

def two_way_exchange(a: HardwareClock, b: HardwareClock, t_true: float, range_m: float,
                     c_mps: float, turnaround_s: float, rng: random.Random):
    """A sends at T1(A), B receives T2(B), B replies T3(B), A receives T4(A)."""
    d = range_m / c_mps
    t1 = a.read(t_true, rng)
    t2 = b.read(t_true + d, rng)
    t3 = b.read(t_true + d + turnaround_s, rng)
    t4 = a.read(t_true + 2 * d + turnaround_s, rng)
    return t1, t2, t3, t4

def offset_and_delay(t1: float, t2: float, t3: float, t4: float):
    """Classic NTP math. Returns (offset of B relative to A, one-way delay). Floats - no u64 underflow."""
    delay = ((t4 - t1) - (t3 - t2)) / 2.0
    offset = ((t2 - t1) + (t3 - t4)) / 2.0
    return offset, delay

def range_from_delay(delay_s: float, c_mps: float) -> float:
    return delay_s * c_mps

@dataclass
class ClockEstimator:
    """Least-squares fit offset(t) = o0 + skew*(t - t0) from successive exchanges."""
    samples: list = field(default_factory=list)   # (local_time_A, offset)
    max_samples: int = 24

    def add(self, local_time: float, offset: float):
        self.samples.append((local_time, offset))
        if len(self.samples) > self.max_samples:
            self.samples.pop(0)

    def fit(self):
        n = len(self.samples)
        if n == 0:
            return 0.0, 0.0, 0.0
        t0 = self.samples[-1][0]
        if n == 1:
            return self.samples[0][1], 0.0, t0
        xs = [s[0] - t0 for s in self.samples]
        ys = [s[1] for s in self.samples]
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else 0.0
        return my - slope * mx, slope, t0       # offset at t0, skew, reference time

    def predict_offset(self, local_time: float) -> float:
        o0, skew, t0 = self.fit()
        return o0 + skew * (local_time - t0)

def holdover_error_s(skew_residual_ppm: float, hours: float) -> float:
    return skew_residual_ppm * 1e-6 * hours * 3600.0

if __name__ == "__main__":
    rng = random.Random(1)
    A, B = HardwareClock(0.0, 0.0), HardwareClock(35.0, 0.8)
    est, c, rng_m = ClockEstimator(), 1490.0, 6000.0
    for k in range(12):
        t = 600.0 * k
        T = two_way_exchange(A, B, t, rng_m, c, 0.5, rng)
        off, dly = offset_and_delay(*T)
        est.add(T[0], off)
    print(f"range est: {range_from_delay(dly, c):.1f} m (true {rng_m}), skew est {est.fit()[1]*1e6:.1f} ppm (true 35)")
