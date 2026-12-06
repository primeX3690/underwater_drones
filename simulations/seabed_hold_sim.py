"""Monte Carlo seabed hold assessment using ballast, quadratic drag, and friction."""
import numpy as np

RHO, CD, AREA = 1025.0, 1.0, 0.10


def run(trials=20000, weight_in_water_n=100.0, mu=0.4, seed=0, storm_prob=0.02):
    if trials <= 0 or weight_in_water_n < 0.0 or mu < 0.0 or not 0.0 <= storm_prob <= 1.0:
        raise ValueError("trials must be positive; force, friction, and storm probability must be valid")
    rng = np.random.default_rng(seed)
    current = np.abs(rng.lognormal(mean=np.log(0.08), sigma=0.6, size=trials))
    storm = rng.random(trials) < storm_prob
    current[storm] = rng.uniform(0.4, 1.2, size=storm.sum())
    drag = 0.5 * RHO * CD * AREA * current ** 2
    holds = drag <= mu * weight_in_water_n
    return holds.mean(), np.percentile(current, 99), int((~holds).sum())


if __name__ == "__main__":
    for weight in (60.0, 100.0, 200.0):
        held_fraction, p99_current, slips = run(weight_in_water_n=weight)
        print(
            f"weight-in-water {weight:5.0f} N: holds {100 * held_fraction:6.2f}% "
            f"(99th percentile current {p99_current:.2f} m/s, {slips} slip events/20000)"
        )
