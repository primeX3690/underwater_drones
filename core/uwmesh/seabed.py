"""Layer 12 - depth rating, pressure alerts and seabed terrain following (constant altitude)."""
from __future__ import annotations
import math, random
from .glider import pressure_bar, bar_to_psi, GliderSpec

def seabed_profile(x_m: float) -> float:
    """Synthetic shelf-edge bathymetry: 120 m shelf -> slope -> 260 m with a ridge up to ~190 m and a trench to 320 m."""
    base = 120 + 140 * (1 / (1 + math.exp(-(x_m - 9000) / 1800)))
    ridge = -55 * math.exp(-((x_m - 14000) / 700) ** 2)
    trench = 60 * math.exp(-((x_m - 18500) / 500) ** 2)
    return base + ridge + trench

def follow_terrain(spec: GliderSpec | None = None, length_m=22000.0, altitude_m=12.0, speed_ms=0.5, dt=2.0, seed=1):
    """PD altitude controller on pitch/buoyancy trim (vertical speed limited), noisy altimeter, depth alerts."""
    s = spec or GliderSpec(); rng = random.Random(seed)
    x, depth, vz = 0.0, 100.0, 0.0
    vz_max = 0.15; kp, kd = 0.06, 0.5
    log, alerts = [], []
    prev_alt = None; rating_warn = s.op_depth_m[1]; rating_crit = 0.9 * s.max_depth_m
    state = "OK"
    while x < length_m:
        floor = seabed_profile(x)
        alt = floor - depth + rng.gauss(0, 0.3)                  # altimeter reading
        # look-ahead: command altitude relative to terrain 60 s ahead
        ahead = seabed_profile(x + speed_ms * 60) - floor
        err = (alt - altitude_m) - 0.5 * max(0.0, ahead)        # positive err = too high -> descend
        d_err = 0.0 if prev_alt is None else (alt - prev_alt) / dt
        cmd = max(-vz_max, min(vz_max, kp * err + kd * d_err * 0.0 + 0.02 * err))
        vz += (cmd - vz) * 0.2
        depth += vz * dt; x += speed_ms * dt; prev_alt = alt
        p = pressure_bar(depth)
        new_state = "CRITICAL" if depth > rating_crit else "WARNING" if depth > rating_warn else "OK"
        if new_state != state:
            alerts.append(dict(x_m=x, depth_m=depth, pressure_bar=p, state=new_state)); state = new_state
        log.append((x, floor, depth, floor - depth, p))
    alts = [r[3] for r in log]
    return dict(log=log, alerts=alerts, mean_alt=sum(alts) / len(alts), min_alt=min(alts),
                max_depth=max(r[2] for r in log), max_pressure_bar=max(r[4] for r in log),
                rms_err=math.sqrt(sum((a - altitude_m) ** 2 for a in alts) / len(alts)))

if __name__ == "__main__":
    r = follow_terrain()
    print(f"mean altitude {r['mean_alt']:.1f} m (target 12), min {r['min_alt']:.1f} m, max depth {r['max_depth']:.0f} m = {r['max_pressure_bar']:.1f} bar ({bar_to_psi(r['max_pressure_bar']):.0f} psi)")
    for a in r["alerts"]: print(a)
