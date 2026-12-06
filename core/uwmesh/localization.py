"""Layer 13 - GPS-free navigation: dead-reckoning drift, leader-follower cooperative localization, TDOA fixes.

Only the LEADER carries an expensive INS (+ occasional surface GPS). Followers have cheap IMU+DVL dead reckoning and
correct it with two-way acoustic ranges to the leader (known position). Range-only EKF with a heading-bias state.
"""
from __future__ import annotations
import math
import numpy as np

class Follower:
    """True path + dead-reckoned estimate. DVL scale error + gyro/compass heading bias with random walk."""
    def __init__(self, rng, x0, y0, speed=0.5, scale_err=0.006, hdg_bias_deg=1.2, hdg_rw_deg_sqrt_s=0.01):
        self.rng, self.speed = rng, speed
        self.tx, self.ty = x0, y0
        self.ex, self.ey = x0, y0              # estimate
        self.scale = 1 + rng.gauss(0, scale_err)
        self.bias = math.radians(hdg_bias_deg * rng.choice([-1, 1]) * rng.uniform(0.5, 1.2))
        self.rw = math.radians(hdg_rw_deg_sqrt_s)
        self.hdg = 0.0
    def step(self, heading_rad, dt):
        self.tx += self.speed * math.cos(heading_rad) * dt; self.ty += self.speed * math.sin(heading_rad) * dt
        self.bias += self.rng.gauss(0, self.rw * math.sqrt(dt))
        h = heading_rad + self.bias
        self.ex += self.speed * self.scale * math.cos(h) * dt; self.ey += self.speed * self.scale * math.sin(h) * dt
    @property
    def err(self): return math.hypot(self.ex - self.tx, self.ey - self.ty)

class RangeEKF:
    """State [x, y, heading_bias]. Prediction = dead reckoning; update = range to leader beacon."""
    def __init__(self, x0, y0, speed):
        self.x = np.array([x0, y0, 0.0]); self.P = np.diag([4.0, 4.0, math.radians(1.5) ** 2]); self.speed = speed
    def predict(self, heading, dt, q_pos=0.02, q_b=1e-9):
        h = heading + self.x[2]
        self.x[0] += self.speed * math.cos(h) * dt; self.x[1] += self.speed * math.sin(h) * dt
        F = np.eye(3); F[0, 2] = -self.speed * math.sin(h) * dt; F[1, 2] = self.speed * math.cos(h) * dt
        self.P = F @ self.P @ F.T + np.diag([q_pos * dt, q_pos * dt, q_b * dt])
    def update_range(self, beacon_xy, measured_range, sigma):
        dx, dy = self.x[0] - beacon_xy[0], self.x[1] - beacon_xy[1]; r = math.hypot(dx, dy) or 1e-6
        H = np.array([[dx / r, dy / r, 0.0]]); S = H @ self.P @ H.T + sigma ** 2
        K = self.P @ H.T / S[0, 0]
        self.x = self.x + (K * (measured_range - r)).ravel()
        self.P = (np.eye(3) - K @ H) @ self.P

def run_cooperative(hours=12.0, n_followers=5, ping_period_s=120.0, seed=2, dt=2.0, range_sigma=1.5, c_err=0.002, leader_err=5.0):
    rng = np.random.default_rng(seed); import random; r = random.Random(seed)
    fol = [Follower(r, 800 * math.cos(a), 800 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n_followers, endpoint=False)]
    ekf = [RangeEKF(f.tx, f.ty, f.speed) for f in fol]
    leader = [0.0, 0.0]; t = 0.0; log = []; next_ping = 0.0; pings = 0
    while t < hours * 3600:
        # lawnmower-ish: heading turns every 20 min; followers share the same pattern with offsets
        heading = math.radians(20) + (math.floor(t / 5400) % 3) * math.radians(35)     # long straight legs (worst case for DR drift)
        leader[0] += 0.5 * math.cos(heading) * dt; leader[1] += 0.5 * math.sin(heading) * dt
        for f, e in zip(fol, ekf):
            f.step(heading, dt); e.predict(heading, dt)
        if t >= next_ping:
            next_ping += ping_period_s; pings += 1
            lp = (leader[0] + rng.normal(0, leader_err), leader[1] + rng.normal(0, leader_err))     # leader INS error
            for f, e in zip(fol, ekf):
                true_r = math.hypot(f.tx - leader[0], f.ty - leader[1])
                meas = true_r * (1 + rng.normal(0, c_err)) + rng.normal(0, range_sigma)               # sound-speed + timing error
                e.update_range(lp, meas, math.hypot(range_sigma, c_err * true_r, leader_err))
        if int(t) % 300 == 0:
            dr = float(np.mean([f.err for f in fol]))
            co = float(np.mean([math.hypot(e.x[0] - f.tx, e.x[1] - f.ty) for f, e in zip(fol, ekf)]))
            log.append((t / 3600, dr, co))
        t += dt
    return dict(log=log, pings=pings, final_dr=log[-1][1], final_coop=log[-1][2],
                rms_coop=float(np.sqrt(np.mean([c ** 2 for _, _, c in log[len(log) // 4:]]))))

# ---------------------------------------------------------------- TDOA fix for passive detections
def tdoa_fix(nodes_xy, arrival_times, c=1490.0, x0=None, iters=30):
    """Hyperbolic localization. >=4 nodes -> unique least-squares fix (3 nodes may give two mirror solutions)."""
    N = np.asarray(nodes_xy, float); t = np.asarray(arrival_times, float)
    ref = N[0]; best = None
    starts = [x0] if x0 is not None else [N.mean(0) + np.array(d) for d in ((0, 0), (8000, 0), (-8000, 0), (0, 8000), (0, -8000))]
    for s0 in starts:
        s = np.array(s0, float)
        for _ in range(iters):
            d = np.linalg.norm(N - s, axis=1); d = np.maximum(d, 1.0)
            res = (d[1:] - d[0]) - c * (t[1:] - t[0])
            J = (s - N[1:]) / d[1:, None] - (s - N[0]) / d[0]
            try: ds = np.linalg.lstsq(J, -res, rcond=None)[0]
            except np.linalg.LinAlgError: break
            n_ds = np.linalg.norm(ds)
            if n_ds > 5000.0: ds = ds / n_ds * 5000.0          # damped step: never jump across the basin
            s = s + ds
            if n_ds < 0.01: break
            if np.linalg.norm(s - N.mean(0)) > 150_000.0: s = N.mean(0) + (s - N.mean(0)) / np.linalg.norm(s - N.mean(0)) * 150_000.0
        d = np.maximum(np.linalg.norm(N - s, axis=1), 1.0)
        cost = float(np.sum(((d[1:] - d[0]) - c * (t[1:] - t[0])) ** 2))
        if best is None or cost < best[1]: best = (s, cost)
    return best[0], best[1]

def track_velocity(fixes):
    """Least-squares velocity from [(t, x, y), ...]."""
    a = np.array(fixes, float); tt = a[:, 0] - a[:, 0].mean()
    vx = (tt * (a[:, 1] - a[:, 1].mean())).sum() / (tt ** 2).sum(); vy = (tt * (a[:, 2] - a[:, 2].mean())).sum() / (tt ** 2).sum()
    return vx, vy

def tdoa_monte_carlo(n_nodes=4, spacing=4000.0, ranges_km=(2, 5, 10, 15, 25), sigma_t=0.020, c_err=0.005, trials=150, seed=0):
    rng = np.random.default_rng(seed); out = []
    nodes = np.array([[i * spacing, 0.0] for i in range(n_nodes)]); nodes -= nodes.mean(0)
    for R in ranges_km:
        errs = []
        for _ in range(trials):
            ang = rng.uniform(math.radians(30), math.radians(150))
            src = np.array([R * 1000 * math.cos(ang), R * 1000 * math.sin(ang)])
            c_true = 1490.0 * (1 + rng.normal(0, c_err))
            t = np.linalg.norm(nodes - src, axis=1) / c_true + rng.normal(0, sigma_t, n_nodes)
            est, _ = tdoa_fix(nodes, t, c=1490.0, x0=src * 0.7)
            errs.append(np.linalg.norm(est - src))
        out.append((R, float(np.median(errs)), float(np.percentile(errs, 90))))
    return out

if __name__ == "__main__":
    r = run_cooperative(); print(f"dead-reckoning only after {r['log'][-1][0]:.0f} h: {r['final_dr']:.0f} m | cooperative: {r['final_coop']:.1f} m (rms {r['rms_coop']:.1f}), {r['pings']} leader pings")
    for R, med, p90 in tdoa_monte_carlo(): print(f"TDOA 4 drones, target {R} km: median error {med:.0f} m, 90th pct {p90:.0f} m")
