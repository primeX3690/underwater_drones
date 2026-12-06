"""Layer 7 - subsea infrastructure protection (gas pipelines, fibre-optic cables).

Same drones, second job: a node that sits near an asset corridor reports
  (a) leak sound (gas bubble hiss, broadband kHz),
  (b) anchor drag / cutting / explosive impulses near the corridor,
  (c) any hostile-sub / unknown vessel loitering inside a protection zone (geofence).
Source levels below are ASSUMED planning numbers.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from . import acoustics as ac

@dataclass(frozen=True)
class AssetEvent:
    name: str
    sl_db: float           # broadband source level, dB re uPa @1 m
    center_hz: float
    bandwidth_hz: float
    dt_db: float = 8.0

EVENTS = {
    "gas_leak_small":  AssetEvent("gas_leak_small", 115.0, 3000.0, 4000.0),
    "gas_leak_large":  AssetEvent("gas_leak_large", 135.0, 2000.0, 3000.0),
    "anchor_drag":     AssetEvent("anchor_drag",    140.0,  800.0, 1000.0),
    "cutting_tool":    AssetEvent("cutting_tool",   130.0, 1500.0, 2000.0),
    "small_charge":    AssetEvent("small_charge",   200.0,  500.0,  800.0, 12.0),
}
DI_DB = 6.0

def event_detection_range_m(ev: AssetEvent, shipping=0.5, wind_mps=5.0, k=1.5) -> float:
    nl = ac.ambient_noise_db_per_hz(ev.center_hz, shipping, wind_mps) + 10 * math.log10(ev.bandwidth_hz)
    lo, hi = 1.0, 60_000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        snr = ev.sl_db - ac.transmission_loss_db(mid, ev.center_hz, k) - nl + DI_DB
        if snr >= ev.dt_db: lo = mid
        else: hi = mid
    return lo

def point_to_segment_m(p, a, b) -> float:
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

def distance_to_corridor_m(p, polyline) -> float:
    return min(point_to_segment_m(p, polyline[i], polyline[i + 1]) for i in range(len(polyline) - 1))

def corridor_coverage(node_xy: list, polyline: list, ev: AssetEvent, step_m: float = 500.0, **kw):
    """Fraction of the corridor length within detection range of >=1 node, and the worst blind gap (m)."""
    R = event_detection_range_m(ev, **kw)
    covered = total = 0.0; gap = worst = 0.0
    for i in range(len(polyline) - 1):
        (ax, ay), (bx, by) = polyline[i], polyline[i + 1]
        L = math.hypot(bx - ax, by - ay); n = max(1, int(L / step_m))
        for s in range(n + 1):
            q = (ax + (bx - ax) * s / n, ay + (by - ay) * s / n)
            ok = any(math.hypot(q[0] - x, q[1] - y) <= R for x, y in node_xy)
            total += 1; covered += ok
            gap = 0.0 if ok else gap + L / n; worst = max(worst, gap)
    return covered / total, worst, R

def geofence_breach(track_xy, polyline, zone_m: float = 3000.0) -> bool:
    return distance_to_corridor_m(track_xy, polyline) <= zone_m

if __name__ == "__main__":
    for k, ev in EVENTS.items():
        print(f"{k:16s} detect range {event_detection_range_m(ev)/1000:6.2f} km")
