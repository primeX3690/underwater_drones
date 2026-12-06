"""Layer 11 - ocean currents: station-keeping cost and track drift compensation."""
from __future__ import annotations
import math
from .glider import GliderSpec, KNOT

def hold_position_power_w(spec: GliderSpec, current_ms: float) -> float:
    """Thruster must cancel drag of the current relative to the hull: F = drag(c), P = F*c/eta (+ hotel)."""
    return spec.thruster_power_w(current_ms) if current_ms > 0 else spec.hotel_w + spec.listen_w

def station_keeping_table(spec: GliderSpec | None = None, currents_kt=(0.0, 0.5, 1.0, 1.5, 2.0)):
    s = spec or GliderSpec(); rows = []
    _, glide_h, _ = s.glide_speed()
    for kt in currents_kt:
        c = kt * KNOT; p = hold_position_power_w(s, c)
        rows.append(dict(current_kt=kt, thrust_n=s.drag_n(c), power_w=p, endurance_days=s.battery_wh / p / 24,
                         glider_can_hold=c < glide_h))
    return rows

def transit(v_through_ms: float, current_east: float, current_north: float, bearing_deg: float):
    """Crab-angle solution: heading offset to make good `bearing`; returns (heading, ground_speed) or None if impossible."""
    b = math.radians(bearing_deg); tx, ty = math.sin(b), math.cos(b)          # unit vector of desired track (E, N)
    cross = current_east * ty - current_north * tx                            # current component across the track
    along = current_east * tx + current_north * ty
    if abs(cross) >= v_through_ms: return None
    crab = math.asin(-cross / v_through_ms)
    heading = (bearing_deg + math.degrees(crab)) % 360
    return heading, v_through_ms * math.cos(crab) + along

def drift_compensation_power(spec: GliderSpec, v_through_kt: float, cross_current_kt: float):
    """Extra power vs. still water to hold a straight track at the same GROUND speed."""
    v = v_through_kt * KNOT; c = cross_current_kt * KNOT
    if c >= v: return None
    v_needed = math.sqrt(v * v + c * c)                                       # through-water speed for ground speed v
    return spec.thruster_power_w(v_needed) - spec.thruster_power_w(v)

if __name__ == "__main__":
    for r in station_keeping_table(): print(r)
