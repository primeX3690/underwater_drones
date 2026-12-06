"""Layer 15 - underwater docking, inductive charging and swarm rotation (long endurance)."""
from __future__ import annotations
import random
from dataclasses import dataclass, field
from .glider import GliderSpec, TARGET_SPEC, KNOT

@dataclass
class DockStation:
    kind: str = "seabed"            # seabed (inductive, shore-cable fed) | surface_solar
    charge_w: float = 150.0         # power into the coupler
    coupler_eff: float = 0.85       # inductive coupling efficiency
    slots: int = 2
    data_offload_mb_s: float = 0.2  # optical/short-range RF at the dock (no acoustic bottleneck)
    dock_success_p: float = 0.92    # acoustic homing + short-range guidance, per attempt

@dataclass
class DroneState:
    did: int
    soc_wh: float
    mode: str = "PATROL"            # PATROL | TO_DOCK | DOCKED | TO_PATROL | DEAD
    timer_h: float = 0.0
    docks: int = 0
    patrol_h: float = 0.0
    data_backlog_mb: float = 0.0

def solar_skin_wh_per_day(area_m2=0.35, sun_kwh_m2_day=5.0, eff=0.18, orient=0.7) -> float:
    return area_m2 * sun_kwh_m2_day * 1000 * eff * orient

def simulate_fleet(days=120, n=10, n_patrol_min=8, spec: GliderSpec | None = None, station: DockStation | None = None,
                   dock_distance_km=8.0, docking_enabled=True, seed=0):
    s = spec or TARGET_SPEC; st = station or DockStation(); rng = random.Random(seed)
    glide_w = s.glide_power_w(); transit_w = s.thruster_power_w(1 * KNOT)
    transit_h = dock_distance_km * 1000 / (1 * KNOT) / 3600
    drones = [DroneState(i, s.battery_wh * rng.uniform(0.55, 1.0)) for i in range(n)]
    dt = 0.25; t = 0.0; log = []; first_death = None
    while t < days * 24:
        docked = [d for d in drones if d.mode == "DOCKED"]
        for d in drones:
            if d.mode == "DEAD": continue
            if d.mode == "PATROL":
                d.soc_wh -= glide_w * dt; d.patrol_h += dt; d.data_backlog_mb += 0.02 * dt * 60 / 60
                active = sum(1 for x in drones if x.mode == "PATROL")
                want_dock = docking_enabled and d.soc_wh < 0.30 * s.battery_wh and len(docked) + sum(1 for x in drones if x.mode == "TO_DOCK") < st.slots and active > n_patrol_min
                if want_dock: d.mode, d.timer_h = "TO_DOCK", transit_h
            elif d.mode == "TO_DOCK":
                d.soc_wh -= transit_w * dt; d.timer_h -= dt
                if d.timer_h <= 0:
                    if rng.random() < st.dock_success_p: d.mode, d.docks = "DOCKED", d.docks + 1
                    else: d.timer_h = 0.5                      # missed the funnel: back off and retry
            elif d.mode == "DOCKED":
                d.soc_wh = min(s.battery_wh, d.soc_wh + st.charge_w * st.coupler_eff * dt); d.data_backlog_mb = 0.0
                if d.soc_wh >= 0.97 * s.battery_wh: d.mode, d.timer_h = "TO_PATROL", transit_h
            elif d.mode == "TO_PATROL":
                d.soc_wh -= transit_w * dt; d.timer_h -= dt
                if d.timer_h <= 0: d.mode = "PATROL"
            if d.soc_wh <= 0 and d.mode != "DEAD":
                d.mode = "DEAD"; first_death = first_death if first_death is not None else t
        if int(t * 4) % 96 == 0:                                # log every 24 h
            log.append((t / 24, sum(d.mode == "PATROL" for d in drones), sum(d.soc_wh for d in drones) / n / s.battery_wh * 100,
                        sum(d.mode == "DOCKED" for d in drones)))
        t += dt
    return dict(log=log, first_death_day=None if first_death is None else first_death / 24, alive=sum(d.mode != "DEAD" for d in drones),
                min_patrolling=min(r[1] for r in log), total_docks=sum(d.docks for d in drones), mean_soc_end=log[-1][2])

def charge_time_h(spec: GliderSpec | None = None, station: DockStation | None = None, from_frac=0.3):
    s = spec or TARGET_SPEC; st = station or DockStation()
    return (1 - from_frac) * s.battery_wh / (st.charge_w * st.coupler_eff)

if __name__ == "__main__":
    a = simulate_fleet(docking_enabled=False); b = simulate_fleet()
    print(f"no docking: first drone dead day {a['first_death_day']:.0f}, alive at day 120: {a['alive']}/10")
    print(f"with docking: alive {b['alive']}/10, min on patrol {b['min_patrolling']}, docks {b['total_docks']}, mean SoC {b['mean_soc_end']:.0f}%")
    print(f"charge 30%->100%: {charge_time_h():.1f} h; solar skin {solar_skin_wh_per_day():.0f} Wh/day (vs ~{TARGET_SPEC.glide_power_w()*24:.0f} Wh/day glide)")
