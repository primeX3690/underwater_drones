"""Layer 18 - mission simulator + parameter dashboard.

Runs every scenario requested for the Hybrid ASW & Infrastructure Swarm drone and writes
  core/data/mission_results.json            (consumed by the command-center 'Mission Parameters' tab)
  reports/mission_dashboard.html            (self-contained report with plots)
Run:  python3 -m uwmesh.mission_sim
"""
from __future__ import annotations
import base64, io, json, math, os, random
import numpy as np
from . import acoustics as ac, assets, currents, docking, glider, localization as loc, sensing, seabed, swarm, interop
from .glider import GliderSpec, TARGET_SPEC, KNOT, pressure_bar, bar_to_psi

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")

# --------------------------------------------------------------------------- 1. vehicle parameters
def vehicle_parameters():
    base, tgt = GliderSpec(), TARGET_SPEC
    out = {}
    for name, sp in (("baseline (250 Wh/kg)", base), ("design target (350 Wh/kg + 1.5 W thermal assist)", tgt)):
        m = sp.modes(); mm = sp.mission_mix(f_inspect=0.05, f_sprint=0.0005)
        out[name] = dict(
            battery_kg=sp.battery_kg, battery_wh_usable=round(sp.battery_wh), payload_kg=sp.payload_kg, dry_mass_kg=sp.dry_mass_kg,
            glide_speed_kt=round(m["glide"]["speed_kt"], 2), glide_power_w=round(m["glide"]["power_w"], 2),
            glide_only_endurance_days=round(m["glide"]["endurance_h"] / 24, 1), glide_only_range_km=round(m["glide"]["range_km"]),
            mission_mix_endurance_days=round(mm["endurance_days"], 1), mission_mix_range_km=round(mm["range_km"]),
            modes={k: dict(speed_kt=round(v["speed_kt"], 2), power_w=round(v["power_w"], 1), endurance_h=round(v["endurance_h"], 1), range_km=round(v["range_km"])) for k, v in m.items()},
            sprint_budget_min_per_day_for_60d=round(sp.max_sprint_fraction_for(60) * 24 * 60, 1))
    disp = 0.9 * math.pi * (base.diameter_m / 2) ** 2 * base.length_m * glider.RHO
    out["geometry"] = dict(length_m=base.length_m, diameter_m=base.diameter_m, wingspan_m=base.wingspan_m, dry_mass_kg=base.dry_mass_kg,
                           displaced_mass_kg_hull=round(disp), note="neutral buoyancy needs ~displaced mass: 55 kg dry means ~20-30 kg of free-flood volume/ballast or more battery")
    cad = os.path.join(ROOT, "cad", "out", "mass_budget.json")
    if os.path.exists(cad):
        c = json.load(open(cad)); sp, rc = c["spec_D0_23"]["500"], c["recommended_D0_25"]["500"]
        out["cad"] = dict(spec_D023_total_kg=sp["total_mass_kg"], spec_D023_displaced_without_trim_kg=sp["displaced_without_trim_kg"], spec_D023_foam_l=sp["foam_litres"],
                          rec_D025_total_kg=rc["total_mass_kg"], rec_D025_foam_l=rc["foam_litres"], rec_D025_300m_total_kg=c["recommended_D0_25"]["300"]["total_mass_kg"],
                          rec_BG_mm=rc["BG_mm"], wing_area_m2=rc["wing_area_ref_m2"], shell_t_mm_500m=rc["shell_t_mm"])
    out["depth"] = {str(d): dict(bar=round(pressure_bar(d), 1), psi=round(bar_to_psi(pressure_bar(d)))) for d in (10, 60, 150, 300, 500)}
    return out

# --------------------------------------------------------------------------- brief vs physics
def brief_vs_physics(vp):
    t = vp["design target (350 Wh/kg + 1.5 W thermal assist)"]; b = vp["baseline (250 Wh/kg)"]
    sp = TARGET_SPEC; m = t["modes"]
    rows = [
        ("Endurance 45-90 d (glide)", "45-90 d", f"{b['glide_only_endurance_days']} d baseline; {t['glide_only_endurance_days']} d target design", "OK only with 350 Wh/kg pack + thermal assist"),
        ("Runtime 12-18 h (thruster)", "12-18 h", f"{m['sprint 6 kt']['endurance_h']} h at 6 kt, {m['sprint 8 kt']['endurance_h']} h at 8 kt", "~10 h at 6 kt; 12-18 h needs ~4-5 kt"),
        ("85 % glide + 15 % thruster", "15 % thrust", f"thruster budget ~{t['sprint_budget_min_per_day_for_60d']} min/day at 6 kt for 60 d", "IMPOSSIBLE: 15 % at 6 kt drains in ~3 days; use <0.1 % sprint, low-speed inspection instead"),
        ("Range 1500-2500 km", "1500-2500 km", f"{b['mission_mix_range_km']} km baseline; {t['mission_mix_range_km']} km target", "OK with target design"),
        ("Speed 1.5-2 kt glide", "1.5-2 kt", f"glide {t['glide_speed_kt']} kt; 2 kt thruster costs {m['transit (thruster 2 kt)']['power_w']} W", "WRONG for a 1.2 m-wing glider (0.5-0.8 kt); 1.5-2 kt only by thruster"),
        ("Sprint 6-8 kt", "6-8 kt", f"{m['sprint 6 kt']['power_w']} W / {m['sprint 8 kt']['power_w']} W", "OK, but minutes not hours"),
        ("Passive detection 15-40 km", "15-40 km", "quiet sub 7 km, normal 60 km (classify 18 km), noisy 100+ km", "depends on target noise; state per target class"),
        ("Side-scan 50-150 m swath, 1 cm crack", "50-150 m / 1 cm", "swath yes; 1 cm resolution only at < ~5 m (laser) not at 150 m", "swath OK; crack detection needs close-in laser/camera pass"),
        ("Comm range 2-5 km, 10 drones = 30-40 km", "2-5 km", f"max link {ac.max_link_range_m(swarm.SWARM_MODEM)/1000:.1f} km; drop 5 % @2 km, 17 % @3 km, 83 % @5 km", "OK: space at <= 3-3.5 km for reliable chain"),
        ("Depth 10-500 m", "10-500 m", f"{vp['depth']['500']['bar']} bar at 500 m", "OK (carbon fibre hull needs 500 m rating test)"),
        ("Dry mass 55 kg with 20 kg battery + 10 kg payload", "55 kg", (f"CAD budget: D=0.23 m, 500 m rating = {vp['cad']['spec_D023_total_kg']} kg (hull displaces only {vp['cad']['spec_D023_displaced_without_trim_kg']} kg, {vp['cad']['spec_D023_foam_l']} L foam needed); D=0.25 m = {vp['cad']['rec_D025_total_kg']} kg ({vp['cad']['rec_D025_300m_total_kg']} kg at 300 m rating)" if "cad" in vp else f"hull displaces ~{vp['geometry']['displaced_mass_kg_hull']} kg"), "55 kg is NOT achievable; build ~76-80 kg with D=0.25 m (upper end of 0.22-0.25 m), 10 mm CFRP shell for 500 m"),
        ("Solar at depth", "solar skin", "no light below ~100 m; solar skin only while surfaced", "use surface solar/wave docking or seabed dock"),
    ]
    return [dict(item=a, brief=b_, physics=c, verdict=d) for a, b_, c, d in rows]

# --------------------------------------------------------------------------- 5 required simulations
def sim_latency_drop():
    return [dict(range_m=r, latency_s=round(l, 2), drop_pct=round(d * 100, 1)) for r, l, d in swarm.latency_drop_table((500, 1000, 2000, 3000, 4000, 5000))]

def sim_currents():
    rows = currents.station_keeping_table(TARGET_SPEC, (0, 0.5, 1.0, 1.5, 2.0))
    drift = [dict(cross_current_kt=c, extra_power_w=None if (p := currents.drift_compensation_power(TARGET_SPEC, 2.0, c)) is None else round(p, 1)) for c in (0.5, 1.0, 1.5)]
    return dict(station_keeping=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in rows], drift_compensation_at_2kt=drift)

def sim_localization():
    r = loc.run_cooperative(hours=12.0)
    return dict(log=[(round(a, 2), round(b, 1), round(c, 1)) for a, b, c in r["log"]], final_dr_m=round(r["final_dr"], 1), final_coop_m=round(r["final_coop"], 1), pings=r["pings"])

def sim_depth_terrain():
    r = seabed.follow_terrain(TARGET_SPEC)
    return dict(mean_altitude_m=round(r["mean_alt"], 1), min_altitude_m=round(r["min_alt"], 1), max_depth_m=round(r["max_depth"]), max_pressure_bar=round(r["max_pressure_bar"], 1),
                max_pressure_psi=round(bar_to_psi(r["max_pressure_bar"])), alerts=[{k: round(v, 1) if isinstance(v, float) else v for k, v in a.items()} for a in r["alerts"]],
                profile=[(round(x), round(f), round(d, 1)) for x, f, d, _, _ in r["log"][::60]])

def sim_self_healing(seed=1):
    s = swarm.Swarm(hb_period_s=60, seed=seed); cov = []
    for i in range(3 * 3600):
        s.step()
        if i % 120 == 0: cov.append((s.t / 60, s.coverage(), len(s.alive())))
    s.kill(3); s.kill(6); k = s.t
    for i in range(4 * 3600):
        s.step()
        if i % 120 == 0: cov.append((s.t / 60, s.coverage(), len(s.alive())))
    det = [e for e in s.events if e[1].startswith("NODE_LOST") and e[3] in (3, 6)]; al = [e for e in s.events if e[1] == "ALERT_AT_GATEWAY"]
    return dict(coverage=[(round(a, 1), round(b, 3), c) for a, b, c in cov], first_detect_s=round(min(e[0] for e in det) - k, 1), detect_kind=det[0][1],
                gateway_alert_s=round(min(e[0] for e in al) - k, 1) if al else None, false_lost=len([e for e in s.events if e[1] == "FALSE_LOST"]),
                min_separation_m=round(s.min_sep), final_coverage=round(s.coverage(), 3), views_converged=s.views_converged(),
                heartbeat_bytes=10, tx_bytes_per_drone_per_day=round(sum(d.tx_bytes for d in s.d) / len(s.d) / (7 / 24)),
                tradeoff=[{k: round(v, 2) for k, v in r.items()} for r in swarm.heartbeat_tradeoff()])

# --------------------------------------------------------------------------- missions
def mission_a(seed=4):
    rng = np.random.default_rng(seed); sw = swarm.Swarm(hb_period_s=60, seed=seed)
    tgt = ac.TARGET_CLASSES["normal_sub"]; fixes = []; t_series = []; killed = False
    sub0 = np.array([15000.0, 26000.0]); vel = np.array([0.0, -2.5])        # crosses the fence heading south at ~5 kt
    first_fix = None
    for i in range(int(3.2 * 3600)):
        sw.step()
        t = sw.t; sub = sub0 + vel * t
        if not killed and sub[1] < 3000:
            vic = min(sw.alive(), key=lambda d: abs(d.x - sub[0])).did; sw.kill(vic); killed = (t, vic)
        if i % 60 == 0:
            hear = []
            for d in sw.alive():
                r = math.hypot(d.x - sub[0], d.y - sub[1]); snr = ac.passive_snr_db(tgt, max(r, 50.0))
                if snr >= 6.0: hear.append((d, r))
            if len(hear) >= 4:
                hear.sort(key=lambda a: a[1]); hear = hear[:6]
                N = np.array([[d.x + rng.normal(0, 12), d.y + rng.normal(0, 12)] for d, _ in hear])     # nodes know own position to ~12 m (cooperative)
                c_true = 1490 * (1 + rng.normal(0, 0.003))
                ts = np.array([math.hypot(d.x - sub[0], d.y - sub[1]) / c_true for d, _ in hear]) + rng.normal(0, 0.02, len(hear))
                est, _ = loc.tdoa_fix(N, ts, c=1490.0, x0=np.array([N[:, 0].mean(), N[:, 1].mean() + 8000]))   # sea-side prior resolves the line-array mirror
                if np.linalg.norm(est - N.mean(0)) > 80_000: continue          # diverged / physically implausible fix: discard
                fixes.append((t, est[0], est[1])); err = float(np.linalg.norm(est - sub)); rkm = float(np.linalg.norm(sub - N.mean(0))) / 1000
                v = None
                if len(fixes) >= 6:
                    vx, vy = loc.track_velocity(fixes[-6:]); v = (vx, vy)
                t_series.append((round(t / 60, 1), round(err), None if v is None else round(math.hypot(v[0], v[1] - vel[1]), 2), len(hear), round(rkm, 1)))
                if first_fix is None: first_fix = (t, err)
    al = [e for e in sw.events if e[1] == "ALERT_AT_GATEWAY"]
    bands = {}
    for name, lo, hi in (("far 15-30 km", 15, 30), ("mid 5-15 km", 5, 15), ("near <5 km", 0, 5)):
        e_ = [r[1] for r in t_series if lo <= r[4] < hi]; sp = [r[2] for r in t_series if lo <= r[4] < hi and r[2] is not None]
        bands[name] = dict(n_fixes=len(e_), median_error_m=round(float(np.median(e_))) if e_ else None, median_speed_error_ms=round(float(np.median(sp)), 2) if sp else None)
    return dict(first_fix_min=round(first_fix[0] / 60, 1), first_fix_error_m=round(first_fix[1]), best_error_m=min(r[1] for r in t_series), error_by_range=bands, series=t_series[::4],
                drone_killed=killed, deadman_alert_latency_s=None if not al else round(min(e[0] for e in al) - killed[0], 1),
                swarm_min_separation_m=round(sw.min_sep), final_coverage=round(sw.coverage(), 3))

def mission_b(seed=5, trials=400):
    rng = random.Random(seed); L = 60_000.0; n = 4; sec = L / n; v = TARGET_SPEC.glide_speed()[1]
    sweep_h = sec / v / 3600; period_h = 2 * sweep_h
    evs = {"gas_leak_large": (assets.EVENTS["gas_leak_large"], None), "cable_damage_(cutting)": (assets.EVENTS["cutting_tool"], None), "anchor_drag": (assets.EVENTS["anchor_drag"], 20 / 60)}
    out = {}
    for name, (ev, dur_h) in evs.items():
        R = assets.event_detection_range_m(ev) ; lat = []; det = 0
        for _ in range(trials):
            x = rng.uniform(0, sec); t0 = rng.uniform(0, period_h)
            # drone sweeps 0->sec->0 at speed v; event at x from onset time t0 (persistent unless dur_h)
            def pos(t):
                ph = (t % period_h); return ph * v * 3600 if ph <= sweep_h else (period_h - ph) * v * 3600
            t = t0; found = None; end = t0 + (dur_h if dur_h else 3 * period_h)
            while t < end:
                if abs(pos(t) - x) <= R: found = t - t0; break
                t += 0.02
            if found is not None: det += 1; lat.append(found)
        out[name] = dict(range_m=round(R), detect_prob=round(det / trials, 3), median_latency_h=round(float(np.median(lat)), 1) if lat else None, p90_latency_h=round(float(np.percentile(lat, 90)), 1) if lat else None)
    # fixed sentinel comparison (Mode A node within 400 m of the asset): continuous listening
    sent = {k: dict(detect_prob=1.0 if assets.event_detection_range_m(e) >= 400 else round(assets.event_detection_range_m(e) / 400, 2), latency_s=32) for k, (e, _) in evs.items()}
    m, acc, cm = sensing.train(); rng2 = np.random.default_rng(1)
    cable_ok = np.mean([m.predict_proba(sensing.sample(3, rng2)[None, :]).argmax() == 3 for _ in range(200)])
    return dict(pipeline_km=L / 1000, drones=n, section_km=sec / 1000, sweep_h=round(sweep_h, 1), revisit_h=round(period_h, 1), events=out, fixed_sentinel_alternative=sent,
                cable_classification_rate=round(float(cable_ok), 3), sensing_accuracy=round(acc, 3), sensing_confusion=cm.tolist(), sensing_classes=sensing.CLASSES)

def fleet_and_interop():
    a = docking.simulate_fleet(docking_enabled=False); b = docking.simulate_fleet()
    fleet = interop.FleetCommander([interop.WaypointGlider("G1", 0, 0), interop.VelocityROV("R1", 0, 100), interop.HeadingSpeedAUV("A1", 0, -100)])
    fleet.assign_goto([(600, 600, 100)] * 3); fleet.run(3000)
    return dict(docking=dict(no_dock_first_death_day=a["first_death_day"], no_dock_alive_120d=a["alive"], dock_alive_120d=b["alive"], min_on_patrol=b["min_patrolling"],
                             total_docks=b["total_docks"], charge_h_30_to_100=round(docking.charge_time_h(), 1), solar_skin_wh_day=round(docking.solar_skin_wh_per_day()), fleet_log=[(round(r[0]), r[1], round(r[2]), r[3]) for r in b["log"]]),
                interop=dict(vehicles=[dict(id=v.vid, vendor=v.capabilities.vendor, native=v.native_log[0], final=(round(v.x), round(v.y), round(v.depth))) for v in fleet.v]))

def run_all():
    vp = vehicle_parameters()
    return dict(vehicle=vp, brief_vs_physics=brief_vs_physics(vp), comm=sim_latency_drop(), currents=sim_currents(), localization=sim_localization(),
                depth=sim_depth_terrain(), self_healing=sim_self_healing(), mission_a=mission_a(), mission_b=mission_b(), fleet=fleet_and_interop(),
                detection_ranges={k: dict(detect_km=round(ac.detection_range_m(t) / 1000, 1), classify_km=round(ac.detection_range_m(t, 14.0) / 1000, 1)) for k, t in ac.TARGET_CLASSES.items()})

if __name__ == "__main__":
    from .dashboard import write_all
    res = run_all(); write_all(res, ROOT)
