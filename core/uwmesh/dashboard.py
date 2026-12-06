"""Writes the mission results JSON and a self-contained HTML dashboard (plots embedded as PNG)."""
from __future__ import annotations
import base64, io, json, os, html
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _png(fig) -> str:
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=110, bbox_inches="tight"); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

def _table(rows, cols, heads=None):
    heads = heads or cols
    h = "<table><tr>" + "".join(f"<th>{html.escape(str(x))}</th>" for x in heads) + "</tr>"
    for r in rows: h += "<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>"
    return h + "</table>"

def figures(r):
    F = {}
    c = r["comm"]; fig, ax = plt.subplots(figsize=(6, 3.2)); ax.bar([str(x["range_m"]) for x in c], [x["drop_pct"] for x in c], color="#c0392b")
    ax.set_ylabel("packet drop %"); ax.set_xlabel("range (m)"); ax2 = ax.twinx(); ax2.plot([str(x["range_m"]) for x in c], [x["latency_s"] for x in c], "o-", color="#1f4e79"); ax2.set_ylabel("latency (s)"); ax.set_title("Acoustic latency & drop vs range"); F["comm"] = _png(fig)
    sk = r["currents"]["station_keeping"]; fig, ax = plt.subplots(figsize=(6, 3.2)); ax.plot([x["current_kt"] for x in sk], [x["power_w"] for x in sk], "o-"); ax.set_xlabel("current (kt)"); ax.set_ylabel("power to hold position (W)"); ax.set_yscale("log"); ax.axvline(0.64, ls="--", c="grey"); ax.text(0.66, ax.get_ylim()[0] * 1.5, "glider max speed", fontsize=8); ax.set_title("Station-keeping cost vs current"); F["cur"] = _png(fig)
    L = r["localization"]["log"]; fig, ax = plt.subplots(figsize=(6, 3.2)); ax.plot([x[0] for x in L], [x[1] for x in L], label="IMU/DVL dead-reckoning only"); ax.plot([x[0] for x in L], [x[2] for x in L], label="with cooperative acoustic fix"); ax.set_xlabel("hours"); ax.set_ylabel("mean position error (m)"); ax.legend(); ax.set_title("GPS-free localization drift"); F["loc"] = _png(fig)
    d = r["depth"]["profile"]; fig, ax = plt.subplots(figsize=(6.5, 3.2)); ax.plot([x[0] / 1000 for x in d], [x[1] for x in d], c="saddlebrown", label="seabed"); ax.plot([x[0] / 1000 for x in d], [x[2] for x in d], c="#1f4e79", label="vehicle (12 m above bottom)"); ax.axhline(300, ls="--", c="orange", label="300 m op. limit"); ax.invert_yaxis(); ax.set_xlabel("km"); ax.set_ylabel("depth (m)"); ax.legend(fontsize=7); ax.set_title("Terrain following + depth alert"); F["depth"] = _png(fig)
    cv = r["self_healing"]["coverage"]; fig, ax = plt.subplots(figsize=(6.5, 3.2)); ax.plot([x[0] for x in cv], [x[1] * 100 for x in cv]); ax.axvline(180, c="red", ls="--"); ax.text(182, 40, "2 drones destroyed", color="red", fontsize=8); ax.set_ylim(0, 105); ax.set_xlabel("minutes"); ax.set_ylabel("fence coverage %"); ax.set_title("Swarm self-healing"); F["heal"] = _png(fig)
    s = r["mission_a"]["series"]; fig, ax = plt.subplots(figsize=(6.5, 3.2)); ax.semilogy([x[0] for x in s], [max(x[1], 1) for x in s], "o-", ms=3); ax.set_xlabel("minutes"); ax.set_ylabel("TDOA fix error (m)"); ax.set_title("Mission A: submarine TDOA fix error"); F["tdoa"] = _png(fig)
    fl = r["fleet"]["docking"]["fleet_log"]; fig, ax = plt.subplots(figsize=(6.5, 3.2)); ax.plot([x[0] for x in fl], [x[1] for x in fl], label="drones on patrol"); ax.plot([x[0] for x in fl], [x[2] / 10 for x in fl], label="mean SoC / 10 (%)"); ax.set_xlabel("day"); ax.legend(); ax.set_title("120-day fleet with dock rotation"); F["fleet"] = _png(fig)
    return F

def build_html(r):
    F = figures(r); v = r["vehicle"]; tg = v["design target (350 Wh/kg + 1.5 W thermal assist)"]; bs = v["baseline (250 Wh/kg)"]
    def modes(sp): return [dict(mode=k, **m) for k, m in sp["modes"].items()]
    mc = ["mode", "speed_kt", "power_w", "endurance_h", "range_km"]
    H = ["<html><head><meta charset='utf-8'><title>Hybrid ASW & Infrastructure Swarm - Mission Dashboard</title><style>body{font-family:Arial;margin:24px;max-width:1100px}table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #bbb;padding:4px 8px;font-size:13px}th{background:#e8eef5}img{max-width:100%}.k{display:inline-block;margin:6px;padding:10px 16px;background:#0b2a4a;color:#fff;border-radius:8px}h2{border-bottom:2px solid #0b2a4a;margin-top:32px}.bad{color:#b00}</style></head><body>"]
    H.append("<h1>Hybrid ASW &amp; Infrastructure Swarm Drone - simulation dashboard</h1><p>All values are computed by the physics models in core/uwmesh (assumed source levels, drag and battery densities; replace with measured data).</p>")
    H.append("<h2>1. Vehicle parameters (design target)</h2>")
    for lab, val in (("Endurance (glide + 5% inspection)", f"{tg['mission_mix_endurance_days']} days"), ("Glide-only endurance", f"{tg['glide_only_endurance_days']} days"), ("Battery", f"{tg['battery_kg']} kg = {tg['battery_wh_usable']} Wh usable"), ("Operating range", f"{tg['mission_mix_range_km']} km"), ("Patrol speed (glide)", f"{tg['glide_speed_kt']} kt"), ("Sprint", "6-8 kt (minutes)"), ("Payload", f"{tg['payload_kg']} kg"), ("Depth", "60-300 m op, 500 m rated")):
        H.append(f"<span class='k'><b>{lab}</b><br>{val}</span>")
    H.append("<h3>Runtime / speed / range per mode - design target</h3>" + _table(modes(tg), mc) + "<h3>Same table - baseline battery (250 Wh/kg, no thermal assist)</h3>" + _table(modes(bs), mc))
    H.append("<h3>Brief vs physics check</h3>" + _table(r["brief_vs_physics"], ["item", "brief", "physics", "verdict"]))
    H.append("<h3>Pressure vs depth</h3>" + _table([dict(depth_m=k, **x) for k, x in v["depth"].items()], ["depth_m", "bar", "psi"]))
    H.append("<h2>2. Acoustic latency &amp; packet drop</h2><img src='%s'>" % F["comm"] + _table(r["comm"], ["range_m", "latency_s", "drop_pct"]) + "<p>Swarm still completes the mission: coordination state is a 16-bit alive mask carried in 10-byte heartbeats; minimum separation stayed ≥ %d m.</p>" % r["self_healing"]["min_separation_m"])
    H.append("<h2>3. Ocean currents (1-2 kt)</h2><img src='%s'>" % F["cur"] + _table(r["currents"]["station_keeping"], ["current_kt", "thrust_n", "power_w", "endurance_days", "glider_can_hold"]) + "<h4>Extra power to hold a straight track at 2 kt ground speed under cross-current</h4>" + _table(r["currents"]["drift_compensation_at_2kt"], ["cross_current_kt", "extra_power_w"]))
    L = r["localization"]; H.append("<h2>4. GPS-free localization</h2><img src='%s'><p>After 12 h: dead-reckoning only <b>%s m</b>, cooperative (leader pings every 120 s, %d pings) <b>%s m</b>.</p>" % (F["loc"], L["final_dr_m"], L["pings"], L["final_coop_m"]))
    D = r["depth"]; H.append("<h2>5. Depth rating, pressure alert, terrain following</h2><img src='%s'><p>Mean altitude %s m (target 12), min %s m, max depth %s m = %s bar (%s psi). Alerts: %s</p>" % (F["depth"], D["mean_altitude_m"], D["min_altitude_m"], D["max_depth_m"], D["max_pressure_bar"], D["max_pressure_psi"], D["alerts"]))
    S = r["self_healing"]; H.append("<h2>6. Swarm self-healing (2 drones killed)</h2><img src='%s'><p>First detection after <b>%s s</b> (%s); alert at gateway after <b>%s s</b>; false 'lost' events: %s; coverage restored to %s%%; all views converged: %s.</p>" % (F["heal"], S["first_detect_s"], S["detect_kind"], S["gateway_alert_s"], S["false_lost"], round(S["final_coverage"] * 100), S["views_converged"]) + "<h4>Heartbeat trade-off (detection latency vs acoustic exposure)</h4>" + _table(S["tradeoff"], ["period_s", "detect_latency_s", "pings_per_day", "energy_j_per_day", "intercept_km"]))
    A = r["mission_a"]; H.append("<h2>Mission A - defense: submarine + dead-man alert</h2><img src='%s'><p>Drone %s destroyed at t=%s s; dead-man alert reached gateway in %s s. TDOA error by range band:</p>" % (F["tdoa"], A["drone_killed"][1], A["drone_killed"][0], A["deadman_alert_latency_s"]) + _table([dict(band=k, **x) for k, x in A["error_by_range"].items()], ["band", "n_fixes", "median_error_m", "median_speed_error_ms"]) + "<h4>Passive detection / classification range per target class</h4>" + _table([dict(target=k, **x) for k, x in r["detection_ranges"].items()], ["target", "detect_km", "classify_km"]))
    B = r["mission_b"]; H.append("<h2>Mission B - infrastructure: cable / pipeline patrol</h2><p>%s km line, %s drones, revisit every %s h.</p>" % (B["pipeline_km"], B["drones"], B["revisit_h"]) + _table([dict(event=k, **x) for k, x in B["events"].items()], ["event", "range_m", "detect_prob", "median_latency_h", "p90_latency_h"]) + "<p>Fixed seabed sentinels near the asset: " + html.escape(str(B["fixed_sentinel_alternative"])) + f"</p><p>Murky-water classifier (sonar+magnetometer) accuracy {B['sensing_accuracy']}; cable recognised {B['cable_classification_rate']*100:.0f}% of passes. Classes {B['sensing_classes']}, confusion {B['sensing_confusion']}</p>")
    Fd = r["fleet"]; dk = Fd["docking"]; H.append("<h2>Docking, charging and long endurance</h2><img src='%s'><p>Without docking first drone dies on day %.0f (0/10 alive at day 120). With seabed inductive dock rotation (2 slots, 8 always on patrol): %s/10 alive, %s docks, charge 30→100%% in %s h. Surface solar skin: %s Wh/day.</p>" % (F["fleet"], dk["no_dock_first_death_day"], dk["dock_alive_120d"], dk["total_docks"], dk["charge_h_30_to_100"], dk["solar_skin_wh_day"]))
    H.append("<h2>Cross-vendor middleware</h2>" + _table(Fd["interop"]["vehicles"], ["id", "vendor", "native", "final"]) + "</body></html>")
    return "".join(H)

def write_all(res, root):
    os.makedirs(os.path.join(root, "reports"), exist_ok=True)
    json.dump(res, open(os.path.join(root, "core", "data", "mission_results.json"), "w"), default=str)
    open(os.path.join(root, "reports", "mission_dashboard.html"), "w", encoding="utf-8").write(build_html(res))
    print("wrote reports/mission_dashboard.html and core/data/mission_results.json")
