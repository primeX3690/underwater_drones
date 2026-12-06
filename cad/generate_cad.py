"""Parametric CAD of the hybrid glider ("Mode B"), the seabed node and the dock station.

Outputs (cad/out/): per-part STL, glider_assembly.stl/.obj, glider.scad (OpenSCAD), seabed_node.stl, dock_station.stl,
three_view.png, render_iso.png, internal_layout.png, mass_budget.json/.md.

Engineering checks computed from the geometry (not typed in): displaced volume, pressure-hull wall thickness for the
depth rating (long-cylinder buckling, SF 1.5), full mass budget, foam needed for neutral buoyancy, CG/CB trim and
roll stability (BG). Run:  python3 cad/generate_cad.py
"""
from __future__ import annotations
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import mesh as M

OUT = os.path.join(os.path.dirname(__file__), "out")
RHO_W, G = 1025.0, 9.81

P = dict(L=2.0, D=0.23, nose=0.30, tail0=1.45, tail_end=1.88, r_tail=0.05, dry0=0.30, dry1=1.75,
         span=1.20, root_chord=0.25, tip_chord=0.15, sweep=0.06, thick=0.12,
         ring_r_in=0.075, ring_r_out=0.085, ring_x0=1.88, ring_x1=2.00, nblades=5,
         battery_kg=20.0, payload_kg=10.0, cfrp_rho=1600.0, cfrp_E=55e9, nu=0.30, cfrp_allow=300e6, SF=1.5, foam_rho=450.0)

def hull_profile(p=P, n_nose=14, n_tail=16):
    R = p["D"] / 2; pts = []
    for i in range(n_nose + 1):
        x = p["nose"] * i / n_nose; pts.append((x, R * math.sqrt(max(0.0, 1 - ((p["nose"] - x) / p["nose"]) ** 2))))
    pts.append((p["tail0"] * 0.5 + p["nose"] * 0.5, R))
    for i in range(n_tail + 1):
        s = i / n_tail; x = p["tail0"] + s * (p["tail_end"] - p["tail0"]); pts.append((x, p["r_tail"] + (R - p["r_tail"]) * 0.5 * (1 + math.cos(math.pi * s))))
    return pts

def radius_at(x, p=P):
    pts = hull_profile(p); xs = [a for a, _ in pts]; rs = [b for _, b in pts]; return float(np.interp(x, xs, rs))

def dry_volume(p=P, n=800):
    xs = np.linspace(p["dry0"], p["dry1"], n); r = np.array([radius_at(x, p) for x in xs]); return float(np.trapezoid(math.pi * r ** 2, xs))

def dry_centroid_x(p=P, n=800):
    xs = np.linspace(p["dry0"], p["dry1"], n); a = np.array([math.pi * radius_at(x, p) ** 2 for x in xs]); return float(np.trapezoid(a * xs, xs) / np.trapezoid(a, xs))

def build_glider(p=P, x_cb=None):
    R = p["D"] / 2; parts = []
    parts.append(M.revolve(hull_profile(p), 56, name="hull", color="#d8dde3"))
    xcb = x_cb if x_cb is not None else dry_centroid_x(p); xle = xcb - 0.08
    half_root = R * 0.85; half_tip = p["span"] / 2
    for sgn, nm in ((1, "wing_port"), (-1, "wing_stbd")):
        w = M.wing(sgn * half_root, sgn * half_tip, p["root_chord"], p["tip_chord"], xle, xle + p["sweep"], t=p["thick"], name=nm, color="#2c6fbb")
        parts.append(w)
    # rim-driven thruster: duct ring + hubless blades + 3 struts to the hull tail
    parts.append(M.revolve([(p["ring_x0"], p["ring_r_in"]), (p["ring_x0"], p["ring_r_out"]), (p["ring_x1"], p["ring_r_out"]), (p["ring_x1"], p["ring_r_in"])], 48, closed=True, name="rim_thruster_duct", color="#444444"))
    xb = 0.5 * (p["ring_x0"] + p["ring_x1"]); rb = p["ring_r_in"]
    for k in range(p["nblades"]):
        b = M.box((xb, 0.0, (0.025 + rb) / 2), (0.03, 0.008, rb - 0.025), name=f"blade{k}", color="#aa3333").rotated_x(2 * math.pi * k / p["nblades"]); parts.append(b)
    for k in range(3):
        s = M.box((p["ring_x0"], 0.0, (p["r_tail"] + p["ring_r_in"]) / 2), (0.02, 0.008, p["ring_r_in"] - p["r_tail"] + 0.004), name=f"strut{k}", color="#444444").rotated_x(2 * math.pi * k / 3 + 0.5); parts.append(s)
    # vertical fin + antenna mast + magnetometer boom (non-magnetic carbon tube) + side-scan bars + laser scanner window
    parts.append(M.box((1.55, 0.0, R + 0.08), (0.30, 0.012, 0.16), name="vertical_fin", color="#2c6fbb"))
    mast = M.revolve([(0, 0.008), (0.16, 0.008)], 12, name="antenna_mast", color="#222222")      # axis along x -> rotate to z (cyclic permutation keeps orientation)
    parts.append(M.Mesh(np.column_stack([mast.V[:, 1] + 1.62, mast.V[:, 2], mast.V[:, 0] + R + 0.16]), mast.F, "antenna_mast", "#222222"))
    parts.append(M.cylinder(1.55, 2.00, 0.010, z=R + 0.16, name="magnetometer_boom", color="#222222"))
    for sgn in (1, -1):
        parts.append(M.box((1.0, sgn * (R * 0.8), -R * 0.55), (0.40, 0.03, 0.03), name="side_scan_bar", color="#e0a030"))
    parts.append(M.cylinder(0.12, 0.26, 0.022, z=-R * 0.78, name="laser_line_scanner", color="#33aa66"))
    return parts

# ---------------------------------------------------------------- engineering: shell, mass budget, trim
def shell_thickness_m(rating_m, p=P):
    R = p["D"] / 2; Pd = p["SF"] * (1.01325 + RHO_W * G * rating_m / 1e5) * 1e5
    t_buckle = R * (Pd * 4 * (1 - p["nu"] ** 2) / p["cfrp_E"]) ** (1 / 3)
    t_stress = Pd * R / p["cfrp_allow"]; return max(t_buckle, t_stress), t_buckle, t_stress

def mass_budget(rating_m=500.0, p=P):
    """Component-level budget. Fixed-battery position is SOLVED so CG = CB (movable battery at mid travel, x=0.95 m).
    If the vehicle is heavier than the water it displaces, 'trim buoyancy' (syntactic foam) is reported; if lighter, ballast."""
    R = p["D"] / 2; L_dry = p["dry1"] - p["dry0"]
    t, tb, ts = shell_thickness_m(rating_m, p)
    shell = p["cfrp_rho"] * 2 * math.pi * (R - t / 2) * t * L_dry
    xcb = dry_centroid_x(p); xle = xcb - 0.08; xmid = 0.5 * (p["dry0"] + p["dry1"])
    wing_area_exposed = 2 * (p["span"] / 2 - R * 0.85) * 0.5 * (p["root_chord"] + p["tip_chord"]); wing_area_ref = wing_area_exposed + p["D"] * p["root_chord"]
    mb = p["battery_kg"] / 2; z_mb, z_fb = -0.07, -0.07
    comps = [  # name, mass kg, x centre, z centre (m, + up), note
        ("pressure hull shell (CFRP)", shell, xmid, 0.0, f"t={t*1000:.1f} mm for {rating_m:.0f} m, SF {p['SF']}"),
        ("end bulkheads + penetrators", 3.0, xmid, 0.0, "two titanium end caps, wet-mate connectors"),
        ("wings (CFRP + foam core)", 4.0, xle + 0.12, 0.0, "pair"),
        ("nose + tail fairings (free-flood)", 3.0, 0.9, 0.0, "split nose/tail"),
        ("nose sensors: hydrophones, altimeter, laser", 3.0, 0.15, -0.03, "free-flood nose"),
        ("payload (side-scan, magnetometer, laser electronics)", p["payload_kg"], p["dry0"] + 0.15, 0.0, "modular bay, 0.30 m long, 10 kg (~1100 kg/m3 electronics + sensors)"),
        ("computer, IMU/DVL, modem, power electronics", 3.0, 0.80, 0.04, "stacked above the battery packs"),
        ("buoyancy engine (pump, oil, valves)", 4.0, p["dry1"] - 0.08, -0.02, "aft"),
        ("pitch/roll shifter mechanism", 1.5, 0.95, -0.05, ""),
        ("rim-driven thruster", 2.5, 1.94, 0.0, "duct, motor, blades"),
        ("external sensors, fin, antenna, boom", 3.0, 1.55, 0.09, ""),
        ("wiring, brackets, misc", 2.0, 1.0, 0.0, ""),
        ("battery movable / pitch trim (10 kg)", mb, 0.0, z_mb, "mid-travel position, solved; +/-50 mm travel trims pitch"),
    ]
    m_other = sum(c[1] for c in comps) + mb                       # + fixed battery
    V_wing = sum(m.volume() for m in build_glider(p, xcb) if m.name.startswith("wing"))
    disp_kg = RHO_W * (dry_volume(p) + V_wing)
    deficit = m_other - disp_kg                                   # >0: too heavy, <0: too buoyant
    foam_V = max(0.0, deficit / (RHO_W - p["foam_rho"])); foam_kg = foam_V * p["foam_rho"]
    ballast = max(0.0, -deficit)
    total = m_other + foam_kg + ballast; disp_total = disp_kg + RHO_W * foam_V
    sum_mx = sum(c[1] * c[2] for c in comps if not c[0].startswith("battery movable")) + (foam_kg + ballast) * xcb
    # two 0.35 m battery packs: movable one forward, fixed one 0.42 m behind it (no overlap); solve their common position for CG = CB
    GAP = 0.42
    x_mb = (xcb * total - sum_mx - mb * GAP) / (2 * mb); x_fb = x_mb + GAP
    comps = [(c[0], c[1], x_mb if c[0].startswith("battery movable") else c[2], c[3], c[4]) for c in comps]
    sum_mx = sum(c[1] * c[2] for c in comps) + (foam_kg + ballast) * xcb          # recompute with the solved movable-battery position
    sum_mz = sum(c[1] * c[3] for c in comps) + mb * z_fb + foam_kg * 0.05 + ballast * (-0.05)
    z_cg = sum_mz / total
    comps_out = [dict(name=c[0], kg=round(c[1], 2), x_m=round(c[2], 3), z_m=round(c[3], 3), note=c[4]) for c in comps] + \
                [dict(name="battery fixed (10 kg)", kg=mb, x_m=round(x_fb, 3), z_m=z_fb, note="0.42 m behind the movable pack, position solved so CG = CB")]
    return dict(D_m=p["D"], rating_m=rating_m, shell_t_mm=round(t * 1000, 2), t_buckle_mm=round(tb * 1000, 2), t_stress_mm=round(ts * 1000, 2), shell_kg=round(shell, 2),
                components=comps_out, foam_kg=round(foam_kg, 2), foam_litres=round(foam_V * 1000, 1), ballast_kg=round(ballast, 2), total_mass_kg=round(total, 2),
                displaced_mass_kg=round(disp_total, 2), net_buoyancy_kg=round(disp_total - total, 3), mass_without_trim_kg=round(m_other, 2), displaced_without_trim_kg=round(disp_kg, 1),
                x_cb_m=round(xcb, 3), x_cg_m=round((sum_mx + mb * x_fb) / total, 3), movable_battery_x_m=round(x_mb, 3), z_cg_m=round(z_cg, 4), BG_mm=round(-z_cg * 1000, 1),
                fixed_battery_x_m=round(x_fb, 3), fixed_battery_in_hull=bool(x_mb - 0.175 >= p["dry0"] + 0.31 and x_fb + 0.175 <= p["dry1"] - 0.20), wing_area_ref_m2=round(wing_area_ref, 3),
                dry_hull_volume_m3=round(dry_volume(p), 4), dry0=p["dry0"], dry1=p["dry1"])

P_REC = dict(P, D=0.25, nose=0.25, dry0=0.25, dry1=1.82, tail0=1.50)      # recommended: upper end of the 0.22-0.25 m range, longer pressure section

# ---------------------------------------------------------------- other assets
def build_seabed_node():
    return [M.revolve([(0, 0.15), (0.8, 0.15)], 40, name="node_housing", color="#d8dde3"), M.box((0.4, 0, -0.17), (0.9, 0.6, 0.03), name="ballast_base", color="#555555"),
            M.cylinder(0.8, 1.3, 0.015, name="hydrophone_mast", color="#e0a030"), M.cylinder(0.05, 0.75, 0.16, name="ballast_ring", color="#777777")]

def build_dock():
    funnel = M.revolve([(0, 0.62), (0.8, 0.17), (1.4, 0.17), (1.4, 0.14), (0.8, 0.14), (0, 0.59)], 56, closed=True, name="docking_funnel", color="#c0c8d0")
    coil = M.revolve([(1.15, 0.17), (1.15, 0.21), (1.35, 0.21), (1.35, 0.17)], 48, closed=True, name="inductive_coil", color="#d04040")
    return [funnel, coil, M.box((0.7, 0, -0.66), (1.8, 1.4, 0.05), name="dock_base", color="#666666")]

# ---------------------------------------------------------------- OpenSCAD export
def write_scad(path, p=P):
    prof = hull_profile(p); pts = ",".join(f"[{r:.4f},{x:.4f}]" for x, r in prof)       # rotate_extrude: x = radius, y = axial
    xle = dry_centroid_x(p) - 0.08; af = M.naca00xx(p["thick"]); apts = ",".join(f"[{x:.4f},{y:.4f}]" for x, y in af)
    s = f"""// Parametric hybrid glider (generated by cad/generate_cad.py). Open in OpenSCAD, F6 render, export STL.
$fn = 56;
L = {p['L']}; D = {p['D']}; span = {p['span']}; root_chord = {p['root_chord']}; tip_chord = {p['tip_chord']}; sweep = {p['sweep']};
x_le = {xle:.4f};   // wing leading edge at the root, 80 mm ahead of the centre of buoyancy
hull_profile = [[0,0],{pts},[0.05,{p['tail_end']:.4f}],[0,{p['tail_end']:.4f}]];
airfoil = [{apts}];
module hull() {{ rotate([0,90,0]) rotate([0,0,0]) rotate_extrude() polygon(hull_profile); }}
module airfoil_at(c) {{ scale([c, c]) polygon(airfoil); }}
module wing(side) {{
  y0 = side * D * 0.425; y1 = side * span / 2;
  hull() {{
    translate([x_le, y0, 0]) rotate([90,0,0]) linear_extrude(0.001) airfoil_at(root_chord);
    translate([x_le + sweep, y1, 0]) rotate([90,0,0]) linear_extrude(0.001) airfoil_at(tip_chord);
  }}
}}
module rim_thruster() {{ translate([{p['ring_x0']},0,0]) rotate([0,90,0]) rotate_extrude() translate([{p['ring_r_in']},0]) square([{p['ring_r_out']-p['ring_r_in']},{p['ring_x1']-p['ring_x0']}]); }}
union() {{
  hull();
  wing(1); wing(-1);
  rim_thruster();
  translate([1.40, -0.006, D/2]) cube([0.30, 0.012, 0.16]);            // vertical fin
  translate([1.55, 0, D/2 + 0.16]) rotate([0,90,0]) cylinder(r=0.01, h=0.45);  // magnetometer boom
}}
"""
    open(path, "w").write(s)

# ---------------------------------------------------------------- plots
def plots(parts, budget, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig, ax = plt.subplots(3, 1, figsize=(9, 8))
    for a, (i, j, ttl) in zip(ax, ((0, 2, "SIDE (x-z)"), (0, 1, "TOP (x-y)"), (1, 2, "FRONT (y-z)"))):
        for m in parts:
            tri = m.V[m.F][:, :, [i, j]]; a.add_collection(PolyCollection(tri, facecolor=m.color, edgecolor=m.color, linewidth=0.2, alpha=0.9))
        a.set_aspect("equal"); a.autoscale_view(); a.set_title(ttl, fontsize=9); a.grid(alpha=0.2)
    ax[0].text(0.01, 0.02, "L 2.00 m | hull D 0.23 m | span 1.20 m", transform=ax[0].transAxes, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "three_view.png"), dpi=130); plt.close(fig)
    fig = plt.figure(figsize=(9, 5)); a3 = fig.add_subplot(111, projection="3d"); light = np.array([0.4, -0.5, 0.8]); light /= np.linalg.norm(light)
    for m in parts:
        tri = m.V[m.F]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        shade = 0.45 + 0.55 * np.clip(n @ light, 0, 1); base = np.array(matplotlib.colors.to_rgb(m.color))
        a3.add_collection3d(Poly3DCollection(tri, facecolors=np.clip(shade[:, None] * base, 0, 1), linewidths=0))
    a3.set_xlim(0, 2); a3.set_ylim(-0.7, 0.7); a3.set_zlim(-0.7, 0.7); a3.set_box_aspect((2, 1.4, 1.4)); a3.view_init(22, -58); a3.set_axis_off()
    fig.savefig(os.path.join(out, "render_iso.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
    fig, a = plt.subplots(figsize=(11, 3.6)); pr = hull_profile(); xs = [x for x, _ in pr]; rs = [r for _, r in pr]
    a.fill_between(xs, [-r for r in rs], rs, color="#e9edf1", ec="#555"); a.axvspan(0, budget['dry0'], color="#cfe8ff", alpha=0.6); a.axvspan(budget['dry1'], 2.0, color="#cfe8ff", alpha=0.6)
    cols = {"battery": "#e0a030", "payload": "#33aa66", "computer": "#3366cc", "buoyancy": "#cc4444", "shifter": "#aa66cc"}
    for c in budget["components"]:
        for k, col in cols.items():
            if k in c["name"].lower():
                w = {"battery": 0.35, "payload": 0.30, "computer": 0.14, "buoyancy": 0.14, "shifter": 0.2}[k]
                a.add_patch(plt.Rectangle((c["x_m"] - w / 2, c["z_m"] - 0.025), w, 0.05, color=col, alpha=0.85)); a.text(c["x_m"], c["z_m"] + 0.04, f"{c['kg']:.0f}kg", ha="center", fontsize=7)
    a.plot([budget["x_cb_m"]], [0], "k^", label="CB"); a.plot([budget["x_cg_m"]], [budget["z_cg_m"]], "rv", label="CG"); a.set_aspect("equal"); a.set_xlim(-0.05, 2.05); a.legend(fontsize=8)
    a.set_title(f"Internal layout (blue = free-flood). Net buoyancy {budget['net_buoyancy_kg']} kg, BG {budget['BG_mm']} mm", fontsize=9); fig.tight_layout(); fig.savefig(os.path.join(out, "internal_layout.png"), dpi=130); plt.close(fig)

def emit(name, p, ratings=(500.0, 300.0)):
    out = os.path.join(OUT, name); os.makedirs(os.path.join(out, "stl"), exist_ok=True)
    budgets = {int(r): mass_budget(r, p) for r in ratings}
    parts = build_glider(p, dry_centroid_x(p))
    for m in parts: assert m.is_closed_oriented(), m.name
    for i, m in enumerate(parts): M.write_stl([m], os.path.join(out, "stl", f"{i:02d}_{m.name}.stl"), m.name)
    M.write_stl(parts, os.path.join(out, "glider_assembly.stl"), "glider"); M.write_obj(parts, os.path.join(out, "glider_assembly.obj"))
    write_scad(os.path.join(out, "glider.scad"), p); plots(parts, budgets[500], out)
    lo, hi = np.min([m.bounds()[0] for m in parts], axis=0), np.max([m.bounds()[1] for m in parts], axis=0)
    rep = dict(variant=name, hull_diameter_m=p["D"], bounding_box_m=dict(length=round(float(hi[0] - lo[0]), 3), width=round(float(hi[1] - lo[1]), 3), height=round(float(hi[2] - lo[2]), 3)),
               parts=[dict(name=m.name, volume_m3=round(m.volume(), 6), triangles=int(len(m.F))) for m in parts], budgets={str(k): v for k, v in budgets.items()})
    json.dump(rep, open(os.path.join(out, "mass_budget.json"), "w"), indent=1)
    md = [f"# {name}: hull D {p['D']} m - mass / buoyancy budget (computed from the CAD geometry)\n"]
    for b in budgets.values():
        md.append(f"## Rated to {b['rating_m']:.0f} m (CFRP shell {b['shell_t_mm']} mm, {b['shell_kg']} kg)\n\n| item | kg | x (m) |\n|---|---|---|")
        md += [f"| {c['name']} | {c['kg']} | {c['x_m']} |" for c in b["components"]]
        md.append(f"| trim foam ({b['foam_litres']} L) / ballast | {b['foam_kg']} / {b['ballast_kg']} | - |\n\n**Total {b['total_mass_kg']} kg** vs displaced {b['displaced_mass_kg']} kg (net {b['net_buoyancy_kg']} kg). "
                  f"Without trim: {b['mass_without_trim_kg']} kg vs {b['displaced_without_trim_kg']} kg displaced. CB x={b['x_cb_m']} m, CG x={b['x_cg_m']} m, BG={b['BG_mm']} mm, fixed battery x={b['fixed_battery_x_m']} m (in hull: {b['fixed_battery_in_hull']}), wing ref. area {b['wing_area_ref_m2']} m2.\n")
    open(os.path.join(out, "mass_budget.md"), "w").write("\n".join(md)); return rep, parts

def main():
    os.makedirs(OUT, exist_ok=True)
    rep_spec, _ = emit("spec_D0.23", P); rep_rec, _ = emit("recommended_D0.25", P_REC)
    M.write_stl(build_seabed_node(), os.path.join(OUT, "seabed_node.stl"), "seabed_node"); M.write_stl(build_dock(), os.path.join(OUT, "dock_station.stl"), "dock")
    summary = dict(brief_dry_mass_kg=55.0, spec_D0_23=rep_spec["budgets"], recommended_D0_25=rep_rec["budgets"])
    json.dump(summary, open(os.path.join(OUT, "mass_budget.json"), "w"), indent=1)
    for nm, rep in (("spec D=0.23", rep_spec), ("recommended D=0.25", rep_rec)):
        for r, b in rep["budgets"].items():
            print(f"{nm} @ {r} m: shell {b['shell_t_mm']} mm/{b['shell_kg']} kg | total {b['total_mass_kg']} kg, displaced w/o trim {b['displaced_without_trim_kg']} vs mass {b['mass_without_trim_kg']} -> foam {b['foam_litres']} L, ballast {b['ballast_kg']} kg | CB {b['x_cb_m']} CG {b['x_cg_m']} BG {b['BG_mm']} mm | fixed battery x {b['fixed_battery_x_m']} ok={b['fixed_battery_in_hull']} | wing area {b['wing_area_ref_m2']}")

if __name__ == "__main__":
    main()
