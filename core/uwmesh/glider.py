"""Layer 10 - hybrid glider + rim-thruster vehicle model ("Mode B" patrol drone).

Physics-first: every spec figure (endurance, range, speed, battery, payload) is COMPUTED from mass, drag, buoyancy-engine
and hotel-load numbers instead of being typed in. Where the brief's numbers disagree with physics, report() shows both.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from . import acoustics as ac

RHO, G = 1025.0, 9.81
KNOT = 0.514444

def pressure_bar(depth_m: float) -> float:
    return 1.01325 + RHO * G * depth_m / 1e5

def bar_to_psi(b: float) -> float: return b * 14.5038

@dataclass
class GliderSpec:
    length_m: float = 2.0
    diameter_m: float = 0.23
    wingspan_m: float = 1.2
    wing_area_m2: float = 0.25
    dry_mass_kg: float = 55.0
    payload_kg: float = 10.0
    battery_kg: float = 20.0
    battery_wh_per_kg: float = 250.0     # pack level, Li primary / high-density
    usable_frac: float = 0.85
    max_depth_m: float = 500.0           # hull rating
    op_depth_m: tuple = (60.0, 300.0)
    # buoyancy engine
    buoy_force_n: float = 10.0           # ~1 L oil displaced
    glide_angle_deg: float = 25.0
    cd_wing_ref: float = 0.25            # glide drag coefficient referenced to wing area
    pump_eff: float = 0.30
    delta_v_m3: float = 1.0e-3
    # loads (W)
    hotel_w: float = 1.2
    listen_w: float = 0.15 * 0.25        # passive hydrophone DSP at 25 % duty
    payload_active_w: float = 6.0        # side-scan / magnetometer when inspecting
    # rim-driven thruster
    cd_hull: float = 0.30
    prop_eff: float = 0.45
    thruster_diameter_m: float = 0.17       # CAD duct OD: ring_r_out = 0.085 m
    thruster_ct: float = 0.15               # assumed static thrust coefficient; bench calibration required
    thruster_reference_rpm: float = 600.0
    thruster_reference_noise_db: float = 105.0
    critical_cavitation_number: float = 1.0
    thermal_assist_w: float = 0.0

    @property
    def battery_wh(self): return self.battery_kg * self.battery_wh_per_kg * self.usable_frac
    @property
    def frontal_area(self): return math.pi * self.diameter_m ** 2 / 4

    def glide_speed(self):
        th = math.radians(self.glide_angle_deg)
        u = math.sqrt(2 * self.buoy_force_n * math.sin(th) / (RHO * self.wing_area_m2 * self.cd_wing_ref))
        return u, u * math.cos(th), u * math.sin(th)       # through-water, horizontal, vertical

    def pump_power_w(self, d_min=60.0, d_max=300.0):
        _, uh, uv = self.glide_speed()
        leg = (d_max - d_min) / uv
        e_out = (pressure_bar(d_max) - 1.0) * 1e5 * self.delta_v_m3 / self.pump_eff
        e_in = (pressure_bar(d_min) - 1.0) * 1e5 * self.delta_v_m3 / self.pump_eff * 0.3
        return (e_out + e_in) / (2 * leg)

    def glide_power_w(self):
        return self.hotel_w + self.listen_w + self.pump_power_w() - self.thermal_assist_w

    def drag_n(self, u):
        return 0.5 * RHO * u * u * (self.frontal_area * self.cd_hull + self.wing_area_m2 * 0.02)

    def thruster_power_w(self, u):
        return self.drag_n(u) * u / self.prop_eff + self.hotel_w + self.listen_w

    def buoyancy_force_n(self, delta_volume_m3: float) -> float:
        """Positive volume adds upward displacement force."""
        if not math.isfinite(delta_volume_m3):
            raise ValueError("buoyancy volume must be finite")
        return RHO * 9.81 * delta_volume_m3

    def buoyancy_pump_energy_j(self, depth_m: float, delta_volume_m3: float | None = None) -> float:
        """Hydrostatic work for an oil-bladder volume transfer, including pump efficiency."""
        volume = self.delta_v_m3 if delta_volume_m3 is None else abs(delta_volume_m3)
        if (not math.isfinite(depth_m) or not math.isfinite(volume)
                or depth_m < 0.0 or volume < 0.0 or not 0.0 < self.pump_eff <= 1.0):
            raise ValueError("depth and volume must be non-negative; pump efficiency must be in (0, 1]")
        return RHO * 9.81 * depth_m * volume / self.pump_eff

    def thruster_rpm_for_speed(self, speed_ms: float) -> float:
        """Static-propeller RPM estimate for the hull drag at speed; Ct needs test-stand calibration."""
        if (not math.isfinite(speed_ms) or not math.isfinite(self.thruster_diameter_m)
                or not math.isfinite(self.thruster_ct) or speed_ms < 0.0
                or self.thruster_diameter_m <= 0.0 or self.thruster_ct <= 0.0):
            raise ValueError("speed must be non-negative and thruster geometry/Ct positive")
        thrust = self.drag_n(speed_ms)
        if thrust == 0.0:
            return 0.0
        revs_per_second = math.sqrt(
            thrust / (RHO * self.thruster_ct * self.thruster_diameter_m ** 4)
        )
        return 60.0 * revs_per_second

    def thruster_noise_at_rpm(self, rpm: float, depth_m: float) -> ac.ThrusterNoisePoint:
        return ac.thruster_noise_at_rpm(
            rpm,
            depth_m,
            diameter_m=self.thruster_diameter_m,
            reference_rpm=self.thruster_reference_rpm,
            reference_level_db=self.thruster_reference_noise_db,
            critical_cavitation_number=self.critical_cavitation_number,
        )

    def thruster_noise_curve(self, rpm_values, depth_m: float) -> list[ac.ThrusterNoisePoint]:
        return ac.thruster_noise_curve(
            rpm_values,
            depth_m,
            diameter_m=self.thruster_diameter_m,
            reference_rpm=self.thruster_reference_rpm,
            reference_level_db=self.thruster_reference_noise_db,
            critical_cavitation_number=self.critical_cavitation_number,
        )

    def modes(self):
        _, uh, _ = self.glide_speed()
        rows = {"glide": dict(speed_ms=uh, power_w=self.glide_power_w()),
                "inspect (thruster 1 kt + payload)": dict(speed_ms=1 * KNOT, power_w=self.thruster_power_w(1 * KNOT) + self.payload_active_w),
                "transit (thruster 2 kt)": dict(speed_ms=2 * KNOT, power_w=self.thruster_power_w(2 * KNOT)),
                "sprint 6 kt": dict(speed_ms=6 * KNOT, power_w=self.thruster_power_w(6 * KNOT)),
                "sprint 8 kt": dict(speed_ms=8 * KNOT, power_w=self.thruster_power_w(8 * KNOT))}
        for r in rows.values():
            r["speed_kt"] = r["speed_ms"] / KNOT
            r["endurance_h"] = self.battery_wh / r["power_w"]
            r["range_km"] = r["endurance_h"] * 3600 * r["speed_ms"] / 1000
        return rows

    def mission_mix(self, f_inspect=0.05, f_sprint=0.002):
        m = self.modes(); f_glide = 1 - f_inspect - f_sprint
        gi, ii, si = m["glide"], m["inspect (thruster 1 kt + payload)"], m["sprint 6 kt"]
        p = f_glide * gi["power_w"] + f_inspect * ii["power_w"] + f_sprint * si["power_w"]
        days = self.battery_wh / p / 24
        v = f_glide * gi["speed_ms"] + f_inspect * ii["speed_ms"] + f_sprint * si["speed_ms"]
        return dict(avg_power_w=p, endurance_days=days, range_km=days * 86.4 * v)

    def max_sprint_fraction_for(self, days: float):
        m = self.modes(); p_budget = self.battery_wh / (days * 24)
        base = 0.95 * m["glide"]["power_w"] + 0.05 * m["inspect (thruster 1 kt + payload)"]["power_w"]
        return max(0.0, (p_budget - base) / (m["sprint 6 kt"]["power_w"] - m["glide"]["power_w"]))

def design_options():
    """What it takes to reach the 45-90 day endurance in the brief (glide-dominant mission)."""
    opts = {
        "baseline (250 Wh/kg, 1 L engine, 60-300 m)": GliderSpec(),
        "+ 350 Wh/kg Li-SOCl2 pack": GliderSpec(battery_wh_per_kg=350.0),
        "+ thermal-engine assist 1.5 W": GliderSpec(battery_wh_per_kg=350.0, thermal_assist_w=1.5),
        "+ shallower sawtooth 60-150 m": None,
    }
    rows = {}
    for k, sp in opts.items():
        if sp is None:
            sp = GliderSpec(battery_wh_per_kg=350.0, thermal_assist_w=1.5)
            p = sp.hotel_w + sp.listen_w + sp.pump_power_w(60, 150) - sp.thermal_assist_w
        else:
            p = sp.glide_power_w()
        mix_p = 0.95 * p + 0.05 * sp.modes()["inspect (thruster 1 kt + payload)"]["power_w"]
        days = sp.battery_wh / mix_p / 24
        rows[k] = dict(glide_w=p, glide_only_days=sp.battery_wh / p / 24, mixed_days=days,
                       range_km=days * 86.4 * (0.95 * sp.glide_speed()[1] + 0.05 * KNOT))
    return rows

def report(spec: GliderSpec | None = None) -> str:
    s = spec or GliderSpec(); u, uh, uv = s.glide_speed(); out = []
    out.append(f"Hull {s.length_m} m x {s.diameter_m} m, wingspan {s.wingspan_m} m, dry mass {s.dry_mass_kg} kg, payload {s.payload_kg} kg, battery {s.battery_kg} kg = {s.battery_wh:.0f} Wh usable")
    out.append(f"Glide: through-water {u:.2f} m/s, horizontal {uh:.2f} m/s ({uh/KNOT:.2f} kt), vertical {uv:.2f} m/s; pump {s.pump_power_w():.2f} W, total {s.glide_power_w():.2f} W")
    for k, r in s.modes().items():
        out.append(f"  {k:34s} {r['speed_kt']:5.2f} kt  {r['power_w']:8.1f} W  endurance {r['endurance_h']:8.1f} h  range {r['range_km']:8.0f} km")
    mm = s.mission_mix(); out.append(f"Mission mix 94.8% glide / 5% inspect / 0.2% sprint: {mm['endurance_days']:.0f} days, {mm['range_km']:.0f} km, avg {mm['avg_power_w']:.1f} W")
    for k, r in design_options().items():
        out.append(f"  design option {k:46s} glide {r['glide_w']:.2f} W -> {r['glide_only_days']:.0f} d glide-only, {r['mixed_days']:.0f} d with 5% inspection, {r['range_km']:.0f} km")
    f = s.max_sprint_fraction_for(60); out.append(f"To last 60 days the 6 kt sprint budget is only {100*f:.2f}% of the time ({f*24*60:.0f} min/day)")
    out.append(f"Pressure 60 m {pressure_bar(60):.1f} bar | 300 m {pressure_bar(300):.1f} bar ({bar_to_psi(pressure_bar(300)):.0f} psi) | 500 m {pressure_bar(500):.1f} bar")
    return "\n".join(out)

if __name__ == "__main__":
    print(report())

# Design that actually reaches the 45-90 day brief (350 Wh/kg pack + thermal assist); used by mission_sim.
TARGET_SPEC = GliderSpec(battery_wh_per_kg=350.0, thermal_assist_w=1.5)
