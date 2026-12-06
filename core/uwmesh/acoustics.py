"""Layer 1 - ocean acoustics: sound speed, absorption, noise, sonar equation, link budget.

All levels are dB re 1 uPa (@1 m for source levels). Frequencies in Hz unless noted.
Numbers for target source levels are ASSUMPTIONS (documented in TARGET_CLASSES) -
replace with measured signatures before any operational claim.
"""
from __future__ import annotations
import math
from dataclasses import dataclass

RHO_WATER, GRAVITY = 1025.0, 9.81

# ---------------------------------------------------------------- sound speed
def mackenzie(T: float, S: float, D: float) -> float:
    """Mackenzie (1981) sound speed in m/s. T degC, S psu, D depth m."""
    return (1448.96 + 4.591 * T - 5.304e-2 * T**2 + 2.374e-4 * T**3
            + 1.340 * (S - 35.0) + 1.630e-2 * D + 1.675e-7 * D**2
            - 1.025e-2 * T * (S - 35.0) - 7.139e-13 * T * D**3)

def indian_ocean_temperature(depth_m: float) -> float:
    """Simple tropical thermocline: ~28C surface -> ~4C at 1500 m."""
    return 4.0 + 24.0 * math.exp(-depth_m / 280.0)

def sound_speed_profile(depth_m: float, salinity: float = 35.0) -> float:
    return mackenzie(indian_ocean_temperature(depth_m), salinity, depth_m)

def mean_sound_speed(depth_a: float, depth_b: float, n: int = 50) -> float:
    """Harmonic-mean speed between two depths (correct for travel-time)."""
    lo, hi = sorted((depth_a, depth_b))
    if hi - lo < 1e-6:
        return sound_speed_profile(lo)
    if n < 2:
        raise ValueError("n must be at least 2")
    zs = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    return (hi - lo) / (sum(1.0 / sound_speed_profile(z) for z in zs) * (hi - lo) / (n - 1))


def munk_sound_speed_profile(depth_m: float, c_axis_mps: float = 1500.0,
                             axis_depth_m: float = 1300.0, epsilon: float = 0.00737) -> float:
    """Canonical Munk sound-speed profile for positive-down depth in metres."""
    if (not all(math.isfinite(v) for v in (depth_m, c_axis_mps, axis_depth_m, epsilon))
            or depth_m < 0.0 or c_axis_mps <= 0.0 or axis_depth_m <= 0.0 or epsilon <= 0.0):
        raise ValueError("depth, axis speed, axis depth, and epsilon must be positive")
    eta = 2.0 * (depth_m - axis_depth_m) / axis_depth_m
    return c_axis_mps * (1.0 + epsilon * (eta - 1.0 + math.exp(-eta)))


def munk_mean_sound_speed(depth_a: float, depth_b: float, n: int = 50, **profile_kw) -> float:
    """Harmonic-mean Munk-profile speed between two positive-down depths."""
    lo, hi = sorted((depth_a, depth_b))
    if not math.isfinite(lo) or not math.isfinite(hi) or lo < 0.0:
        raise ValueError("depths must be non-negative")
    if hi - lo < 1e-6:
        return munk_sound_speed_profile(lo, **profile_kw)
    if n < 2:
        raise ValueError("n must be at least 2")
    dz = (hi - lo) / (n - 1)
    reciprocal_sum = sum(1.0 / munk_sound_speed_profile(lo + i * dz, **profile_kw) for i in range(n))
    return (hi - lo) / (dz * reciprocal_sum)


# ---------------------------------------------------------------- absorption / spreading
def thorp_absorption_db_per_km(f_hz: float) -> float:
    f = f_hz / 1000.0
    f2 = f * f
    return 0.11 * f2 / (1 + f2) + 44.0 * f2 / (4100.0 + f2) + 2.75e-4 * f2 + 0.003

def transmission_loss_db(range_m: float, f_hz: float, spreading_k: float = 1.5) -> float:
    """Practical spreading (k=1.5) + Thorp absorption. k=2 spherical, k=1 cylindrical."""
    r = max(range_m, 1.0)
    return 10.0 * spreading_k * math.log10(r) + thorp_absorption_db_per_km(f_hz) * r / 1000.0


def multipath_transmission_loss_db(
    range_m: float,
    f_hz: float,
    source_depth_m: float,
    receiver_depth_m: float,
    water_depth_m: float,
    surface_reflection: float = -1.0,
    bottom_reflection: float = 0.5,
    spreading_k: float = 1.5,
    sound_speed_mps: float | None = None,
) -> float:
    """Image-source direct/surface/bottom TL with coherent phase summation.

    This is a bounded first-order ray model, not a substitute for measured
    boundary coefficients or a Bellhop-class propagation model.
    """
    if (not all(math.isfinite(v) for v in (
            range_m, f_hz, source_depth_m, receiver_depth_m, water_depth_m,
            surface_reflection, bottom_reflection, spreading_k,
    )) or range_m < 0.0 or f_hz <= 0.0 or spreading_k <= 0.0):
        raise ValueError("range must be non-negative; frequency and spreading must be positive")
    if water_depth_m <= 0.0 or not (0.0 <= source_depth_m <= water_depth_m):
        raise ValueError("source depth must be within positive-down water depth")
    if not (0.0 <= receiver_depth_m <= water_depth_m):
        raise ValueError("receiver depth must be within positive-down water depth")
    if abs(surface_reflection) > 1.0 or abs(bottom_reflection) > 1.0:
        raise ValueError("reflection coefficients must have magnitude <= 1")
    r_h = max(range_m, 1.0)
    c = sound_speed_mps or munk_mean_sound_speed(source_depth_m, receiver_depth_m)
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError("sound speed must be positive")
    paths = (
        (source_depth_m - receiver_depth_m, 1.0),
        (source_depth_m + receiver_depth_m, surface_reflection),
        (2.0 * water_depth_m - source_depth_m - receiver_depth_m, bottom_reflection),
    )
    absorption = thorp_absorption_db_per_km(f_hz)
    real_sum, imag_sum = 0.0, 0.0
    for vertical_offset, reflection in paths:
        path_m = max(math.hypot(r_h, vertical_offset), 1.0)
        amplitude = (reflection * path_m ** (-0.5 * spreading_k)
                     * 10.0 ** (-absorption * path_m / 20_000.0))
        phase = 2.0 * math.pi * f_hz * path_m / c
        real_sum += amplitude * math.cos(phase)
        imag_sum -= amplitude * math.sin(phase)
    pressure_ratio = max(math.hypot(real_sum, imag_sum), 1e-15)
    return -20.0 * math.log10(pressure_ratio)


def doppler_shift_hz(transmitted_hz: float, radial_velocity_mps: float,
                     sound_speed_mps: float) -> float:
    """One-way Doppler frequency; positive radial velocity means receding."""
    if (not math.isfinite(transmitted_hz) or not math.isfinite(radial_velocity_mps)
            or not math.isfinite(sound_speed_mps) or transmitted_hz <= 0.0 or sound_speed_mps <= 0.0):
        raise ValueError("frequency and sound speed must be positive")
    if abs(radial_velocity_mps) >= sound_speed_mps:
        raise ValueError("radial speed must be subsonic")
    return transmitted_hz * sound_speed_mps / (sound_speed_mps + radial_velocity_mps)


def compensate_doppler_hz(observed_hz: float, radial_velocity_mps: float,
                          sound_speed_mps: float) -> float:
    """Recover transmitted frequency using known positive-downrange radial speed."""
    if (not math.isfinite(observed_hz) or not math.isfinite(radial_velocity_mps)
            or not math.isfinite(sound_speed_mps) or observed_hz <= 0.0 or sound_speed_mps <= 0.0):
        raise ValueError("frequency and sound speed must be positive")
    if abs(radial_velocity_mps) >= sound_speed_mps:
        raise ValueError("radial speed must be subsonic")
    return observed_hz * (sound_speed_mps + radial_velocity_mps) / sound_speed_mps


# ---------------------------------------------------------------- ambient noise (Stojanovic/Coates)
def ambient_noise_db_per_hz(f_hz: float, shipping: float = 0.5, wind_mps: float = 5.0) -> float:
    f = max(f_hz, 1.0) / 1000.0
    lg = math.log10
    turb = 17.0 - 30.0 * lg(f)
    ship = 40.0 + 20.0 * (shipping - 0.5) + 26.0 * lg(f) - 60.0 * lg(f + 0.03)
    wind = 50.0 + 7.5 * math.sqrt(wind_mps) + 20.0 * lg(f) - 40.0 * lg(f + 0.4)
    therm = -15.0 + 20.0 * lg(f)
    return 10.0 * lg(sum(10 ** (x / 10.0) for x in (turb, ship, wind, therm)))

# ---------------------------------------------------------------- passive sonar equation
@dataclass(frozen=True)
class TargetClass:
    name: str
    tonal_sl_db: float      # narrow-band line level, dB re uPa @1m
    tonal_hz: float

# ASSUMED, round numbers for planning (quiet AIP/diesel-electric ... noisy transit).
TARGET_CLASSES = {
    "quiet_sub":   TargetClass("quiet_sub",   118.0, 50.0),
    "normal_sub":  TargetClass("normal_sub",  132.0, 50.0),
    "noisy_sub":   TargetClass("noisy_sub",   145.0, 50.0),
    "merchant":    TargetClass("merchant",    165.0, 45.0),
}

def passive_snr_db(target: TargetClass, range_m: float, bin_hz: float = 0.1,
                   di_db: float = 8.0, shipping: float = 0.5, wind_mps: float = 5.0,
                   spreading_k: float = 1.5) -> float:
    nl = ambient_noise_db_per_hz(target.tonal_hz, shipping, wind_mps) + 10 * math.log10(bin_hz)
    return target.tonal_sl_db - transmission_loss_db(range_m, target.tonal_hz, spreading_k) - nl + di_db

def detection_range_m(target: TargetClass, detection_threshold_db: float = 6.0,
                      cap_m: float = 100_000.0, **kw) -> float:
    """Largest range at which tonal SNR >= DT (bisection; SNR is monotone decreasing).

    Capped at cap_m: beyond ~100 km the simple spreading law is invalid (refraction,
    shadow zones, convergence zones), so longer numbers would be fiction.
    """
    lo, hi = 10.0, cap_m
    if passive_snr_db(target, lo, **kw) < detection_threshold_db:
        return 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if passive_snr_db(target, mid, **kw) >= detection_threshold_db:
            lo = mid
        else:
            hi = mid
    return lo

# ---------------------------------------------------------------- modem link budget
@dataclass(frozen=True)
class ModemSpec:
    center_hz: float = 10_000.0
    bandwidth_hz: float = 4_000.0
    source_level_db: float = 170.0
    bitrate_bps: float = 500.0      # after FEC
    required_snr_db: float = 10.0
    eff_electrical: float = 0.30

def link_snr_db(m: ModemSpec, range_m: float, shipping=0.5, wind_mps=5.0, spreading_k=1.5) -> float:
    nl = ambient_noise_db_per_hz(m.center_hz, shipping, wind_mps) + 10 * math.log10(m.bandwidth_hz)
    return m.source_level_db - transmission_loss_db(range_m, m.center_hz, spreading_k) - nl

def packet_success_prob(m: ModemSpec, range_m: float, **kw) -> float:
    """Logistic PER curve around the required SNR (width ~2 dB), minus a multipath penalty."""
    snr = link_snr_db(m, range_m, **kw)
    p = 1.0 / (1.0 + math.exp(-(snr - m.required_snr_db) / 2.0))
    return p * (0.97 if range_m < 15_000 else 0.9)

def max_link_range_m(m: ModemSpec, min_p: float = 0.5, **kw) -> float:
    lo, hi = 10.0, 200_000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if packet_success_prob(m, mid, **kw) >= min_p:
            lo = mid
        else:
            hi = mid
    return lo

def airtime_s(m: ModemSpec, payload_bytes: int, overhead_bytes: int = 12) -> float:
    return (payload_bytes + overhead_bytes) * 8.0 / m.bitrate_bps

def tx_electrical_energy_j(m: ModemSpec, seconds: float) -> float:
    p_ac = 10 ** ((m.source_level_db - 170.8) / 10.0)   # acoustic watts
    return p_ac / m.eff_electrical * seconds

def propagation_delay_s(range_m: float, c_mps: float | None = None) -> float:
    return range_m / (c_mps if c_mps else 1500.0)


def water_vapor_pressure_pa(temp_c: float) -> float:
    """Approximate pure-water vapour pressure; adequate for cavitation screening."""
    if not math.isfinite(temp_c) or temp_c <= -243.04:
        raise ValueError("temperature is outside the vapour-pressure model's domain")
    return 610.94 * math.exp(17.625 * temp_c / (temp_c + 243.04))


def thruster_cavitation_number(rpm: float, depth_m: float, diameter_m: float = 0.17,
                               rho: float = RHO_WATER, temp_c: float = 4.0) -> float:
    """Cavitation number based on duct tip speed; blade-local pressure is not modelled."""
    if (not all(math.isfinite(v) for v in (rpm, depth_m, diameter_m, rho, temp_c))
            or rpm < 0.0 or depth_m < 0.0 or diameter_m <= 0.0 or rho <= 0.0):
        raise ValueError("rpm/depth must be non-negative and diameter/density positive")
    if rpm == 0.0:
        return math.inf
    ambient_pa = 101325.0 + rho * GRAVITY * depth_m
    vapor_pa = water_vapor_pressure_pa(temp_c)
    tip_speed = math.pi * diameter_m * rpm / 60.0
    return (ambient_pa - vapor_pa) / (0.5 * rho * tip_speed * tip_speed)


def thruster_cavitation_onset_rpm(depth_m: float, diameter_m: float = 0.17,
                                  critical_cavitation_number: float = 1.0,
                                  rho: float = RHO_WATER, temp_c: float = 4.0) -> float:
    """Tip-speed screening threshold; calibrate against the actual impeller/duct."""
    if (not all(math.isfinite(v) for v in (
            depth_m, diameter_m, critical_cavitation_number, rho, temp_c,
    )) or depth_m < 0.0 or diameter_m <= 0.0
            or critical_cavitation_number <= 0.0 or rho <= 0.0):
        raise ValueError("depth must be non-negative and all geometry/threshold values positive")
    pressure_head = 101325.0 + rho * GRAVITY * depth_m - water_vapor_pressure_pa(temp_c)
    tip_speed = math.sqrt(2.0 * pressure_head / (rho * critical_cavitation_number))
    return 60.0 * tip_speed / (math.pi * diameter_m)


@dataclass(frozen=True)
class ThrusterNoisePoint:
    rpm: float
    source_level_db: float
    cavitation_number: float
    cavitating: bool


def thruster_noise_at_rpm(
    rpm: float,
    depth_m: float,
    diameter_m: float = 0.17,
    reference_rpm: float = 600.0,
    reference_level_db: float = 105.0,
    critical_cavitation_number: float = 1.0,
    cavitation_growth_db: float = 24.0,
    rho: float = RHO_WATER,
    temp_c: float = 4.0,
) -> ThrusterNoisePoint:
    """Estimated source-level curve, dB re 1 uPa @ 1 m; coefficients are assumptions."""
    if (not all(math.isfinite(v) for v in (
            rpm, depth_m, diameter_m, reference_rpm, reference_level_db,
            critical_cavitation_number, cavitation_growth_db, rho, temp_c,
    )) or rpm < 0.0 or reference_rpm <= 0.0 or cavitation_growth_db < 0.0):
        raise ValueError("rpm and growth must be non-negative; reference rpm must be positive")
    sigma = thruster_cavitation_number(rpm, depth_m, diameter_m, rho, temp_c)
    onset = thruster_cavitation_onset_rpm(
        depth_m, diameter_m, critical_cavitation_number, rho, temp_c
    )
    if rpm == 0.0:
        level = -math.inf
    else:
        level = reference_level_db + 50.0 * math.log10(rpm / reference_rpm)
        if rpm > onset:
            ratio = rpm / onset
            level += cavitation_growth_db * math.log10(ratio)
    return ThrusterNoisePoint(rpm, level, sigma, rpm > onset)


def thruster_noise_curve(rpm_values, depth_m: float, **kwargs) -> list[ThrusterNoisePoint]:
    """Evaluate the same assumed cavitation/noise model at a sequence of RPM values."""
    return [thruster_noise_at_rpm(rpm, depth_m, **kwargs) for rpm in rpm_values]


if __name__ == "__main__":
    print(f"sound speed @1500 m: {sound_speed_profile(1500):.1f} m/s (surface {sound_speed_profile(0):.1f})")
    for k, t in TARGET_CLASSES.items():
        print(f"passive detection range {k:11s}: {detection_range_m(t)/1000:7.1f} km")
    m = ModemSpec()
    print(f"modem max link (p>=0.5): {max_link_range_m(m)/1000:.1f} km, airtime 64B: {airtime_s(m,64):.2f} s")
