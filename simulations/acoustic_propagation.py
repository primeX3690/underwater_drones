# simulations/acoustic_propagation.py - thin CLI over core/uwmesh/acoustics.py (single source of truth)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "core"))
from uwmesh import acoustics as ac

if __name__ == "__main__":
    print("[Acoustic Physics] sound speed profile (Mackenzie 1981, tropical Indian Ocean thermocline)")
    for d in (0, 100, 500, 1000, 1500, 3000):
        print(f"  depth {d:5d} m: T={ac.indian_ocean_temperature(d):5.1f} C  c={ac.sound_speed_profile(d):7.2f} m/s")
    print("[Passive sonar] detection (DT 6 dB) / classification (DT 14 dB) range for a 0.1 Hz tonal bin, DI 8 dB")
    for k, t in ac.TARGET_CLASSES.items():
        print(f"  {k:11s} {ac.detection_range_m(t)/1000:6.1f} km / {ac.detection_range_m(t, 14.0)/1000:6.1f} km (capped at 100 km)")
    m = ac.ModemSpec()
    print(f"[Modem] {m.source_level_db:.0f} dB re 1uPa @1m, {m.center_hz/1000:.0f} kHz -> max link {ac.max_link_range_m(m)/1000:.1f} km, 64 B packet {ac.airtime_s(m, 64):.2f} s")
