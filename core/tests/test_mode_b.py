import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from uwmesh import glider, currents, localization as loc, swarm, docking, sensing, interop, seabed
from uwmesh.glider import GliderSpec, TARGET_SPEC, KNOT

class Glider(unittest.TestCase):
    def test_glide_speed_is_physical(self):
        _, uh, _ = GliderSpec().glide_speed(); self.assertTrue(0.2 < uh < 0.5)
    def test_target_design_reaches_brief_endurance(self):
        self.assertGreater(TARGET_SPEC.modes()["glide"]["endurance_h"] / 24, 45)
    def test_fifteen_percent_sprint_is_impossible(self):
        p = 0.85 * TARGET_SPEC.glide_power_w() + 0.15 * TARGET_SPEC.modes()["sprint 6 kt"]["power_w"]
        self.assertLess(TARGET_SPEC.battery_wh / p / 24, 5)
    def test_pressure(self):
        self.assertAlmostEqual(glider.pressure_bar(300), 31.2, delta=0.5)

class Currents(unittest.TestCase):
    def test_glider_cannot_hold_in_1kt(self):
        rows = {r["current_kt"]: r for r in currents.station_keeping_table()}
        self.assertTrue(rows[0.5]["glider_can_hold"]); self.assertFalse(rows[1.0]["glider_can_hold"])
        self.assertGreater(rows[2.0]["power_w"], 5 * rows[1.0]["power_w"] / 2)
    def test_impossible_crab(self):
        self.assertIsNone(currents.transit(0.3, 0.0, 0.5, 90.0))

class Localization(unittest.TestCase):
    def test_cooperative_beats_dead_reckoning(self):
        r = loc.run_cooperative(hours=8.0); self.assertLess(r["final_coop"], r["final_dr"] / 5)
    def test_tdoa_close_target(self):
        res = loc.tdoa_monte_carlo(ranges_km=(2,), trials=60); self.assertLess(res[0][1], 200)

class Swarm(unittest.TestCase):
    def test_heartbeat_roundtrip_and_crc(self):
        raw = swarm.pack_heartbeat(3, 1, 80, 14000, -120, 7, 0b1111110111); self.assertEqual(len(raw), 10)
        self.assertEqual(swarm.unpack_heartbeat(raw)["alive_mask"], 0b1111110111)
        bad = bytearray(raw); bad[2] ^= 1; self.assertIsNone(swarm.unpack_heartbeat(bytes(bad)))
    def test_alloc_is_pure_function_of_mask(self):
        got = swarm.patrol_slots(0b1011, 4, 4000); self.assertEqual(set(got), {0, 1, 3})
        for k, v in {0: 666.667, 1: 2000.0, 3: 3333.333}.items(): self.assertAlmostEqual(got[k], v, delta=0.01)
    def test_self_heal_two_failures(self):
        s = swarm.Swarm(seed=3)
        for _ in range(3600): s.step()
        s.kill(3); s.kill(6)
        for _ in range(3 * 3600): s.step()
        self.assertEqual(s.coverage(), 1.0); self.assertTrue(s.views_converged()); self.assertGreater(s.min_sep, 1500)
        self.assertTrue(any(e[1] == "ALERT_AT_GATEWAY" for e in s.events))
        self.assertFalse(any(e[1] == "FALSE_LOST" for e in s.events))

class Misc(unittest.TestCase):
    def test_docking_keeps_fleet_alive(self):
        self.assertEqual(docking.simulate_fleet(days=90)["alive"], 10); self.assertEqual(docking.simulate_fleet(days=90, docking_enabled=False)["alive"], 0)
    def test_sensing(self):
        _, acc, _ = sensing.train(); self.assertGreater(acc, 0.85)
    def test_interop_same_mission_three_vendors(self):
        f = interop.FleetCommander([interop.WaypointGlider("G", 0, 0), interop.VelocityROV("R", 0, 100), interop.HeadingSpeedAUV("A", 0, -100)])
        f.assign_goto([(300, 300, 80)] * 3); f.run(2500)
        for v in f.v: self.assertLess(((v.x - 300) ** 2 + (v.y - 300) ** 2) ** 0.5, 10)
    def test_depth_alert_and_following(self):
        r = seabed.follow_terrain(); self.assertLess(abs(r["mean_alt"] - 12), 2.0); self.assertTrue(any(a["state"] == "WARNING" for a in r["alerts"]))

if __name__ == "__main__":
    unittest.main(verbosity=1)
