import json, os, random, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from uwmesh import acoustics as ac, timesync as ts, security as sec, mesh, edge_ai as ai, power, assets, gateway as gw, scenario

DATA = os.path.join(os.path.dirname(__file__), "..", "data")

class Acoustics(unittest.TestCase):
    def test_sound_speed_physical(self):
        self.assertTrue(1480 < ac.sound_speed_profile(1500) < 1500)
        self.assertTrue(ac.sound_speed_profile(0) > ac.sound_speed_profile(1000))   # thermocline
    def test_absorption_grows_with_freq(self):
        self.assertLess(ac.thorp_absorption_db_per_km(100), ac.thorp_absorption_db_per_km(10_000))
    def test_range_monotone_in_source_level(self):
        T = ac.TARGET_CLASSES
        self.assertLess(ac.detection_range_m(T["quiet_sub"]), ac.detection_range_m(T["normal_sub"]))
    def test_modem_link_reasonable(self):
        r = ac.max_link_range_m(ac.ModemSpec()); self.assertTrue(5_000 < r < 30_000)

class TimeSync(unittest.TestCase):
    def test_range_and_skew_recovered(self):
        rng = random.Random(2); A, B = ts.HardwareClock(0, 0), ts.HardwareClock(35, 0.8); est = ts.ClockEstimator()
        for k in range(12):
            T = ts.two_way_exchange(A, B, 600.0 * k, 6000, 1490.0, 0.5, rng)
            o, d = ts.offset_and_delay(*T); est.add(T[0], o)
        self.assertAlmostEqual(ts.range_from_delay(d, 1490.0), 6000, delta=150)
        self.assertAlmostEqual(est.fit()[1] * 1e6, 35, delta=3)

class Security(unittest.TestCase):
    def setUp(self):
        self.m = b"\x22" * 32; self.n = sec.NodeCrypto(7, self.m); self.g = sec.GatewayCrypto(self.m)
    def test_roundtrip(self):
        p = self.n.seal(sec.MSG_ALERT, sec.pack_alert(3, 90, 1, 5, 50.0, 12.0, 0.0))
        self.assertEqual(sec.unpack_alert(self.g.open(sec.Packet.from_bytes(p.to_bytes())))[0], 3)
    def test_replay_rejected(self):
        raw = self.n.seal(sec.MSG_ALERT, b"x" * 16).to_bytes()
        self.assertIsNotNone(self.g.open(sec.Packet.from_bytes(raw))); self.assertIsNone(self.g.open(sec.Packet.from_bytes(raw)))
    def test_tamper_rejected(self):
        raw = bytearray(self.n.seal(sec.MSG_ALERT, b"x" * 16).to_bytes()); raw[9] ^= 1
        self.assertIsNone(self.g.open(sec.Packet.from_bytes(bytes(raw))))
    def test_spoof_wrong_key_rejected(self):
        evil = sec.NodeCrypto(7, b"\x99" * 32).seal(sec.MSG_ALERT, b"y" * 16)
        self.assertIsNone(self.g.open(sec.Packet.from_bytes(evil.to_bytes())))
    def test_relay_drops_foreign_garbage(self):
        relay = sec.NodeCrypto(8, self.m); evil = sec.NodeCrypto(7, b"\x99" * 32).seal(sec.MSG_ALERT, b"y" * 16)
        self.assertFalse(relay.relay_accept(evil))
        good = self.n.seal(sec.MSG_ALERT, b"x" * 16); self.assertTrue(relay.relay_accept(good)); self.assertFalse(relay.relay_accept(good))

class Mesh(unittest.TestCase):
    def test_intact_mesh_delivers(self):
        net = mesh.grid_network(8, 8, 7000, 1000, 3, seed=1); rng = random.Random(0)
        ok = sum(net.deliver(n, rng)["ok"] for n in list(net.nodes)[:30] if not net.nodes[n].gateway)
        self.assertGreaterEqual(ok, 28)
    def test_self_healing_beats_dead_routes(self):
        d, _ = mesh.resilience_monte_carlo(rows=8, cols=8, destroy_frac=0.3, trials=15, msgs_per_trial=10)
        self.assertGreater(d, 0.85)
    def test_checkin_recovers_more(self):
        a, _ = mesh.resilience_monte_carlo(rows=8, cols=8, destroy_frac=0.5, trials=15, msgs_per_trial=10)
        b, _ = mesh.resilience_monte_carlo(rows=8, cols=8, destroy_frac=0.5, trials=15, msgs_per_trial=10, recheck=True)
        self.assertGreaterEqual(b, a)

class EdgeAI(unittest.TestCase):
    def test_model_loads_and_detects_loud_sub(self):
        m = ai.MLP.from_json(json.load(open(os.path.join(DATA, "edge_sonar_model.json"))))
        rng = np.random.default_rng(5); hits = 0
        for _ in range(20): hits += m.predict_proba(ai.features(ai.synth(3, 2.0, rng))[None, :]).argmax() == 3
        self.assertGreaterEqual(hits, 15)
    def test_confirmer_needs_persistence(self):
        c = ai.Confirmer(); p = np.array([0, 0, 0, .95])
        self.assertFalse(c.update(p)); self.assertFalse(c.update(p)); self.assertTrue(c.update(p))
    def test_exported_rust_weights_exist(self):
        self.assertTrue(os.path.exists(os.path.join(DATA, "model_weights.rs")))

class Power(unittest.TestCase):
    def test_lasts_over_a_year(self): self.assertGreater(power.life_years(power.PowerConfig()), 1.0)
    def test_duty_cycling_matters(self):
        self.assertGreater(power.life_years(power.PowerConfig()), 2 * power.life_years(power.PowerConfig(listen_s=32)))

class Assets(unittest.TestCase):
    def test_coverage_and_geofence(self):
        line = [(0, 0), (20000, 0)]; nodes = [(x, 400) for x in range(0, 20001, 1500)]
        frac, gap, R = assets.corridor_coverage(nodes, line, assets.EVENTS["anchor_drag"])
        self.assertGreater(frac, 0.95)
        self.assertTrue(assets.geofence_breach((5000, 2000), line)); self.assertFalse(assets.geofence_breach((5000, 9000), line))

class EndToEnd(unittest.TestCase):
    def test_scenario(self):
        r, ev = scenario.run(verbose=False, hours=2.0)
        self.assertIsNotNone(r["first_gateway_s"]); self.assertEqual(r["false_alerts"], 0)
        self.assertLess(r["tx_total"], 400)                      # stealth: very few transmissions
        self.assertTrue(all(e["truth_sub"] for e in ev))

if __name__ == "__main__":
    unittest.main(verbosity=1)
