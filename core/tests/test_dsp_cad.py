import json, os, struct, subprocess, sys, unittest
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "core")); sys.path.insert(0, os.path.join(ROOT, "cad"))
import numpy as np
from uwmesh import edge_ai as ai, dsp_ref_f32 as dsp, swarm

class DspParity(unittest.TestCase):
    def test_f32_mirror_matches_float64_reference_all_classes(self):
        rng = np.random.default_rng(21)
        for cls in range(4):
            for snr in (-8.0, 2.0):
                x = ai.synth(cls, snr, rng).astype(np.float32); a = ai.features(x.astype(np.float64)); b = dsp.features_f32(x)
                self.assertTrue(np.all(np.abs(a - b) <= 0.03 + 0.02 * np.abs(a)), (cls, snr, a, b))
    def test_fft_roundtrip(self):
        x = np.random.default_rng(1).normal(size=1024).astype(np.float32); r, i = dsp.fft_f32(x, np.zeros(1024, np.float32)); y, _ = dsp.fft_f32(r, i, inverse=True)
        self.assertLess(float(np.max(np.abs(y - x))), 1e-4)
        ref = np.fft.fft(x.astype(np.float64)); self.assertLess(float(np.max(np.abs(r - ref.real))), 1e-2)
    def test_rust_vectors_generated_and_consistent(self):
        for f in ("firmware/src/dsp/kat_tests.rs", "firmware/src/ai_inference/kat_tests.rs", "firmware/src/swarm/kat_tests.rs", "firmware/test_data/sig_sub.f32"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, f)), f)
        self.assertEqual(os.path.getsize(os.path.join(ROOT, "firmware/test_data/sig_sub.f32")), 16384 * 4)
        hb = swarm.pack_heartbeat(3, 1, 80, 14000, -120, 7, 0b1111110111).hex()
        self.assertIn(hb, open(os.path.join(ROOT, "firmware/src/swarm/kat_tests.rs")).read())
    def test_demo_windows_classify_correctly(self):
        m = ai.MLP.from_json(json.load(open(os.path.join(ROOT, "core/data/edge_sonar_model.json"))))
        for name, want in (("ambient", 0), ("ship", 2), ("sub", 3)):
            x = np.fromfile(os.path.join(ROOT, f"firmware/test_data/sig_{name}.f32"), dtype=np.float32)
            self.assertEqual(int(m.predict_proba(dsp.features_f32(x)[None, :])[0].argmax()), want, name)

class Cad(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import generate_cad as g; cls.g = g
    def test_all_parts_are_closed_oriented_manifolds_with_positive_volume(self):
        for p in (self.g.P, self.g.P_REC):
            for m in self.g.build_glider(p, self.g.dry_centroid_x(p)):
                self.assertTrue(m.is_closed_oriented(), m.name); self.assertGreater(m.volume(), 0, m.name)
        for m in self.g.build_seabed_node() + self.g.build_dock(): self.assertTrue(m.is_closed_oriented(), m.name)
    def test_dimensions_match_brief(self):
        parts = self.g.build_glider(self.g.P_REC, self.g.dry_centroid_x(self.g.P_REC)); lo = np.min([m.bounds()[0] for m in parts], 0); hi = np.max([m.bounds()[1] for m in parts], 0)
        self.assertAlmostEqual(float(hi[0] - lo[0]), 2.0, delta=0.02); self.assertAlmostEqual(float(hi[1] - lo[1]), 1.2, delta=0.02)
    def test_budget_is_neutral_and_trimmed(self):
        for p in (self.g.P, self.g.P_REC):
            for r in (300.0, 500.0):
                b = self.g.mass_budget(r, p)
                self.assertAlmostEqual(b["net_buoyancy_kg"], 0.0, delta=0.01); self.assertAlmostEqual(b["x_cg_m"], b["x_cb_m"], delta=0.002)
                self.assertGreater(b["BG_mm"], 8.0); self.assertTrue(b["fixed_battery_in_hull"])
    def test_shell_survives_rating_with_safety_factor(self):
        for r in (300.0, 500.0):
            t, _, _ = self.g.shell_thickness_m(r); R = self.g.P["D"] / 2
            pcr = self.g.P["cfrp_E"] / (4 * (1 - self.g.P["nu"] ** 2)) * (t / R) ** 3; pd = (1.01325 + 1025 * 9.81 * r / 1e5) * 1e5
            self.assertGreaterEqual(pcr / pd, 1.5 - 1e-6)
    def test_55kg_is_infeasible(self):
        self.assertGreater(self.g.mass_budget(500.0, self.g.P)["mass_without_trim_kg"], 65.0)
    def test_stl_binary_size(self):
        f = os.path.join(ROOT, "cad", "out", "recommended_D0.25", "glider_assembly.stl"); n = struct.unpack("<I", open(f, "rb").read(84)[80:84])[0]
        self.assertEqual(os.path.getsize(f), 84 + 50 * n)

if __name__ == "__main__":
    unittest.main(verbosity=1)
