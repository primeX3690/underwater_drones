import os
import sys
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))
from simulations.six_dof_underwater_sim import SixDOFUnderwaterSimulator, _coriolis_times_velocity
from uwmesh import acoustics as ac, power
from uwmesh.glider import GliderSpec


class UnderwaterHydrodynamics(unittest.TestCase):
    def test_mass_matrix_and_hydrostatic_attitude_restoring(self):
        sim = SixDOFUnderwaterSimulator(weight_in_water_n=0.0, initial_depth_m=100.0)
        self.assertTrue(np.allclose(sim.mass_matrix, sim.mass_matrix.T))
        self.assertTrue(np.all(np.linalg.eigvalsh(sim.mass_matrix) > 0.0))
        nu = np.array([0.3, -0.2, 0.1, 0.04, -0.03, 0.02])
        self.assertAlmostEqual(float(nu @ _coriolis_times_velocity(sim.mass_matrix, nu)), 0.0, places=12)
        sim.state[3] = 0.1
        sim.step([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        self.assertLess(sim.state[9], 0.0)

    def test_current_drag_thruster_rpm_and_positive_buoyancy(self):
        current_sim = SixDOFUnderwaterSimulator(weight_in_water_n=0.0, initial_depth_m=100.0)
        current_sim.run(30.0, [0.0, 0.0, 0.0], [0.2, 0.0, 0.0])
        self.assertGreater(current_sim.state[0], 0.0)
        self.assertAlmostEqual(current_sim.state[6], 0.2, delta=0.04)

        thrust_sim = SixDOFUnderwaterSimulator(weight_in_water_n=0.0, initial_depth_m=100.0)
        thrust_sim.step([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], thruster_rpm=600.0)
        self.assertGreater(thrust_sim.state[6], 0.0)

        buoyant_sim = SixDOFUnderwaterSimulator(weight_in_water_n=0.0, initial_depth_m=100.0)
        buoyant_sim.run(
            20.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], buoyancy_delta_m3=0.001
        )
        self.assertLess(buoyant_sim.state[2], 100.0)

    def test_internal_mass_trim_generates_pitch_moment(self):
        sim = SixDOFUnderwaterSimulator(weight_in_water_n=0.0, initial_depth_m=100.0)
        sim.step(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            trim_pitch_m=0.04,
        )
        self.assertLess(sim.state[10], 0.0)

    def test_buoyancy_controls_obey_configured_travel(self):
        sim = SixDOFUnderwaterSimulator(buoyancy_capacity_m3=0.001)
        with self.assertRaises(ValueError):
            sim.step([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], buoyancy_delta_m3=0.0011)
        with self.assertRaises(ValueError):
            sim.step([0.0, 0.0], [0.0, 0.0, 0.0])


class HybridAcoustics(unittest.TestCase):
    def test_munk_profile_and_doppler_compensation(self):
        c_axis = ac.munk_sound_speed_profile(1300.0)
        self.assertAlmostEqual(c_axis, 1500.0, places=6)
        self.assertGreater(ac.munk_sound_speed_profile(0.0), c_axis)
        self.assertGreater(ac.munk_sound_speed_profile(3000.0), c_axis)
        sent = 12_000.0
        observed = ac.doppler_shift_hz(sent, 3.0, c_axis)
        self.assertLess(observed, sent)
        self.assertAlmostEqual(ac.compensate_doppler_hz(observed, 3.0, c_axis), sent)

    def test_multipath_loss_and_cavitation_noise_curve(self):
        direct_only = ac.transmission_loss_db(1000.0, 10_000.0)
        multipath = ac.multipath_transmission_loss_db(
            1000.0, 10_000.0, 50.0, 100.0, 1000.0
        )
        self.assertTrue(np.isfinite(multipath))
        self.assertNotAlmostEqual(multipath, direct_only, places=3)
        onset_surface = ac.thruster_cavitation_onset_rpm(0.0)
        onset_deep = ac.thruster_cavitation_onset_rpm(100.0)
        self.assertGreater(onset_deep, onset_surface)
        low = ac.thruster_noise_at_rpm(300.0, 0.0)
        high = ac.thruster_noise_at_rpm(onset_surface * 1.2, 0.0)
        self.assertGreater(high.source_level_db, low.source_level_db)
        self.assertTrue(high.cavitating)

    def test_glider_exposes_pump_work_and_cad_thruster_curve(self):
        spec = GliderSpec()
        self.assertAlmostEqual(spec.buoyancy_force_n(0.001), 10.055, places=2)
        self.assertGreater(spec.buoyancy_pump_energy_j(100.0), 0.0)
        rpm = spec.thruster_rpm_for_speed(0.5)
        self.assertGreater(rpm, 0.0)
        self.assertEqual(len(spec.thruster_noise_curve([0.0, rpm], 100.0)), 2)

    def test_energy_budget_counts_hybrid_actuators(self):
        baseline = power.yearly_energy_wh(power.PowerConfig())
        active = power.yearly_energy_wh(power.PowerConfig(
            thruster_active_hours_per_year=12.0,
            thruster_power_w=35.0,
            buoyancy_pump_active_hours_per_year=4.0,
            buoyancy_pump_power_w=20.0,
        ))
        self.assertEqual(active["rim_thruster"], 420.0)
        self.assertEqual(active["buoyancy_pump"], 80.0)
        self.assertAlmostEqual(active["total"] - baseline["total"], 500.0)
        self.assertNotIn("mhd", active)


if __name__ == "__main__":
    unittest.main(verbosity=2)
