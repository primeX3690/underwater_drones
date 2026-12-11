"""Parity and performance checks for the optional C++17 SITL kernels."""
from __future__ import annotations

import argparse
from binascii import crc_hqx
import math
from numbers import Real
from pathlib import Path
import platform
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import sitl_runner as baseline
from sim.subsea_comms_nav import Navigator, NavSample, UsblFix
from sim.threat_forensics import hear_incident, synthetic_incident
from subsea_core_cpp import native, python_backend, sitl


TOLERANCE = 1e-5
METRICS = {}
ADDED_FRAME_FIELDS = {'safety_reasons', 'kernel_backend', 'modem_frame_hex'}


def telemetry_error(reference, candidate):
    if isinstance(reference, dict):
        assert reference.keys() == candidate.keys() - ADDED_FRAME_FIELDS, (reference.keys(), candidate.keys())
        return max((telemetry_error(value, candidate[key]) for key, value in reference.items()), default=0.)
    if isinstance(reference, (list, tuple)):
        assert len(reference) == len(candidate)
        return max((telemetry_error(a, b) for a, b in zip(reference, candidate)), default=0.)
    if isinstance(reference, Real) and not isinstance(reference, bool):
        error = abs(reference - candidate)
        assert math.isfinite(error)
        return error
    assert reference == candidate, (reference, candidate)
    return 0.


def collect(factory):
    simulation = factory()
    snapshots = [simulation.snapshot()]
    for tick in range(1, 641):
        simulation.step()
        if tick % 20 == 0:
            snapshots.append(simulation.snapshot())
    return snapshots


class FallbackTests(unittest.TestCase):
    def test_auto_fallback_runs_the_shared_sitl(self):
        with patch.object(sitl, 'native', None):
            with sitl.runtime() as factory:
                simulation = factory(incident='none')
                for _ in range(30):
                    simulation.step()
                self.assertIsInstance(simulation.drones[2].navigator, Navigator)
                self.assertEqual(simulation.snapshot()['kernel_backend'], 'python')
                self.assertEqual(simulation.events[0]['type'], 'dock_capture')
            with self.assertRaisesRegex(RuntimeError, 'extension is missing'):
                sitl.select_backend('native')
        self.assertIs(baseline.Navigator, Navigator)

    def test_leak_latches_simulated_ascent(self):
        backends = ['python', 'native'] if native else ['python']
        for backend in backends:
            with self.subTest(backend=backend), sitl.runtime(backend) as factory:
                sim = factory(incident='none')
                initial_depth = sim.drones[1].vehicle.position[2]
                sim.leak_nodes.add(1)
                for index in range(240):
                    sim.step()
                    if index == 20:
                        sim.leak_nodes.clear()
                drone = sim.drones[1]
                self.assertEqual(drone.mode, 'emergency_ascent')
                self.assertEqual(drone.vehicle.rpm, 0.)
                self.assertLess(drone.vehicle.position[2], initial_depth - .5)
                alarms = [event for event in sim.events if event['type'] == 'safety_ascent']
                self.assertEqual(len(alarms), 1)
                self.assertTrue(alarms[0]['simulated_ballast_release'])


@unittest.skipIf(native is None, 'optional C++ extension has not been built')
class NativeTests(unittest.TestCase):
    def test_seeded_32_second_sitl_telemetry_and_events(self):
        truth = collect(baseline.SwarmSimulation)
        for backend in ('native', 'python'):
            with self.subTest(backend=backend), sitl.runtime(backend) as factory:
                actual = collect(factory)
                error = telemetry_error(truth, actual)
                report, = [e for e in actual[-1]['events'] if e['type'] == 'vehicle_diagnostic']
                self.assertEqual(report['agreeing_nodes'], [1, 2])
                self.assertEqual(len(bytes.fromhex(report['modem_frame_hex'])), 32)
                self.assertEqual(actual[-1]['kernel_backend'], backend)
                METRICS[f'{backend}_sitl'] = error
                self.assertLess(error, TOLERANCE)

    def test_ekf_covariance_attitude_and_delayed_fixes(self):
        init_rotation = Rotation.from_rotvec([.13, -.08, .41])
        pos = [3., -7., 63.]
        reference = Navigator(pos, init_rotation)
        actual = sitl.NativeNavigator(pos, init_rotation)
        rng = np.random.default_rng(121)
        worst = 0.
        rejected = accepted = 0
        measurement_covariance = np.array([[.5, .11, .04], [.11, .7, .08], [.04, .08, .2]])
        for index in range(480):
            sample = NavSample(rng.normal(0., .065, 3), rng.normal([0., 0., -9.81], .14),
                               63. + rng.normal(0., .08), None if 90 <= (index % 130) <= 129 else rng.normal(0., .3, 3))
            reference.step(sample, .05)
            actual.step(sample, .05)
            if index % 40 == 0:
                position_at_query = reference.state[:3].copy()
            if index % 40 == 29:
                bias = 100. if index % 80 == 29 else 0.
                fix = UsblFix(position_at_query + rng.normal(bias, .1, 3), measurement_covariance)
                expected = reference.apply_delayed_fix(fix, position_at_query, 1.45)
                self.assertEqual(expected, actual.apply_delayed_fix(fix, position_at_query, 1.45))
                accepted += expected
                rejected += not expected
            self.assertEqual(reference.dvl_locked, actual.dvl_locked)
            for a, b in ((reference.state, actual.state), (reference.covariance, actual.covariance),
                         (reference.attitude.as_matrix(), actual.attitude.as_matrix())):
                worst = max(worst, float(np.max(np.abs(a - b))))
        self.assertGreater(accepted, 0)
        self.assertGreater(rejected, 0)
        self.assertGreater(np.linalg.eigvalsh(actual.covariance).min(), 0.)
        METRICS['ekf'] = worst
        self.assertLess(worst, TOLERANCE)

    def test_pressure_timing_and_ahrs_inputs(self):
        for gradient in (0., .0045):
            for depth in (0., 1.5, 62., 490.):
                pressure = 101325. + 9.81 * (1025. * depth + .5 * gradient * depth**2)
                self.assertAlmostEqual(native.depth_from_pressure(pressure, 101325., 1025., gradient), depth, places=11)
        self.assertTrue(math.isnan(native.depth_from_pressure(101300.)))
        self.assertAlmostEqual(native.two_way_range(2.125, .125), 1500., places=12)
        self.assertTrue(math.isnan(native.two_way_range(.125, .25)))
        nav = native.Navigator([0., 0., 62.], [0., 0., 0., 1.])
        ahrs = Rotation.from_euler('z', 35, degrees=True).as_quat()
        self.assertTrue(nav.step([0., 0., 0.], [0., 0., -9.81], 62., [0., 0., 0.], .05, ahrs))
        np.testing.assert_allclose(nav.attitude, ahrs, atol=1e-12)
        self.assertTrue(nav.step_pressure([0., 0., 0.], [0., 0., -9.81], 101325. + 9.81 * 1025. * 62.))
        self.assertAlmostEqual(nav.state[2], 62., places=11)
        self.assertFalse(nav.step_pressure([0., 0., 0.], [0., 0., -9.81], 101300.))
        self.assertFalse(nav.step([math.nan, 0., 0.], [0., 0., -9.81], 62.))

    def test_fft_spectra_fusion_and_frame(self):
        dsp = native.AcousticDsp()
        worst = 0.
        for fixture in ('mechanical', 'marine', 'unknown'):
            gasp, trace = synthetic_incident(fixture, 3, [.2, .04, 0.])
            reference = sitl.FramedIncident(3, 14., gasp)
            actual = sitl.NativeIncident(3, 14., gasp)
            for witness, distance in enumerate((2., 5., 8., 10., 15., 28., 65., 90.), start=4):
                python = hear_incident(3, trace, distance, np.random.default_rng(witness))
                compiled = sitl.native_hear(dsp, 3, trace, distance, np.random.default_rng(witness))
                self.assertEqual(python.incident_id, compiled.incident_id)
                for field in ('low_band_fraction', 'middle_band_fraction', 'signal_to_noise_db'):
                    worst = max(worst, abs(getattr(python, field) - getattr(compiled, field)))
                reference.witnesses[witness] = python
                actual.witnesses[witness] = compiled
            self.assertEqual(reference.evaluate(), actual.evaluate())
            data = bytes.fromhex(actual.evaluate()['modem_frame_hex'])
            self.assertEqual(len(data), 32)
            self.assertEqual(crc_hqx(data[:-2], 0xffff), int.from_bytes(data[-2:], 'little'))
            actual.last_gasp = None
            self.assertFalse(actual.evaluate()['corroborated'])
        np.testing.assert_equal(dsp.analyze(np.zeros(1024)), (0., 0., 0.))
        with self.assertRaises(ValueError):
            dsp.analyze(np.zeros((1, 1024)))
        METRICS['fft'] = worst
        self.assertLess(worst, TOLERANCE)

    def test_safety_latches_and_dock_interlocks(self):
        reference = python_backend.SafetyGuard(500., 300., .08)
        actual = native.SafetyGuard(500., 300., .08)
        for depth, wet, charge, flags in [(70., False, .9, 0), (301., False, .9, 0), (450., False, .9, 1),
                                           (65., False, .07, 5), (65., True, .9, 7), (math.nan, False, .9, 15)]:
            python = reference.update(depth, wet, charge)
            compiled = actual.update(depth, wet, charge)
            self.assertEqual(compiled.reasons, flags)
            for field in ('reasons', 'depth_warning', 'ascent_requested', 'thruster_inhibit', 'simulated_ballast_release'):
                self.assertEqual(getattr(python, field), getattr(compiled, field))
        self.assertFalse(actual.reset(65., True, .9))
        self.assertFalse(actual.reset(301., False, .9))
        self.assertTrue(actual.reset(65., False, .9))
        self.assertFalse(actual.update(65., False, .9).thruster_inhibit)
        for case in ((.19, .24, .19, False, False), (.2, .55, 0., True, False), (.2, .55, 0., True, True),
                     (1.7, -.15, .05, False, False), (.3, -.6, .3, False, False), (math.nan, .2, 0., True, False)):
            python, compiled = python_backend.align_dock(*case), native.align_dock(*case)
            for field in ('capture_ready', 'inductive_ready', 'forward_request', 'yaw_request'):
                self.assertEqual(getattr(python, field), getattr(compiled, field))
        self.assertTrue(native.align_dock(.20, .25, .20, False, False).capture_ready)
        self.assertTrue(native.align_dock(.25, .55, 0., True, False).inductive_ready)
        self.assertFalse(native.align_dock(.25, .55, 0., True, True).inductive_ready)

    def test_p99_fft_plus_ekf(self):
        dsp = native.AcousticDsp()
        nav = native.Navigator([0., 0., 62.], [0., 0., 0., 1.])
        hydrophone = np.random.default_rng(17).normal(0., .02, 1024)
        gyro, force, dvl = [0., 0., 0.], [0., 0., -9.81], [0., 0., 0.]
        fix, covariance = [0., 0., 62.], np.eye(3).tolist()
        samples_ns = []
        for iteration in range(2200):
            start = time.perf_counter_ns()
            dsp.analyze(hydrophone)
            predicted = nav.step(gyro, force, 62., dvl)
            fixed = nav.delayed_fix(fix, covariance, fix, .15)
            elapsed = time.perf_counter_ns() - start
            self.assertTrue(predicted and fixed)
            if iteration >= 200:
                samples_ns.append(elapsed)
        milliseconds = np.asarray(samples_ns) / 1e6
        METRICS['p99_ms'] = float(np.percentile(milliseconds, 99))
        METRICS['median_ms'] = float(np.median(milliseconds))
        self.assertLess(METRICS['p99_ms'], 5.)


def write_report(path, result, allocation_check):
    def metric(name, units=''):
        return f'{METRICS[name]:.6g}{units}' if name in METRICS else 'Not measured'

    path.write_text(f'''# Subsea C++ SITL validation

The C++17 kernels were checked against the existing Python/NumPy model in the seeded inspection SITL. The run sampled the three-vehicle fleet and all relayed events once per simulated second for 32 seconds. The native filter also ran 480 controlled updates with bottom-lock outages and accepted and rejected delayed fixes.

| Check | Acceptance | Measured |
| --- | --- | --- |
| Native SITL telemetry and events, maximum absolute numeric error | < 1e-5 | {metric('native_sitl')} |
| Python fallback SITL telemetry and events, maximum absolute numeric error | < 1e-5 | {metric('python_sitl')} |
| Navigation state, covariance and attitude matrix, maximum absolute error | < 1e-5 | {metric('ekf')} |
| FFT band fractions and SNR in dB, maximum absolute error | < 1e-5 | {metric('fft')} |
| 1024-sample FFT, EKF and delayed fix through pybind11, p99 | < 5 ms | {metric('p99_ms', ' ms')} |
| Same workload, median | Recorded | {metric('median_ms', ' ms')} |
| Diagnostic frame | < 64 bytes | 32 bytes including CRC-16 |
| C++ allocation operators, initialization plus 2,000 cycles | 0 regular or aligned `new` calls | {allocation_check} |

Test run: {result.testsRun} checks, {len(result.failures)} failures, {len(result.errors)} errors, {len(result.skipped)} skipped. Host: {platform.platform()}, {platform.machine()}, Python {platform.python_version()}. The timing sample contains 2,000 iterations after 200 warmup iterations and includes Python argument conversion. Host p99 does not establish worst-case timing on an embedded target. A separate CTest executable checks the C++ kernels for calls to regular and aligned C++ allocation operators during initialization and 2,000 processing cycles.

The simulator supplies calibrated depth, receiver samples and USBL timestamps. The native API also exposes a hydrostatic pressure-depth conversion, 1500 m/s two-way ranging and an optional AHRS attitude update. The filter uses the same six-state predict/update equations and covariance gates as the baseline. Pressure and sound-speed assumptions follow [NOAA pressure basics](https://oceanservice.noaa.gov/facts/pressure.html) and [NOAA ocean sound basics](https://oceanservice.noaa.gov/facts/sound.html).

Verification includes the emergency latch under a simulated leak, depth and battery thresholds, invalid input, release from emergency state, docking interlocks, diagnostic CRC, and corroboration with missing evidence. The vehicle simulates ascent with its existing VBE model and exposes a ballast-release flag in telemetry. Incident results are synthetic mechanical or environmental failure, possible marine contact, and inconclusive. Python still owns the SITL dynamics, modem timing and sensor models. See [build and run instructions](../subsea_core_cpp/README.md).
''', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-native', action='store_true')
    parser.add_argument('--ctest-dir', type=Path, help='also verify native allocation behavior using this CMake build')
    parser.add_argument('--report', type=Path)
    options = parser.parse_args()
    if options.require_native and native is None:
        parser.error('build and install the native extension before requiring native checks')
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    allocation_check = 'Not measured in this run'
    ctest_failed = False
    if options.ctest_dir:
        ctest = subprocess.run(['ctest', '--test-dir', str(options.ctest_dir), '-R', '^subsea_kernel_allocations$',
                                '--output-on-failure', '-V'], capture_output=True, text=True, check=False)
        print(ctest.stdout, end='')
        print(ctest.stderr, end='', file=sys.stderr)
        ctest_failed = ctest.returncode != 0 or 'calls in 2000 complete cycles: 0' not in ctest.stdout
        allocation_check = 'Failed' if ctest_failed else '0 calls'
    if options.report:
        write_report(options.report, result, allocation_check)
    return int(not result.wasSuccessful() or ctest_failed)


if __name__ == '__main__':
    sys.exit(main())
