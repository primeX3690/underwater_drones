"""Run the existing inspection SITL with native kernels or the automatic Python fallback."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
import math
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from sim import sitl_runner as baseline
from sim.subsea_comms_nav import Navigator as PythonNavigator
from sim.subsea_physics import G, Controls
from sim.threat_forensics import HydrophoneObservation, Incident as PythonIncident, hear_incident as python_hear

from . import native, python_backend


def select_backend(requested='auto'):
    if requested == 'native' and native is None:
        raise RuntimeError('native SITL extension is missing; build and install it with CMake')
    if requested not in ('auto', 'native', 'python'):
        raise ValueError('expected auto, native or python backend')
    return None if requested == 'python' else native


class NativeNavigator:
    def __init__(self, position, attitude):
        self.filter = native.Navigator(position, attitude.as_quat())

    @property
    def state(self):
        return np.asarray(self.filter.state)

    @property
    def covariance(self):
        return np.asarray(self.filter.covariance)

    @property
    def attitude(self):
        return Rotation.from_quat(self.filter.attitude)

    @property
    def dvl_locked(self):
        return self.filter.dvl_locked

    @property
    def usbl_fixes(self):
        return self.filter.fix_count

    def step(self, sample, dt):
        if not self.filter.step(sample.gyro_rad_s, sample.specific_force_mps2, sample.depth_m,
                                sample.dvl_body_mps, dt):
            raise ValueError('invalid native navigation update')

    def apply_delayed_fix(self, fix, position_at_query, age_s):
        return self.filter.delayed_fix(fix.position_ned_m, fix.covariance_m2, position_at_query, age_s)


class FramedIncident(PythonIncident):
    def evaluate(self):
        report = super().evaluate()
        frame = python_backend.diagnostic_frame(self.node, self.last_gasp, report)
        return dict(report, modem_frame_hex=frame.hex())


class NativeIncident(PythonIncident):
    def evaluate(self):
        gasp = self.last_gasp
        gasp_data = None if gasp is None else (gasp.peak_accel_mps2, gasp.speed_change_mps, gasp.supply_fraction)
        rows = [(node, obs.low_band_fraction, obs.middle_band_fraction, obs.signal_to_noise_db)
                for node, obs in self.witnesses.items()]
        cause, witnesses, agreeing, frame = native.evaluate_incident(self.node, gasp_data, rows)
        return dict(cause=python_backend.CAUSES[cause], corroborated=bool(agreeing), last_gasp_received=gasp is not None,
                    witness_nodes=witnesses, agreeing_nodes=agreeing,
                    imu_peak_mps2=None if gasp is None else gasp.peak_accel_mps2,
                    supply_fraction=None if gasp is None else gasp.supply_fraction, modem_frame_hex=frame.hex())


def native_hear(dsp, incident_id, trace, range_m, rng):
    # Keep seeded receiver noise and channel propagation in the original simulator.
    received = trace / (1. + range_m / 8.) + rng.normal(0., .012, len(trace))
    return HydrophoneObservation(incident_id, *dsp.analyze(received))


class SafetySimulation(baseline.SwarmSimulation):
    """Drive safety decisions through the unchanged vehicle model in simulation."""

    def __init__(self, count=3, seed=7, rating_m=500, incident='mechanical', *, kernels, **kwargs):
        super().__init__(count, seed, rating_m, incident, **kwargs)
        self.kernels = kernels
        self.guards = {node: kernels.SafetyGuard(rating_m, min(300., .8 * rating_m), .08) for node in self.drones}
        self.leak_nodes = set()
        self.safety = {}

    def _evaluate_safety(self, drone):
        status = self.guards[drone.node].update(float(drone.vehicle.position[2]), drone.node in self.leak_nodes,
                                                drone.battery_wh / baseline.BATTERY_WH)
        previous = self.safety.get(drone.node, 0)
        self.safety[drone.node] = status.reasons
        if status.reasons and previous != status.reasons:
            self.event('safety_ascent', drone.node, reasons=status.reasons,
                       simulated_ballast_release=status.simulated_ballast_release)
        return status

    def _alignment(self, drone, restrained, inhibited):
        vehicle = drone.vehicle
        distance = math.dist(vehicle.position, baseline.DOCK)
        angle = math.acos(float(np.clip(vehicle.attitude.as_matrix()[0, 0], -1., 1.)))
        speed = float(np.linalg.norm(vehicle.velocity[:3]))
        return self.kernels.align_dock(distance, angle, speed, restrained, inhibited)

    def _capture_dock(self, drone):
        status = self._evaluate_safety(drone)
        alignment = self._alignment(drone, restrained=False, inhibited=status.thruster_inhibit)
        return alignment.capture_ready and super()._capture_dock(drone)

    def _charge(self, drone):
        status = self._evaluate_safety(drone)
        if status.ascent_requested:
            self._ascent(drone)
        elif self._alignment(drone, restrained=True, inhibited=False).inductive_ready:
            super()._charge(drone)

    def _move(self, drone):
        if self._evaluate_safety(drone).ascent_requested:
            self._ascent(drone)
        else:
            super()._move(drone)

    def _ascent(self, drone):
        vehicle = drone.vehicle
        drone.dock_bearer = None
        vehicle.rpm = 0.
        if vehicle.position[2] <= .3:
            drone.mode = 'surfaced'
            vehicle.velocity.fill(0.)
            vehicle.specific_force = -vehicle.attitude.inv().apply([0., 0., G])
            vehicle.power_w = 0.
            return
        drone.mode = 'emergency_ascent'
        vehicle.step(baseline.DT_S, self.now - baseline.DT_S, Controls(vbe_m3=vehicle.vbe_capacity_m3, trim_m=-.04))
        drone.battery_wh = max(0., drone.battery_wh - vehicle.power_w * baseline.DT_S / 3600.)
        if vehicle.position[2] >= self.site.bottom_depth_m - .3:
            self._lose(drone, 'mechanical')

    def snapshot(self):
        frame = super().snapshot()
        frame['kernel_backend'] = 'native' if self.kernels is native else 'python'
        for vehicle in frame['vehicles']:
            vehicle['safety_reasons'] = self.safety.get(vehicle['id'], 0)
        return frame


@contextmanager
def runtime(requested='auto'):
    """Substitute the runner's dependencies for the life of the single-process SITL session."""
    extension = select_backend(requested)
    replacements = dict(Navigator=PythonNavigator, Incident=FramedIncident, hear_incident=python_hear,
                        SwarmSimulation=partial(SafetySimulation, kernels=extension or python_backend))
    if extension is not None:
        replacements.update(Navigator=NativeNavigator, Incident=NativeIncident,
                            hear_incident=partial(native_hear, extension.AcousticDsp()))
    original = {name: getattr(baseline, name) for name in replacements}
    try:
        for name, implementation in replacements.items():
            setattr(baseline, name, implementation)
        yield replacements['SwarmSimulation']
    finally:
        for name, implementation in original.items():
            setattr(baseline, name, implementation)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--backend', choices=('auto', 'native', 'python'), default='auto')
    options, original_args = parser.parse_known_args()
    try:
        with runtime(options.backend):
            sys.argv[1:] = original_args
            return baseline.main()
    except RuntimeError as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    sys.exit(main())
