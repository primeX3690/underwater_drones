"""Finite-rate in-water links and a GPS-free inertial/DVL/depth/USBL navigator."""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math

import numpy as np
from scipy.spatial.transform import Rotation

from core.uwmesh.acoustics import transmission_loss_db
from core.uwmesh.docking import DockStation
from .subsea_physics import G, SubseaVehicle


SOUND_SPEED_MPS = 1500.
SEABED_NODE = 0
DVL_SIGMA_MPS = .016
DEPTH_SIGMA_M = .08


@dataclass(frozen=True)
class Packet:
    sender: int
    receiver: int
    kind: str
    data: object
    size_bytes: int


@dataclass(frozen=True)
class Reception:
    packet: Packet
    start_s: float
    arrival_s: float
    snr_db: float


class AcousticChannel:
    """A scheduled shared medium with serialization, flight time and packet errors.

    A worst-case propagation guard gives collision-free airtime to one sender at
    a time. Rates and SNR thresholds are synthetic modem assumptions.
    """

    def __init__(self, rng: np.random.Generator, max_range_m: float = 600.,
                 stochastic: bool = True, enabled: bool = True):
        self.rng, self.max_range_m, self.stochastic = rng, max_range_m, stochastic
        self.enabled = enabled
        self.next_airtime_s = 0.
        self._pending = []
        self._sequence = itertools.count()
        self.stats = dict(queued=0, received=0, dropped=0, out_of_range=0, busy=0)

    def send(self, now: float, packet: Packet, source, receiver, max_wait_s: float = 6.) -> bool:
        if not 1 <= packet.size_bytes <= 256:
            raise ValueError('acoustic payload must fit within 1–256 bytes')
        distance = math.dist(source, receiver)
        if distance > self.max_range_m:
            self.stats['out_of_range'] += 1
            return False
        start = max(now, self.next_airtime_s)
        if start - now > max_wait_s:
            self.stats['busy'] += 1
            return False
        fading_db = self.rng.normal(0., 3.) if self.stochastic else 0.
        snr_db = 58. - transmission_loss_db(distance, 18000.) + fading_db
        bit_rate = 4800. if snr_db >= 20. else 1200. if snr_db >= 12. else 600.
        bits = (packet.size_bytes + 16) * 8
        end = start + .035 + bits / bit_rate
        self.next_airtime_s = end + self.max_range_m / SOUND_SPEED_MPS
        bit_error = min(.06, 10. ** (-max(0., snr_db) / 5. - 1.))
        loss = 1. - .997 * (1. - bit_error) ** bits
        if not self.enabled or (self.stochastic and self.rng.random() < loss):
            self.stats['dropped'] += 1
            return False
        arrival = end + distance / SOUND_SPEED_MPS
        reception = Reception(packet, start, arrival, float(snr_db))
        heapq.heappush(self._pending, (arrival, next(self._sequence), reception))
        self.stats['queued'] += 1
        return True

    def receive(self, now: float):
        while self._pending and self._pending[0][0] <= now + 1e-9:
            self.stats['received'] += 1
            yield heapq.heappop(self._pending)[2]


def dock_transfer(station: DockStation, range_m: float, incidence_rad: float,
                  attenuation_per_m: float = .45) -> tuple[str | None, float]:
    """Return bearer and bytes per second for a simulated aligned dock link."""
    if range_m <= 3. and abs(incidence_rad) <= .45 and math.exp(-attenuation_per_m * range_m) >= .3:
        return 'optical', station.data_offload_mb_s * 1_000_000
    if range_m <= .25 and abs(incidence_rad) <= .55:
        return 'inductive', 2_500.
    return None, 0.


@dataclass(frozen=True)
class NavSample:
    gyro_rad_s: np.ndarray
    specific_force_mps2: np.ndarray
    depth_m: float
    dvl_body_mps: np.ndarray | None


class NavSensors:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.gyro_bias = rng.normal(0., .0007, 3)
        self.accel_bias = rng.normal(0., .009, 3)
        self.depth_bias = rng.normal(0., .03)
        self.dvl_scale = rng.normal(1., .004)

    def sample(self, vehicle: SubseaVehicle, altitude_m: float) -> NavSample:
        gyro = vehicle.velocity[3:] + self.gyro_bias + self.rng.normal(0., .0015, 3)
        acceleration = vehicle.specific_force + self.accel_bias + self.rng.normal(0., .017, 3)
        depth = vehicle.position[2] + self.depth_bias + self.rng.normal(0., DEPTH_SIGMA_M)
        dvl = None
        if .5 <= altitude_m <= 35. and vehicle.attitude.as_matrix()[2, 2] > .75 and self.rng.random() >= .02:
            dvl = vehicle.velocity[:3] * self.dvl_scale + self.rng.normal(0., DVL_SIGMA_MPS, 3)
        return NavSample(gyro, acceleration, float(depth), dvl)


@dataclass(frozen=True)
class UsblFix:
    position_ned_m: np.ndarray
    covariance_m2: np.ndarray


def usbl_fix(source, beacon, rng: np.random.Generator) -> UsblFix:
    """Simulated two-way time of flight and array angles in surveyed NED axes.

    Turnaround and frame timing are excluded from the time-of-flight measurement.
    The resulting timestamped observation is still subject to both modem legs.
    """
    delta = np.subtract(source, beacon)
    distance = float(np.linalg.norm(delta))
    north, east, down = delta
    azimuth = math.atan2(east, north)
    elevation = math.atan2(down, math.hypot(north, east))
    angle_sigma = math.radians(1.2)
    measured_range = max(0., (.0003 * rng.normal() + 2. * distance / SOUND_SPEED_MPS) * SOUND_SPEED_MPS / 2.)
    a, e = np.array([azimuth, elevation]) + rng.normal(0., angle_sigma, 2)
    unit = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    lateral_sigma = max(.2, distance * angle_sigma)
    radial = np.outer(unit, unit)
    covariance = .225**2 * radial + lateral_sigma**2 * (np.eye(3) - radial) + np.eye(3) * .04
    return UsblFix(np.asarray(beacon) + measured_range * unit, covariance)


class Navigator:
    """Independent strapdown attitude and position/velocity Kalman filter."""

    def __init__(self, surveyed_position, initial_attitude: Rotation):
        self.state = np.r_[surveyed_position, 0., 0., 0.].astype(float)
        self.attitude = initial_attitude
        self.covariance = np.diag([4., 4., .5, .1, .1, .1])
        self.identity = np.eye(6)
        self.usbl_fixes = 0
        self.dvl_locked = False

    def step(self, sample: NavSample, dt: float) -> None:
        delta = sample.gyro_rad_s * dt
        acceleration = (self.attitude * Rotation.from_rotvec(.5 * delta)).apply(sample.specific_force_mps2)
        acceleration[2] += G
        self.attitude *= Rotation.from_rotvec(delta)
        f = self.identity.copy()
        f[:3, 3:] = np.eye(3) * dt
        b = np.vstack((.5 * dt**2 * np.eye(3), dt * np.eye(3)))
        self.state = f @ self.state + b @ acceleration
        self.covariance = f @ self.covariance @ f.T + .045**2 * (b @ b.T)
        self.dvl_locked = sample.dvl_body_mps is not None
        if self.dvl_locked:
            self._update(self.attitude.apply(sample.dvl_body_mps), self.identity[3:], np.eye(3) * DVL_SIGMA_MPS**2)
        self._update(np.array([sample.depth_m]), self.identity[2:3], np.array([[DEPTH_SIGMA_M**2]]))

    def apply_delayed_fix(self, fix: UsblFix, position_at_query: np.ndarray, age_s: float) -> bool:
        # Carry forward the intervening navigation displacement and inflate for its uncertainty.
        corrected = self.state[:3] + fix.position_ned_m - position_at_query
        covariance = fix.covariance_m2 + np.eye(3) * (.12 * age_s)**2
        accepted = self._update(corrected, self.identity[:3], covariance, gate=16.3)
        self.usbl_fixes += accepted
        return accepted

    def _update(self, measurement, h, noise, gate=math.inf) -> bool:
        residual = measurement - h @ self.state
        innovation_cov = h @ self.covariance @ h.T + noise
        if residual @ np.linalg.solve(innovation_cov, residual) > gate:
            return False
        gain = np.linalg.solve(innovation_cov, h @ self.covariance).T
        self.state += gain @ residual
        joseph = self.identity - gain @ h
        self.covariance = joseph @ self.covariance @ joseph.T + gain @ noise @ gain.T
        return True
