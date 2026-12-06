"""Fossen-style 6-DOF model for a buoyancy glider with an aft rim-driven thruster.

Coordinates follow NED: x north/forward, y east/starboard, z positive down;
body velocities are [u, v, w, p, q, r]. Parameters are concept-stage
estimates and should be replaced by tow-tank, free-decay, and actuator data.
"""
from __future__ import annotations

import math
import numpy as np

RHO, G = 1025.0, 9.81


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _rotation_body_to_ned(phi: float, theta: float, psi: float) -> np.ndarray:
    cphi, sphi = math.cos(phi), math.sin(phi)
    ctheta, stheta = math.cos(theta), math.sin(theta)
    cpsi, spsi = math.cos(psi), math.sin(psi)
    return np.array([
        [cpsi * ctheta, cpsi * stheta * sphi - spsi * cphi,
         cpsi * stheta * cphi + spsi * sphi],
        [spsi * ctheta, spsi * stheta * sphi + cpsi * cphi,
         spsi * stheta * cphi - cpsi * sphi],
        [-stheta, ctheta * sphi, ctheta * cphi],
    ])


def _coriolis_times_velocity(mass_matrix: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Fossen skew-symmetric rigid-body/added-mass Coriolis product C(nu) nu."""
    momentum = mass_matrix @ velocity
    p_linear, p_angular = momentum[:3], momentum[3:]
    zero = np.zeros((3, 3))
    coriolis = np.block([
        [zero, -_skew(p_linear)],
        [-_skew(p_linear), -_skew(p_angular)],
    ])
    return coriolis @ velocity


class SixDOFUnderwaterSimulator:
    """Rigid-body dynamics with added mass, restoring forces, damping, and actuators.

    The legacy constructor and ``step(thrust_n, current)`` call remain valid.
    ``thrust_n`` is a body-frame force vector in newtons; optional RPM uses the
    CAD 0.17 m duct diameter and an assumed static thrust coefficient.
    ``weight_in_water_n`` is the residual downward load at neutral bladder
    volume; the default represents a trimmed, neutrally buoyant CAD glider.
    """

    def __init__(
        self,
        dt=0.05,
        weight_in_water_n=0.0,
        mu=0.4,
        mass_kg=79.0,
        initial_depth_m=100.0,
        buoyancy_capacity_m3=0.001,
        thruster_diameter_m=0.17,
        thruster_ct=0.15,
    ):
        if (not all(math.isfinite(v) for v in (
                dt, weight_in_water_n, mu, mass_kg, initial_depth_m,
                buoyancy_capacity_m3, thruster_diameter_m, thruster_ct,
        )) or dt <= 0.0 or mass_kg <= 0.0 or initial_depth_m < 0.0
                or mu < 0.0 or buoyancy_capacity_m3 < 0.0):
            raise ValueError("dt and mass must be positive; buoyancy capacity cannot be negative")
        if thruster_diameter_m <= 0.0 or thruster_ct <= 0.0:
            raise ValueError("thruster diameter and thrust coefficient must be positive")
        self.dt, self.W, self.mu = float(dt), float(weight_in_water_n), float(mu)
        # ``mu`` remains available to legacy seabed-node callers; contact
        # friction is evaluated in seabed_hold_sim.py rather than free-water dynamics.
        self.mass_kg = float(mass_kg)
        self.buoyancy_capacity_m3 = float(buoyancy_capacity_m3)
        self.thruster_diameter_m, self.thruster_ct = float(thruster_diameter_m), float(thruster_ct)
        self.state = np.zeros(12, dtype=float)
        self.state[2] = float(initial_depth_m)
        self.resting = False

        # Positive diagonal added masses (opposite the hydrodynamic derivatives
        # X_udot ... N_rdot), SI units consistent with each DOF.
        self.M_A = np.diag([25.0, 40.0, 48.0, 4.0, 7.0, 8.0])
        ix = mass_kg * (2.0 ** 2 + 0.23 ** 2) / 12.0
        iy = mass_kg * (2.0 ** 2 + 0.23 ** 2) / 12.0
        iz = mass_kg * (2.0 ** 2 + 0.23 ** 2) / 12.0
        self.M_RB = np.diag([mass_kg, mass_kg, mass_kg, ix, iy, iz])
        self.M = self.M_RB + self.M_A
        self._mass_inverse = np.linalg.inv(self.M)

        # Signed linear + quadratic hydrodynamic damping in body axes.
        self.D_linear = np.array([18.0, 28.0, 36.0, 3.0, 4.0, 5.0])
        self.D_quadratic = np.array([65.0, 105.0, 125.0, 8.0, 10.0, 12.0])
        # Body z is positive down; CB is above CG, yielding positive GM.
        self.cg_base_m = np.array([0.0, 0.0, 0.015])
        self.cb_m = np.array([0.0, 0.0, -0.015])
        self.internal_mass_kg = min(10.0, mass_kg * 0.25)
        self.trim_travel_m = 0.05

    @property
    def added_mass_matrix(self) -> np.ndarray:
        return self.M_A.copy()

    @property
    def rigid_body_mass_matrix(self) -> np.ndarray:
        return self.M_RB.copy()

    @property
    def mass_matrix(self) -> np.ndarray:
        return self.M.copy()

    def _restoring_forces(
        self,
        rotation: np.ndarray,
        buoyancy_delta_m3: float,
        trim_pitch_m: float,
        trim_roll_m: float,
    ) -> np.ndarray:
        delta_b = RHO * G * buoyancy_delta_m3
        buoyancy_n = self.mass_kg * G - self.W + delta_b
        gravity_body = rotation.T @ np.array([0.0, 0.0, self.mass_kg * G])
        buoyancy_body = rotation.T @ np.array([0.0, 0.0, -buoyancy_n])
        mass_fraction = self.internal_mass_kg / self.mass_kg
        cg = self.cg_base_m + mass_fraction * np.array([
            trim_pitch_m, trim_roll_m, 0.0,
        ])
        external_force = gravity_body + buoyancy_body
        external_moment = np.cross(cg, gravity_body) + np.cross(self.cb_m, buoyancy_body)
        # Fossen's equation uses +g(eta) on the left-hand side, so g is the
        # negative of the physical gravity/buoyancy wrench.
        return -np.concatenate((external_force, external_moment))

    def _thruster_force(self, thrust_n: np.ndarray, thruster_rpm: float | None) -> np.ndarray:
        force = thrust_n.copy()
        if thruster_rpm is not None:
            if not math.isfinite(thruster_rpm):
                raise ValueError("thruster_rpm must be finite")
            rotations_per_second = thruster_rpm / 60.0
            force[0] = (self.thruster_ct * RHO * rotations_per_second
                        * abs(rotations_per_second) * self.thruster_diameter_m ** 4)
        return force

    def step(
        self,
        thrust_n,
        current,
        buoyancy_delta_m3=0.0,
        trim_pitch_m=0.0,
        trim_roll_m=0.0,
        thruster_rpm=None,
    ):
        """Advance one step; trim offsets are internal-mass travel in metres."""
        thrust = np.asarray(thrust_n, dtype=float)
        current_ned = np.asarray(current, dtype=float)
        if thrust.shape != (3,) or current_ned.shape != (3,):
            raise ValueError("thrust_n and current must each contain three components")
        values = np.concatenate((thrust, current_ned, [buoyancy_delta_m3, trim_pitch_m, trim_roll_m]))
        if not np.all(np.isfinite(values)):
            raise ValueError("actuator commands and current must be finite")
        if abs(buoyancy_delta_m3) > self.buoyancy_capacity_m3:
            raise ValueError("buoyancy command exceeds configured bladder capacity")
        if abs(trim_pitch_m) > self.trim_travel_m or abs(trim_roll_m) > self.trim_travel_m:
            raise ValueError("internal trim command exceeds configured travel")

        eta = self.state[:6]
        nu = self.state[6:12]
        rotation = _rotation_body_to_ned(*eta[3:6])
        current_body = rotation.T @ current_ned
        relative_velocity = nu.copy()
        relative_velocity[:3] -= current_body
        damping = self.D_linear * relative_velocity + self.D_quadratic * np.abs(relative_velocity) * relative_velocity
        restoring = self._restoring_forces(rotation, buoyancy_delta_m3, trim_pitch_m, trim_roll_m)
        tau = np.zeros(6)
        tau[:3] = self._thruster_force(thrust, thruster_rpm)
        coriolis = _coriolis_times_velocity(self.M, relative_velocity)
        acceleration = self._mass_inverse @ (tau - coriolis - damping - restoring)

        # Semi-implicit integration with Fossen's NED position/Euler kinematics.
        nu_next = nu + acceleration * self.dt
        self.state[6:12] = nu_next
        self.state[:3] += rotation @ nu_next[:3] * self.dt
        phi, theta, _ = eta[3:6]
        cos_theta = math.cos(theta)
        if abs(cos_theta) < 1e-6:
            cos_theta = math.copysign(1e-6, cos_theta if cos_theta else 1.0)
        euler_map = np.array([
            [1.0, math.sin(phi) * math.tan(theta), math.cos(phi) * math.tan(theta)],
            [0.0, math.cos(phi), -math.sin(phi)],
            [0.0, math.sin(phi) / cos_theta, math.cos(phi) / cos_theta],
        ])
        self.state[3:6] += euler_map @ nu_next[3:6] * self.dt
        self.resting = bool(np.linalg.norm(nu_next) < 1e-3)
        return self.state

    def run(self, seconds, thrust, current, **controls):
        if not math.isfinite(seconds) or seconds < 0.0:
            raise ValueError("run duration must be finite and non-negative")
        steps = int(seconds / self.dt)
        for _ in range(steps):
            self.step(thrust, current, **controls)
        return self.state


if __name__ == "__main__":
    sim = SixDOFUnderwaterSimulator(weight_in_water_n=0.0)
    s = sim.run(60.0, [0.0, 0.0, 0.0], [0.2, 0.05, 0.0])
    print(f"[6-DOF] 60 s neutral glider, 0.2 m/s current -> drift {np.hypot(s[0], s[1]):.1f} m")
    sim = SixDOFUnderwaterSimulator(weight_in_water_n=0.0)
    s = sim.run(60.0, [6.25, 0.0, 0.0], [0.0, 0.0, 0.0])
    print(f"[6-DOF] 60 s rim-thruster force 6.25 N -> {s[0]:.1f} m, speed {s[6]:.2f} m/s")
    sim = SixDOFUnderwaterSimulator(weight_in_water_n=0.0)
    s = sim.run(60.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                buoyancy_delta_m3=0.001)
    print(f"[6-DOF] 60 s +1 L buoyancy -> depth {s[2]:.1f} m")
