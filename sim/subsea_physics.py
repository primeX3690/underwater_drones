"""Fossen six-DOF dynamics in north/east/down and forward/starboard/down axes."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simulations.six_dof_underwater_sim import G, RHO, _skew


CAD_BUDGET = Path(__file__).resolve().parents[1] / 'cad/out/recommended_D0.25/mass_budget.json'


@dataclass(frozen=True)
class CadHydrostatics:
    mass_kg: float
    displacement_m3: float
    cg_body_m: np.ndarray
    inertia_at_cb_kg_m2: np.ndarray
    trim_mass_kg: float
    trim_center_m: np.ndarray
    wing_area_m2: float

    @classmethod
    def load(cls, rating_m: int = 500) -> CadHydrostatics:
        budget = json.loads(CAD_BUDGET.read_text(encoding='utf-8'))['budgets'][str(rating_m)]
        x_cb = budget['x_cb_m']
        # CAD x increases toward the stern and z is up. The body origin is the CAD CB.
        cg = np.array([x_cb - budget['x_cg_m'], 0., -budget['z_cg_m']])
        inertia = np.zeros((3, 3))
        identity = np.eye(3)
        trim_mass, trim_center = None, None
        for part in budget['components']:
            name, mass = part['name'], part['kg']
            center = np.array([x_cb - part['x_m'], 0., -part['z_m']])
            inertia += mass * (identity * (center @ center) - np.outer(center, center))
            if name.startswith('battery movable'):
                trim_mass, trim_center = mass, center
            if name.startswith('pressure hull shell'):
                radius = budget['D_m'] / 2
                radii_squared = radius**2 + (radius - budget['shell_t_mm'] / 1000)**2
                length = budget['dry1'] - budget['dry0']
                axial = mass * radii_squared / 2
                transverse = mass * (3 * radii_squared + length**2) / 12
                inertia += np.diag([axial, transverse, transverse])
            if name.startswith('wings'):
                # Symmetric panels with estimated half-wing mass centroids at y = +/-0.34 m.
                inertia += np.diag([mass * .34**2, 0., mass * .34**2])
        for mass in (budget['foam_kg'], budget['ballast_kg']):
            inertia += np.diag([mass * .05**2, mass * .05**2, 0.])
        if trim_mass is None:
            raise ValueError('CAD movable battery is missing')
        return cls(budget['total_mass_kg'], budget['displaced_mass_kg'] / RHO, cg,
                   inertia, trim_mass, trim_center, budget['wing_area_ref_m2'])

    def mass_matrix(self, trim_m: float) -> tuple[np.ndarray, np.ndarray]:
        shift = np.array([trim_m, 0., 0.])
        cg = self.cg_body_m + self.trim_mass_kg / self.mass_kg * shift
        old, new = self.trim_center_m, self.trim_center_m + shift
        inertia = self.inertia_at_cb_kg_m2 + self.trim_mass_kg * (
            np.eye(3) * (new @ new - old @ old) - np.outer(new, new) + np.outer(old, old))
        coupling = self.mass_kg * _skew(cg)
        return np.block([[self.mass_kg * np.eye(3), -coupling], [coupling, inertia]]), cg


@dataclass(frozen=True)
class OceanProfile:
    current_scale: float = 1.0
    stratified: bool = True

    def density(self, depth_m: float) -> float:
        if not self.stratified:
            return RHO
        depth = max(0., depth_m)
        temperature = 12. - 6. * np.tanh((depth - 45.) / 18.)
        salinity = 35. + .7 * np.tanh((depth - 35.) / 15.)
        # Local linearized seawater equation of state for this synthetic profile.
        return float(RHO - .23 * (temperature - 12.) + .78 * (salinity - 35.) + .0045 * depth)

    def current(self, time_s: float, depth_m: float) -> np.ndarray:
        return self.current_scale * np.array([
            .06 * np.exp(-max(0., depth_m) / 50.) + .02 * np.sin(time_s / 180.),
            .008 * np.cos(time_s / 150.), 0.,
        ])


@dataclass(frozen=True)
class Controls:
    rpm: float = 0.
    vbe_m3: float = 0.
    trim_m: float = 0.


def coriolis_product(mass: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    linear, angular = np.split(mass @ velocity, 2)
    return np.concatenate((-_skew(linear) @ velocity[3:],
                           -_skew(linear) @ velocity[:3] - _skew(angular) @ velocity[3:]))


class SubseaVehicle:
    """State at the nominal CB. Quasi-static internal trim and bounded, rate-limited actuators."""

    added_mass = np.diag([7., 37., 46., .7, 5., 6.])
    linear_drag = np.array([5., 24., 24., 1.6, 4., 5.])
    quadratic_drag = np.array([18., 95., 90., 3., 8., 10.])
    vbe_capacity_m3 = .001
    trim_limit_m = .05
    rpm_limit = 1200.

    def __init__(self, cad: CadHydrostatics, ocean: OceanProfile, position_ned_m,
                 attitude: Rotation | None = None):
        self.cad, self.ocean = cad, ocean
        self.position = np.array(position_ned_m, dtype=float, copy=True)
        self.attitude = Rotation.identity() if attitude is None else attitude
        self.velocity = np.zeros(6)
        self.specific_force = -self.attitude.inv().apply([0., 0., G])
        self.vbe_m3 = self.trim_m = self.rpm = self.power_w = 0.

    def step(self, dt: float, time_s: float, command: Controls) -> None:
        if not 0. < dt <= .1 or not np.isfinite([time_s, command.rpm, command.vbe_m3, command.trim_m]).all():
            raise ValueError('finite commands and a dynamics step in (0, 0.1] s are required')
        old_vbe = self.vbe_m3
        self.vbe_m3 = self._actuate(self.vbe_m3, command.vbe_m3, self.vbe_capacity_m3, .00015 * dt)
        self.trim_m = self._actuate(self.trim_m, command.trim_m, self.trim_limit_m, .02 * dt)
        self.rpm = self._actuate(self.rpm, command.rpm, self.rpm_limit, 400. * dt)
        rotation = self.attitude.as_matrix()
        depth = self.position[2]
        rho = self.ocean.density(depth)
        nu = self.velocity
        current_ned = self.ocean.current(time_s, depth)
        current = rotation.T @ current_ned
        relative = nu - np.r_[current, 0., 0., 0.]
        # Material derivative along the vehicle path, including rotating body axes.
        depth_speed = rotation[2] @ nu[:3]
        eps = .01
        next_current = self.ocean.current(time_s + eps, depth + eps * depth_speed)
        current_dot = rotation.T @ ((next_current - current_ned) / eps) - _skew(nu[3:]) @ current
        rigid_mass, cg = self.cad.mass_matrix(self.trim_m)
        added_mass = self.added_mass * (rho / RHO)
        gravity = rotation[2] * self.cad.mass_kg * G
        buoyancy = -rotation[2] * rho * G * (self.cad.displacement_m3 + self.vbe_m3)
        hydrostatics = np.r_[gravity + buoyancy, _skew(cg) @ gravity]
        damping = rho / RHO * (self.linear_drag + self.quadratic_drag * np.abs(relative)) * relative
        surge, _, heave = relative[:3]
        alpha = np.arctan2(heave, max(.02, surge))
        lift = (.5 * rho * (surge**2 + heave**2) * self.cad.wing_area_m2
                * np.clip(3. * alpha, -.85, .85)) if surge > 0. else 0.
        # Lift is perpendicular to the fore-aft flow. Drag is handled by D(nu_r).
        flow_speed = max(1e-9, np.hypot(surge, heave))
        lift_body = lift * np.array([heave, 0., -surge]) / flow_speed
        rps = self.rpm / 60.
        thrust = .15 * rho * .17**4 * rps * abs(rps)
        # The aft vertical fin opposes sideslip at its own lever arm.
        fin_x = -.78
        sway_at_fin = relative[1] + fin_x * relative[5]
        fin_force_y = -.5 * rho * abs(surge) * .065 * 2.5 * sway_at_fin
        forces = np.r_[lift_body + [thrust, fin_force_y, 0.], 0., 0., fin_x * fin_force_y]
        acceleration = np.linalg.solve(rigid_mass + added_mass,
            forces + hydrostatics - damping - coriolis_product(rigid_mass, nu)
            - coriolis_product(added_mass, relative) + added_mass @ np.r_[current_dot, 0., 0., 0.])
        self.specific_force = acceleration[:3] + _skew(nu[3:]) @ nu[:3] - rotation[2] * G
        self.velocity = nu + acceleration * dt
        self.attitude = self.attitude * Rotation.from_rotvec((nu[3:] + self.velocity[3:]) * (.5 * dt))
        self.position += self.attitude.apply((nu[:3] + self.velocity[:3]) * (.5 * dt))
        # Static propulsor power proxy plus pump pressure work and electronics.
        pump_w = (101325. + rho * G * max(0., depth)) * max(0., self.vbe_m3 - old_vbe) / (.55 * dt)
        self.power_w = float(5. + .000022 * abs(rps)**3 * rho + pump_w)

    @staticmethod
    def _actuate(value: float, command: float, limit: float, travel: float) -> float:
        goal = min(limit, max(-limit, command))
        return value + min(travel, max(-travel, goal - value))
