"""Synthetic seabed inspection streams in a small, fictional survey site."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .subsea_comms_nav import SOUND_SPEED_MPS
from .subsea_physics import SubseaVehicle


@dataclass(frozen=True)
class SurveySite:
    bottom_depth_m: float = 64.
    cable_east_m: float = 34.
    cable_burial_m: float = .65
    pipe_east_m: float = 42.
    pipe_radius_m: float = .35
    anomaly_north_m: float = 22.
    has_pipe_anomaly: bool = True
    attenuation_per_m: float = .32

    def pipe_height(self, east_m):
        offset = np.asarray(east_m) - self.pipe_east_m
        upper_arc = np.sqrt(np.maximum(0., self.pipe_radius_m**2 - offset**2))
        return np.where(np.abs(offset) <= self.pipe_radius_m, .28 + upper_arc, 0.)


class InspectionPayload:
    """Measurement generation and threshold-based inspection candidates."""

    def __init__(self, site: SurveySite, rng: np.random.Generator):
        self.site, self.rng = site, rng

    def sample(self, time_s: float, vehicle: SubseaVehicle, navigation_position,
               navigation_attitude) -> tuple[dict, list[dict]]:
        pose = vehicle.position
        altitude_m = float(self.site.bottom_depth_m - pose[2])
        scan = self.side_scan(vehicle, altitude_m)
        magnetic = self.magnetic_field(pose)
        laser = self.laser_line(vehicle, altitude_m)
        stream = dict(t=time_s, altitude_m=altitude_m, side_scan=scan, magnetic_anomaly_nt=magnetic, laser=laser)
        location = dict(position_ned_m=np.asarray(navigation_position).tolist())
        candidates = []
        magnetic_magnitude = math.hypot(*magnetic)
        if magnetic_magnitude > 32.:
            pipe = abs(navigation_position[1] - self.site.pipe_east_m)
            cable = abs(navigation_position[1] - self.site.cable_east_m)
            asset = 'survey pipeline' if pipe < cable else 'survey cable'
            if min(pipe, cable) <= 4.:
                candidates.append(dict(kind='magnetic_corridor_contact', asset=asset,
                                       magnitude_nt=magnetic_magnitude, **location))
        if laser:
            points = navigation_attitude.apply(laser['line_body_m'])
            bottom = np.quantile(points[:, 2], .7)
            profile = bottom - points[:, 2]
            pipe_returns = points[profile > .20, 1]
            if len(pipe_returns) >= 3:
                center = (float(np.min(pipe_returns)) + float(np.max(pipe_returns))) / 2.
                interior = np.abs(points[:, 1] - center) < self.site.pipe_radius_m * .70
                expected = self.site.pipe_height(points[interior, 1] - center + self.site.pipe_east_m)
                residual = expected - profile[interior]
                if np.count_nonzero(residual > .077) >= 2:
                    candidates.append(dict(kind='possible_surface_deformation', asset='survey pipeline',
                                           deviation_m=float(np.max(residual)), **location))
            if laser['backscatter_index'] > .26:
                candidates.append(dict(kind='possible_leak_indicator', asset='survey pipeline',
                                       backscatter_index=laser['backscatter_index'], **location))
        return stream, candidates

    def side_scan(self, vehicle: SubseaVehicle, altitude_m: float) -> dict | None:
        slant_m = np.arange(1., 25.5, .5)
        scale = vehicle.attitude.as_matrix()[2, 2]
        if altitude_m <= 0. or altitude_m >= slant_m[-1] or scale < .75:
            return None
        cross_track = np.sqrt(np.maximum(0., slant_m**2 - altitude_m**2))
        result = dict(slant_range_m=slant_m.tolist(), two_way_delay_ms=(2000. * slant_m / SOUND_SPEED_MPS).tolist())
        forward = vehicle.attitude.as_matrix()[:, 0]
        heading = math.atan2(forward[1], forward[0])
        for side, sign in (('port', -1.), ('starboard', 1.)):
            north = vehicle.position[0] - sign * cross_track * math.sin(heading)
            east = vehicle.position[1] + sign * cross_track * math.cos(heading)
            texture = .22 + .045 * np.sin(.8 * east + .31 * north)
            exposed = .75 * np.exp(-.5 * ((east - self.site.pipe_east_m) / .48)**2)
            if self.site.cable_burial_m <= 0.:
                exposed += .42 * np.exp(-.5 * ((east - self.site.cable_east_m) / .23)**2)
            # Range-normalized backscatter with finite attenuation and bottom-return noise.
            values = (texture + exposed) * np.exp(-.045 * slant_m) + self.rng.normal(0., .016, len(east))
            result[side] = np.where(slant_m >= altitude_m, np.clip(values, 0., 1.), 0.).tolist()
        return result

    def magnetic_field(self, pose) -> list[float]:
        east, depth = pose[1:3]
        field = self.rng.normal(0., 2.5, 2)
        for axis, burial, strength in ((self.site.cable_east_m, self.site.cable_burial_m, 650.),
                                       (self.site.pipe_east_m, -.28, 1300.)):
            delta_east = east - axis
            delta_down = depth - self.site.bottom_depth_m - burial
            r2 = max(.2, delta_east**2 + delta_down**2)
            # Transverse dipole approximation integrated along a straight asset (1/r² field).
            field += strength / r2**2 * np.array([2. * delta_east * delta_down,
                                                   delta_down**2 - delta_east**2])
        return field.tolist()

    def laser_line(self, vehicle: SubseaVehicle, altitude_m: float) -> dict | None:
        site = self.site
        rotation = vehicle.attitude.as_matrix()
        if not .45 <= altitude_m <= 4.5 or rotation[2, 2] < .85:
            return None
        if math.exp(-2. * site.attenuation_per_m * altitude_m) < .12:
            return None
        # Intersect a body-fixed fan with the seabed and the upper pipe surface.
        rays = np.column_stack((np.zeros(41), np.linspace(-.72, .72, 41), np.ones(41))) @ rotation.T
        if (rays[:, 2] <= .2).any():
            return None
        pose = vehicle.position
        ranges = altitude_m / rays[:, 2]
        dent = 0.
        if site.has_pipe_anomaly:
            dent = .16 * math.exp(-.5 * ((pose[0] - site.anomaly_north_m) / 1.15)**2)
        # Find the first ray/surface intersection. The depth of the surface is
        # discontinuous where the pipe silhouette begins, so bracket by sampling.
        distances = ranges[None, :] * np.linspace(0., 1., 97)[:, None]
        points = pose + distances[..., None] * rays[None, :, :]
        height = site.pipe_height(points[..., 1])
        height -= dent * np.exp(-.5 * ((points[..., 1] - site.pipe_east_m) / .18)**2) * (height > 0.)
        hit = points[..., 2] >= site.bottom_depth_m - height - 1e-9
        line = points[np.argmax(hit, axis=0), np.arange(len(rays))].copy()
        line[:, 2] += self.rng.normal(0., .008, len(line))
        seen_pipe = np.any(line[:, 2] < site.bottom_depth_m - .12)
        plume = .0
        if seen_pipe and site.has_pipe_anomaly:
            plume = .52 * math.exp(-.5 * ((pose[0] - site.anomaly_north_m) / .8)**2)
        backscatter = np.clip(.08 + plume + self.rng.normal(0., .018), 0., 1.)
        return dict(line_body_m=((line - pose) @ rotation).tolist(), backscatter_index=float(backscatter))
