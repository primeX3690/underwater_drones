"""Python implementations of the new safety and diagnostic frame interfaces."""

from binascii import crc_hqx
from dataclasses import dataclass
import math
import struct


CAUSES = ('inconclusive', 'possible_marine_life_contact', 'environmental_or_mechanical_failure')


def diagnostic_frame(incident, gasp, report):
    def quantize(value, scale):
        return int(min(65535, max(0., value * scale) + .5)) if math.isfinite(value) else 0

    nodes = report['witness_nodes']
    flags = int(gasp is not None) | (int(report['corroborated']) << 1)
    measurements = (0, 0, 0) if gasp is None else (
        quantize(gasp.peak_accel_mps2, 100.), quantize(gasp.speed_change_mps, 100.),
        quantize(gasp.supply_fraction, 1000.))
    mask = sum(1 << i for i, node in enumerate(nodes) if node in report['agreeing_nodes'])
    header = struct.pack('<BBBBHHHHBB8H', 1, CAUSES.index(report['cause']), flags, len(nodes),
                         incident, *measurements, mask, 0, *nodes, *([0] * (8 - len(nodes))))
    return header + struct.pack('<H', crc_hqx(header, 0xffff))


@dataclass(frozen=True)
class SafetyStatus:
    reasons: int
    depth_warning: bool

    @property
    def ascent_requested(self):
        return self.reasons != 0

    @property
    def thruster_inhibit(self):
        return self.ascent_requested

    @property
    def simulated_ballast_release(self):
        return bool(self.reasons & 3)


class SafetyGuard:
    def __init__(self, rating, operating_limit, minimum_charge):
        self.rating = rating
        self.operating_limit = operating_limit
        self.minimum_charge = minimum_charge
        self.reasons = 0

    def _valid(self, depth, charge):
        return (math.isfinite(depth) and depth >= 0. and math.isfinite(self.rating)
                and 0. < self.operating_limit < .9 * self.rating
                and 0. <= charge <= 1. and 0. < self.minimum_charge < 1.)

    def update(self, depth, wet, charge):
        valid = self._valid(depth, charge)
        if not valid:
            self.reasons |= 8
        if valid and depth >= .9 * self.rating:
            self.reasons |= 1
        if wet:
            self.reasons |= 2
        if valid and charge <= self.minimum_charge:
            self.reasons |= 4
        return SafetyStatus(self.reasons, valid and depth > self.operating_limit)

    def reset(self, depth, wet, charge):
        if not self._valid(depth, charge) or wet or charge <= self.minimum_charge or depth > self.operating_limit:
            return False
        self.reasons = 0
        return True


@dataclass(frozen=True)
class DockAlignment:
    capture_ready: bool = False
    inductive_ready: bool = False
    forward_request: float = 0.
    yaw_request: float = 0.


def align_dock(range_m, incidence, speed, restrained, inhibited):
    if inhibited or not 0. <= range_m <= 3. or not math.isfinite(incidence) or not math.isfinite(speed) or speed < 0.:
        return DockAlignment()
    angle = abs(incidence)
    slow = speed <= .20
    ready = slow and range_m <= .20 and angle <= .25
    if restrained:
        return DockAlignment(ready, slow and range_m <= .25 and angle <= .55)
    surge = min(1., max(0., (range_m - .20) / 2.)) if slow and not ready and angle <= .25 else 0.
    return DockAlignment(ready, False, surge, min(1., max(-1., -incidence / .55)))
