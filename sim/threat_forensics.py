"""Evidence fusion for synthetic vehicle-health and marine-contact incidents."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class LastGasp:
    incident_id: int
    peak_accel_mps2: float
    speed_change_mps: float
    supply_fraction: float


@dataclass(frozen=True)
class HydrophoneObservation:
    incident_id: int
    low_band_fraction: float
    middle_band_fraction: float
    signal_to_noise_db: float


def synthetic_incident(kind: str, incident_id: int, velocity_body) -> tuple[LastGasp, np.ndarray]:
    """Produce bench test fixtures in arbitrary units and a synthetic IMU summary."""
    t = np.arange(1024) / 2048.
    velocity = float(np.linalg.norm(velocity_body))
    if kind == 'mechanical':
        trace = .5 * np.sin(2. * np.pi * 300. * t) * np.exp(-8. * t)
        gasp = LastGasp(incident_id, 1.2 + velocity, .1 + .2 * velocity, .23)
    elif kind == 'marine':
        trace = .36 * np.sin(2. * np.pi * (65. * t + 38. * t**2)) * np.sin(2. * np.pi * t)**2
        gasp = LastGasp(incident_id, 2.4 + velocity, .28 + .15 * velocity, .94)
    elif kind == 'unknown':
        trace = .05 * (np.sin(2. * np.pi * 72. * t) + np.sin(2. * np.pi * 330. * t))
        gasp = LastGasp(incident_id, 1.8 + velocity, .2, .65)
    else:
        raise ValueError('unknown vehicle-health fixture')
    return gasp, trace


def hear_incident(incident_id: int, trace: np.ndarray, range_m: float,
                  rng: np.random.Generator) -> HydrophoneObservation:
    signal = trace / (1. + range_m / 8.)
    background = rng.normal(0., .012, len(trace))
    samples = signal + background
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))**2
    frequencies = np.fft.rfftfreq(len(samples), 1. / 2048.)
    total = max(1e-12, spectrum[1:].sum())
    low = spectrum[(frequencies >= 45.) & (frequencies < 145.)].sum() / total
    middle = spectrum[(frequencies >= 235.) & (frequencies < 375.)].sum() / total
    # Estimate the in-band / background ratio from the received recording.
    noise_floor = max(1e-12, float(np.median(spectrum[frequencies > 500.])))
    snr_db = 10. * np.log10(max(1e-12, float(np.max(spectrum[1:]))) / noise_floor)
    return HydrophoneObservation(incident_id, float(low), float(middle), float(snr_db))


@dataclass
class Incident:
    node: int
    when_s: float
    last_gasp: LastGasp | None = None
    witnesses: dict[int, HydrophoneObservation] = field(default_factory=dict)

    def evaluate(self) -> dict:
        """Require agreement from independent receivers and a matching last gasp."""
        gasp = self.last_gasp
        usable = {node: obs for node, obs in self.witnesses.items()
                  if node != self.node and obs.signal_to_noise_db >= 13.}
        marine = [node for node, obs in usable.items() if obs.low_band_fraction >= .60]
        mechanical = [node for node, obs in usable.items() if obs.middle_band_fraction >= .60]
        cause, agreement = 'inconclusive', []
        if gasp and len(marine) >= 2 and not mechanical and gasp.supply_fraction > .8 and gasp.speed_change_mps < .55:
            cause, agreement = 'possible_marine_life_contact', marine
        if gasp and len(mechanical) >= 2 and not marine and gasp.supply_fraction < .4:
            cause, agreement = 'environmental_or_mechanical_failure', mechanical
        return dict(cause=cause, corroborated=bool(agreement), last_gasp_received=gasp is not None,
                    witness_nodes=sorted(usable), agreeing_nodes=sorted(agreement),
                    imu_peak_mps2=None if gasp is None else gasp.peak_accel_mps2,
                    supply_fraction=None if gasp is None else gasp.supply_fraction)
