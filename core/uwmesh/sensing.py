"""Layer 16 - murky-water edge sensing: low-res sonar + magnetometer -> {clutter, sea-mine, submarine, cable}.
Cameras are useless in turbid water, so the node classifies from physics-based magnetic anomaly shape, sonar target size
and acoustic emission. SYNTHETIC: validate on real survey data before use."""
from __future__ import annotations
import math
import numpy as np
from .edge_ai import MLP

CLASSES = ["clutter", "sea_mine", "submarine", "cable"]
FEATURES = ["log_peak_nT", "extent_m", "log_range_m", "sonar_len_m", "aspect", "doppler_ms", "emission_db", "decay_exp"]
MU0_4PI = 1e-7

def sample(cls: int, rng) -> np.ndarray:
    if cls == 0:       # rock / debris: weak, short, small
        m = 10 ** rng.uniform(0.3, 2.3); r = rng.uniform(4, 15); L = rng.uniform(0.3, 4); dop = 0.0; emis = rng.normal(0, 1); dec = 3
    elif cls == 1:     # sea mine: 100-1000 kg steel case, fixed or moored
        m = 10 ** rng.uniform(1.7, 3.3); r = rng.uniform(4, 18); L = rng.uniform(0.8, 2.5); dop = abs(rng.normal(0, 0.03)); emis = rng.normal(0, 1); dec = 3
    elif cls == 2:     # submarine: huge hull moment, large standoff, moving, noisy
        m = 10 ** rng.uniform(4.8, 6.3); r = rng.uniform(60, 250); L = rng.uniform(40, 110); dop = rng.uniform(0.5, 4.5); emis = rng.uniform(6, 25); dec = 3
    else:              # powered cable / iron-armoured pipeline: line source, very long, hum
        m = 10 ** rng.uniform(1.2, 2.6); r = rng.uniform(3, 14); L = rng.uniform(150, 2000); dop = 0.0; emis = rng.uniform(2, 12); dec = 1
    peak_nT = MU0_4PI * m / r ** dec * 1e9 if cls != 3 else MU0_4PI * m * 20 / r ** dec * 1e9 / 1.0
    extent = 2.0 * r if cls != 3 else L
    peak_nT *= math.exp(rng.normal(0, 0.25))
    peak_nT = max(peak_nT + rng.normal(0, 1.5), 0.5)                 # magnetometer noise ~1.5 nT
    dec_meas = dec + rng.normal(0, 0.45 if cls != 3 else 0.3)
    aspect = rng.uniform(1.0, 3.5) if cls in (0, 1) else (rng.uniform(5, 9) if cls == 2 else rng.uniform(30, 400))
    return np.array([math.log10(peak_nT), extent * math.exp(rng.normal(0, .2)), math.log10(r * math.exp(rng.normal(0, .15))),
                     L * math.exp(rng.normal(0, .15)), aspect, dop + rng.normal(0, .08), emis + rng.normal(0, 1.2), dec_meas])

def dataset(n_per_class: int, seed: int):
    rng = np.random.default_rng(seed); X, y = [], []
    for c in range(4):
        for _ in range(n_per_class): X.append(sample(c, rng)); y.append(c)
    return np.array(X), np.array(y)

def train(seed=0):
    Xtr, ytr = dataset(800, seed + 1); Xte, yte = dataset(300, seed + 2)
    m = MLP(sizes=(len(FEATURES), 16, 12, 4), seed=seed); m.fit(Xtr, ytr, epochs=150)
    pred = m.predict_proba(Xte).argmax(1); cm = np.zeros((4, 4), int)
    for a, b in zip(yte, pred): cm[a, b] += 1
    return m, float((pred == yte).mean()), cm

if __name__ == "__main__":
    m, acc, cm = train(); print(f"held-out accuracy {acc:.3f}"); print(CLASSES); print(cm)
