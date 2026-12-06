"""Layer 5 - edge AI: hydrophone DSP features + tiny MLP + temporal confirmation.

Pipeline on the node (all cheap enough for a Cortex-M class MCU):
   8 s window @ 2 kHz -> Welch PSD -> 10 features -> MLP(10-24-12-4) -> softmax
   -> N-of-M temporal confirmation -> alert.
Classes: 0 ambient, 1 biologic (whales/shrimp), 2 surface_ship, 3 submarine (THREAT).

SYNTHETIC DATA WARNING: signals below are physically-motivated but synthetic. Reported accuracy
is a software-regression baseline, NOT an operational performance claim. Train on real
hydrophone recordings (e.g. public ocean-acoustic archives + navy-provided signatures) before use.
"""
from __future__ import annotations
import json, math
import numpy as np

FS = 2048          # power-of-two window (16384 samples) so the MCU can use a plain radix-2 FFT
WIN_S = 8
N = FS * WIN_S
CLASSES = ["ambient", "biologic", "surface_ship", "submarine"]
FEATURE_NAMES = ["log_centroid", "flatness", "tonal_prom_db", "log_peak_hz", "harmonicity",
                 "lowband_ratio", "kurtosis", "peak_hz_std", "bb_excess_db", "demon_prom_db"]

# ------------------------------------------------------------------ synthetic signal generators
def _colored_noise(rng, slope_db_oct=-3.0):
    spec = rng.normal(size=N // 2 + 1) + 1j * rng.normal(size=N // 2 + 1)
    f = np.fft.rfftfreq(N, 1 / FS); f[0] = f[1]
    spec *= f ** (slope_db_oct / 6.0206)      # power slope dB/octave -> amplitude exponent
    x = np.fft.irfft(spec, N)
    return x / np.std(x)

def _tone(t, f, harmonics=1, decay=0.6, phase_rng=None, fm=None):
    x = np.zeros_like(t)
    base_phase = 2 * np.pi * f * t if fm is None else 2 * np.pi * np.cumsum(f + fm) / FS
    for h in range(1, harmonics + 1):
        x += (decay ** (h - 1)) * np.sin(h * base_phase + (phase_rng.uniform(0, 6.28) if phase_rng else 0))
    return x / max(np.std(x), 1e-9)

def synth(cls: int, snr_db: float, rng) -> np.ndarray:
    """Return N samples; noise floor = unit-variance colored ambient; target scaled to snr_db (band power)."""
    t = np.arange(N) / FS
    amb = _colored_noise(rng, rng.uniform(-4.5, -2.0))
    if cls == 0:
        return amb
    a = 10 ** (snr_db / 20.0)
    if cls == 1:  # biologic: blue whale tonal / fin whale pulses / shrimp snaps
        kind = rng.integers(0, 3)
        if kind == 0:     # blue whale ~17-19 Hz, slow downsweep, weak 2nd harmonic
            f0 = rng.uniform(16.5, 19.5)
            fm = -np.linspace(0, rng.uniform(1.0, 3.0), N)
            sig = _tone(t, f0, int(rng.integers(1, 5)), rng.uniform(0.2, 0.8), rng, fm)
        elif kind == 1:   # fin whale 20 Hz 1 s pulses every ~ 10-14 s -> a few pulses per window
            sig = np.zeros(N)
            for st in np.arange(rng.uniform(0, 3), WIN_S, rng.uniform(2.5, 4.5)):
                m = (t >= st) & (t < st + 1.0)
                sig[m] += np.sin(2 * np.pi * (rng.uniform(18, 24)) * t[m]) * np.hanning(m.sum())
            sig /= max(np.std(sig), 1e-9)
        else:             # snapping shrimp: sparse broadband clicks
            sig = np.zeros(N)
            idx = rng.integers(0, N - 50, size=rng.integers(15, 60))
            for i in idx:
                sig[i:i + 20] += rng.normal(size=20) * np.hanning(20) * rng.uniform(2, 8)
            sig /= max(np.std(sig), 1e-9)
        return amb + a * sig
    if cls == 2:  # surface ship: loud cavitation broadband + many strong tonal harmonics, strong DEMON
        f0 = rng.uniform(8.0, 62.0)
        tonal = _tone(t, f0 * (1 + 0.0003 * rng.normal()), int(rng.integers(2, 12)), rng.uniform(0.6, 0.9), rng)
        bb = _colored_noise(rng, rng.uniform(-3.0, -1.0))
        blade = rng.uniform(3.0, 7.0)
        mod = 1 + 0.7 * np.sin(2 * np.pi * blade * t + rng.uniform(0, 6.28))
        sig = 0.55 * tonal + 0.85 * bb * mod
        return amb + 1.15 * a * sig / np.std(sig)
    # submarine: stable machinery lines (50/60 Hz family) w/ harmonics, weak broadband, weak DEMON
    f0 = (rng.choice([50.0, 25.0, 60.0, 30.0]) if rng.random() < 0.6 else rng.uniform(18.0, 70.0)) * (1 + rng.normal(0, 0.002))
    tonal = _tone(t, f0, int(rng.integers(2, 8)), rng.uniform(0.5, 0.9), rng)
    bb = _colored_noise(rng, -2.0) * (1 + 0.15 * np.sin(2 * np.pi * rng.uniform(1.5, 3.5) * t))
    sig = 0.9 * tonal + 0.25 * bb
    return amb + a * sig / np.std(sig)

# ------------------------------------------------------------------ features
def _welch(x, nper=1024):
    w = np.hanning(nper); hop = nper // 2
    segs = [x[i:i + nper] * w for i in range(0, len(x) - nper + 1, hop)]
    P = np.mean([np.abs(np.fft.rfft(s)) ** 2 for s in segs], axis=0)
    return np.fft.rfftfreq(nper, 1 / FS), P + 1e-12

def features(x: np.ndarray) -> np.ndarray:
    f, P = _welch(x)
    band = (f >= 5) & (f <= 500)
    fb, Pb = f[band], P[band]
    tot = Pb.sum()
    centroid = (fb * Pb).sum() / tot
    flat = np.exp(np.mean(np.log(Pb))) / np.mean(Pb)
    k = int(np.argmax(Pb))
    lo, hi = max(0, k - 12), min(len(Pb), k + 13)
    prom = 10 * np.log10(Pb[k] / (np.median(Pb[lo:hi]) + 1e-12))
    # harmonicity: best comb (f0 in 5..80 Hz) fraction of in-band power
    df = f[1] - f[0]
    best = 0.0
    for f0 in np.arange(5.0, 80.0, 0.5):
        hs = f0 * np.arange(1, 9)
        hs = hs[hs < 500]
        idx = np.floor(hs / df + 0.5).astype(int)      # round-half-up (same as the Rust port; np.round is half-to-even)
        e = sum(P[max(0, i - 1):i + 2].max() for i in idx)
        best = max(best, e / tot)
    low = P[(f >= 10) & (f <= 100)].sum() / P[(f >= 10) & (f <= 1000)].sum()
    xc = x - x.mean()
    kurt = np.mean(xc ** 4) / (np.var(xc) ** 2 + 1e-12)
    # peak-frequency wobble across 1 s sub-windows (whale FM vs stable machinery)
    pks = []
    for i in range(0, N - FS + 1, FS):
        ff, PP = _welch(x[i:i + FS], 512)
        m = (ff >= 5) & (ff <= 300)
        pks.append(ff[m][np.argmax(PP[m])])
    pk_std = float(np.std(pks))
    # broadband excess over a nominal -3 dB/oct ambient reference at the same band
    ref = np.median(P[(f >= 300) & (f <= 900)])
    bb_excess = 10 * np.log10(np.mean(P[(f >= 100) & (f <= 800)]) / (ref + 1e-12) + 1e-12)
    # DEMON: envelope of 100-800 Hz band, spectral prominence 1-15 Hz
    Xf = np.fft.rfft(x); ff2 = np.fft.rfftfreq(N, 1 / FS)
    Xf[(ff2 < 100) | (ff2 > 800)] = 0
    env = np.abs(np.fft.irfft(Xf, N)) ** 2
    env -= env.mean()
    E = np.abs(np.fft.rfft(env * np.hanning(N))) ** 2
    fe = np.fft.rfftfreq(N, 1 / FS)
    m = (fe >= 1) & (fe <= 15)
    demon = 10 * np.log10(E[m].max() / (np.median(E[m]) + 1e-12))
    return np.array([math.log10(centroid), flat, prom, math.log10(fb[k]), best, low,
                     math.log10(kurt), pk_std, bb_excess, demon], dtype=np.float64)

# ------------------------------------------------------------------ tiny MLP (numpy, Adam)
class MLP:
    def __init__(self, sizes=(10, 24, 12, 4), seed=0):
        r = np.random.default_rng(seed)
        self.W = [r.normal(0, math.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.mu = np.zeros(sizes[0]); self.sd = np.ones(sizes[0])

    def forward(self, X, keep=False):
        a = (X - self.mu) / self.sd; acts = [a]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            a = np.maximum(z, 0) if i < len(self.W) - 1 else z
            acts.append(a)
        z = acts[-1] - acts[-1].max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        return (p, acts) if keep else p

    def fit(self, X, y, epochs=300, lr=0.01, l2=1e-4, seed=0):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        mW = [np.zeros_like(w) for w in self.W]; vW = [np.zeros_like(w) for w in self.W]
        mb = [np.zeros_like(b) for b in self.b]; vb = [np.zeros_like(b) for b in self.b]
        Y = np.eye(self.W[-1].shape[1])[y]; n = len(X); t = 0
        r = np.random.default_rng(seed)
        for ep in range(epochs):
            idx = r.permutation(n)
            for s in range(0, n, 128):
                bi = idx[s:s + 128]
                p, acts = self.forward(X[bi], keep=True)
                d = (p - Y[bi]) / len(bi); t += 1
                for i in range(len(self.W) - 1, -1, -1):
                    gW = acts[i].T @ d + l2 * self.W[i]; gb = d.sum(0)
                    if i > 0:
                        d = (d @ self.W[i].T) * (acts[i] > 0)
                    for P_, g, m, v in ((self.W, gW, mW, vW), (self.b, gb, mb, vb)):
                        m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g
                        P_[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if ep == epochs // 2:
                lr *= 0.3

    def predict_proba(self, X): return self.forward(X)

    def to_json(self):
        return dict(classes=CLASSES, features=FEATURE_NAMES, mu=self.mu.tolist(), sd=self.sd.tolist(),
                    layers=[dict(W=w.tolist(), b=b.tolist()) for w, b in zip(self.W, self.b)])

    @staticmethod
    def from_json(d):
        sizes = [len(d["mu"])] + [len(l["b"]) for l in d["layers"]]
        m = MLP(tuple(sizes)); m.mu, m.sd = np.array(d["mu"]), np.array(d["sd"])
        m.W = [np.array(l["W"]) for l in d["layers"]]; m.b = [np.array(l["b"]) for l in d["layers"]]
        return m

def make_dataset(n_per_class: int, seed: int, snr_range=(-20.0, 4.0), interferer_p: float = 0.4, return_snr=False):
    """Hard-ish synthetic set: low SNR, overlapping parameters, distant-shipping interference."""
    rng = np.random.default_rng(seed); X, y, S = [], [], []
    for c in range(4):
        for _ in range(n_per_class):
            snr = rng.uniform(*snr_range)
            x = synth(c, snr, rng)
            if rng.random() < interferer_p:
                x = x + synth(2, rng.uniform(-16.0, -6.0), rng)      # distant merchant ship in the background
            X.append(features(x)); y.append(c); S.append(snr)
    out = (np.array(X), np.array(y))
    return out + (np.array(S),) if return_snr else out

def accuracy_by_snr(model, X, y, snr, edges=(-20, -14, -8, -2, 4)):
    pred = model.predict_proba(X).argmax(1); res = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (snr >= lo) & (snr < hi) & (y > 0)           # ambient has no 'signal SNR'
        res.append((lo, hi, float((pred[m] == y[m]).mean()) if m.any() else float("nan")))
    return res

# ------------------------------------------------------------------ temporal confirmation
class Confirmer:
    """Alert only if >= n of the last m windows say 'submarine' with p >= p_min. Kills one-off false alarms
    and saves the (non-silent!) transmit."""
    def __init__(self, n=3, m=4, p_min=0.80):
        self.n, self.m, self.p_min, self.hist = n, m, p_min, []
    def update(self, probs: np.ndarray) -> bool:
        self.hist.append(float(probs[3] >= self.p_min and probs.argmax() == 3))
        self.hist = self.hist[-self.m:]
        return sum(self.hist) >= self.n
    def reset(self): self.hist = []

def export_rust_consts(model: MLP, path: str):
    """Emit a no_std Rust file with weights as consts (no ONNX runtime needed on the MCU)."""
    L = ["// AUTO-GENERATED by core/uwmesh/edge_ai.py - do not edit", "pub const N_IN: usize = %d;" % len(model.mu)]
    def arr(name, a):
        flat = ", ".join(f"{v:.6e}" for v in np.asarray(a).ravel())
        L.append(f"pub const {name}: [f32; {np.asarray(a).size}] = [{flat}];")
    arr("MU", model.mu); arr("SD", model.sd)
    for i, (w, b) in enumerate(zip(model.W, model.b)):
        L.append(f"pub const L{i}_IN: usize = {w.shape[0]}; pub const L{i}_OUT: usize = {w.shape[1]};")
        arr(f"L{i}_W", w); arr(f"L{i}_B", b)     # W row-major [in][out]
    L.append(f"pub const N_LAYERS: usize = {len(model.W)};")
    open(path, "w").write("\n".join(L) + "\n")

if __name__ == "__main__":
    import sys, os
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    print("generating synthetic dataset ...")
    Xtr, ytr = make_dataset(500, 1); Xte, yte, ste = make_dataset(150, 2, return_snr=True)
    m = MLP(); m.fit(Xtr, ytr, epochs=250)
    pred = m.predict_proba(Xte).argmax(1); print(f"held-out accuracy: {(pred == yte).mean():.3f}")
    cm = np.zeros((4, 4), int)
    for a, b in zip(yte, pred): cm[a, b] += 1
    print("confusion (rows true, cols pred):", CLASSES); print(cm)
    for lo, hi, a in accuracy_by_snr(m, Xte, yte, ste): print(f"  signal SNR [{lo:+d},{hi:+d}) dB: acc {a:.2f}")
    sub = yte == 3; print(f"submarine recall {((pred==3)&sub).sum()/sub.sum():.2f}, false-sub rate on non-sub {((pred==3)&~sub).sum()/(~sub).sum():.3f}")
    json.dump(m.to_json(), open(os.path.join(out, "edge_sonar_model.json"), "w"))
    export_rust_consts(m, os.path.join(out, "model_weights.rs"))
