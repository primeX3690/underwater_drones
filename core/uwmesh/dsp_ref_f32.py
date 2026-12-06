"""float32 mirror of firmware/src/dsp (radix-2 FFT + the 10 hydrophone features), written to follow the Rust code
step by step. tests/test_dsp_parity.py checks it against the float64 numpy reference in edge_ai.features(), which
proves the ALGORITHM (indices, windows, rounding, f32 precision) before the Rust build is ever run."""
from __future__ import annotations
import math
import numpy as np

FS, N = 2048, 16384
_rev = {}

def _bitrev(n):
    if n not in _rev:
        bits = int(math.log2(n)); _rev[n] = np.array([int(format(i, f"0{bits}b")[::-1], 2) for i in range(n)])
    return _rev[n]

def fft_f32(re, im, inverse=False):
    n = len(re); re = np.asarray(re, np.float32)[_bitrev(n)].copy(); im = np.asarray(im, np.float32)[_bitrev(n)].copy()
    length = 2
    while length <= n:
        half = length // 2; ang = (2 * math.pi / length) * (1.0 if inverse else -1.0)
        k = np.arange(half); wr = np.cos(ang * k).astype(np.float32); wi = np.sin(ang * k).astype(np.float32)
        re = re.reshape(-1, length); im = im.reshape(-1, length)
        ar, ai = re[:, :half].copy(), im[:, :half].copy(); br, bi = re[:, half:].copy(), im[:, half:].copy()
        tr = br * wr - bi * wi; ti = br * wi + bi * wr
        re[:, half:] = ar - tr; im[:, half:] = ai - ti; re[:, :half] = ar + tr; im[:, :half] = ai + ti
        re = re.reshape(-1); im = im.reshape(-1); length *= 2
    if inverse:
        re = re / np.float32(n); im = im / np.float32(n)
    return re, im

def hann(m): return (0.5 - 0.5 * np.cos(2 * math.pi * np.arange(m) / (m - 1))).astype(np.float32)

def welch(x, nper):
    hop = nper // 2; w = hann(nper); acc = np.zeros(nper // 2 + 1, np.float64); nseg = 0
    for i in range(0, len(x) - nper + 1, hop):
        re, im = fft_f32(x[i:i + nper] * w, np.zeros(nper, np.float32))
        acc += (re[:nper // 2 + 1].astype(np.float64) ** 2 + im[:nper // 2 + 1].astype(np.float64) ** 2); nseg += 1
    return acc / nseg + 1e-12

def median(a): return float(np.median(np.asarray(a, np.float64)))

def features_f32(x):
    x = np.asarray(x, np.float32); assert len(x) == N
    P = welch(x, 1024); df = FS / 1024.0
    ks = np.arange(3, 251); Pb = P[ks]; fb = ks * df              # 5 <= f <= 500 Hz
    tot = Pb.sum(); centroid = (fb * Pb).sum() / tot
    flat = math.exp(np.mean(np.log(Pb))) / np.mean(Pb)
    k = int(np.argmax(Pb)); lo, hi = max(0, k - 12), min(len(Pb), k + 13)
    prom = 10 * math.log10(Pb[k] / (median(Pb[lo:hi]) + 1e-12))
    best = 0.0
    for step in range(150):
        f0 = 5.0 + 0.5 * step; e = 0.0
        for h in range(1, 9):
            hs = f0 * h
            if hs >= 500.0: break
            i = int(math.floor(hs / df + 0.5)); e += P[max(0, i - 1):i + 2].max()
        best = max(best, e / tot)
    low = P[5:51].sum() / P[5:501].sum()
    xd = x.astype(np.float64); xc = xd - xd.mean(); kurt = np.mean(xc ** 4) / (np.var(xc) ** 2 + 1e-12)
    pks = []
    for w in range(8):
        P2 = welch(x[w * FS:(w + 1) * FS], 512); seg = P2[2:76]; pks.append(float((2 + int(np.argmax(seg))) * (FS / 512.0)))
    pk_std = float(np.std(pks))
    ref = median(P[150:451]); bb = 10 * math.log10(np.mean(P[50:401]) / (ref + 1e-12) + 1e-12)
    re, im = fft_f32(x, np.zeros(N, np.float32))
    kk = np.arange(N); fq = np.minimum(kk, N - kk) * (FS / N); keep = (fq >= 100.0) & (fq <= 800.0)
    re = np.where(keep, re, 0).astype(np.float32); im = np.where(keep, im, 0).astype(np.float32)
    env_re, _ = fft_f32(re, im, inverse=True); env = env_re.astype(np.float64) ** 2; env -= env.mean()
    wn = (0.5 - 0.5 * np.cos(2 * math.pi * np.arange(N) / (N - 1)))
    er, ei = fft_f32((env * wn).astype(np.float32), np.zeros(N, np.float32))
    E = er[:N // 2 + 1].astype(np.float64) ** 2 + ei[:N // 2 + 1].astype(np.float64) ** 2
    seg = E[8:121]; demon = 10 * math.log10(seg.max() / (median(seg) + 1e-12))
    return np.array([math.log10(centroid), flat, prom, math.log10(fb[k]), best, low, math.log10(kurt), pk_std, bb, demon])
