"""Tiny dependency-free mesh kit (numpy only): revolve, box, lofted wing, rotation, volume/centroid, STL/OBJ writers."""
from __future__ import annotations
import math, struct
import numpy as np

class Mesh:
    def __init__(self, V, F, name="part", color="#888888"):
        self.V = np.asarray(V, float); self.F = np.asarray(F, int); self.name, self.color = name, color
        if self.volume() < 0: self.F = self.F[:, ::-1]
    def volume(self):
        a, b, c = (self.V[self.F[:, i]] for i in range(3)); return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)
    def centroid(self):
        a, b, c = (self.V[self.F[:, i]] for i in range(3)); v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
        return ((a + b + c) / 4 * v[:, None]).sum(0) / v.sum()
    def is_closed_oriented(self):
        from collections import Counter
        e = Counter(); 
        for t in self.F:
            for i in range(3): e[(t[i], t[(i + 1) % 3])] += 1
        return all(n == 1 and e.get((b, a), 0) == 1 for (a, b), n in e.items())
    def bounds(self): return self.V.min(0), self.V.max(0)
    def moved(self, d): return Mesh(self.V + np.asarray(d, float), self.F, self.name, self.color)
    def rotated_x(self, ang):
        c, s = math.cos(ang), math.sin(ang); R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]); return Mesh(self.V @ R.T, self.F, self.name, self.color)

def revolve(profile, nseg=48, closed=False, name="rev", color="#888888"):
    """Revolve (x, r) points about the x axis. r == 0 collapses to one apex vertex."""
    V, rings = [], []
    for x, r in profile:
        if r < 1e-9: rings.append([len(V)]); V.append((x, 0.0, 0.0))
        else:
            rings.append(list(range(len(V), len(V) + nseg)))
            V += [(x, r * math.cos(2 * math.pi * j / nseg), r * math.sin(2 * math.pi * j / nseg)) for j in range(nseg)]
    F = []
    pairs = list(zip(range(len(profile) - 1), range(1, len(profile)))) + ([(len(profile) - 1, 0)] if closed else [])
    for i0, i1 in pairs:
        A, B = rings[i0], rings[i1]
        for j in range(nseg):
            j2 = (j + 1) % nseg
            if len(A) == 1: F.append((A[0], B[j2], B[j]))       # apex fan, outward
            elif len(B) == 1: F.append((A[j], A[j2], B[0]))
            else: F += [(A[j], A[j2], B[j2]), (A[j], B[j2], B[j])]
    if not closed:
        for ring, sign in ((rings[0], -1), (rings[-1], +1)):
            if len(ring) == 1: continue
            cx = V[ring[0]][0]; cidx = len(V); V.append((cx, 0.0, 0.0))
            for j in range(nseg):
                j2 = (j + 1) % nseg; F.append((cidx, ring[j2], ring[j]) if sign < 0 else (cidx, ring[j], ring[j2]))
    return Mesh(V, F, name, color)

def box(center, size, name="box", color="#888888"):
    cx, cy, cz = center; sx, sy, sz = (s / 2 for s in size)
    V = [(cx + dx * sx, cy + dy * sy, cz + dz * sz) for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)]
    F = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return Mesh(V, F, name, color)

def cylinder(x0, x1, r, y=0.0, z=0.0, nseg=32, name="cyl", color="#888888"):
    return revolve([(x0, r), (x1, r)], nseg, name=name, color=color).moved((0, y, z))

def naca00xx(t=0.12, n=18):
    x = (1 - np.cos(np.linspace(0, math.pi, n + 1))) / 2
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    up = list(zip(x, yt)); lo = list(zip(x[::-1], -yt[::-1]))
    return up + lo[1:-1]                                            # closed polygon, LE -> TE -> LE

def wing(y_root, y_tip, c_root, c_tip, x_le_root, x_le_tip, z=0.0, t=0.12, name="wing", color="#2c6fbb"):
    poly = naca00xx(t); M = len(poly); V = []
    for (y, c, xl) in ((y_root, c_root, x_le_root), (y_tip, c_tip, x_le_tip)):
        V += [(xl + px * c, y, z + py * c) for px, py in poly]
    F = []
    for j in range(M):
        j2 = (j + 1) % M; F += [(j, j2, M + j2), (j, M + j2, M + j)]
    cr, ct = len(V), len(V) + 1
    V.append(tuple(np.mean(V[:M], axis=0))); V.append(tuple(np.mean(V[M:2 * M], axis=0)))
    for j in range(M):
        j2 = (j + 1) % M; F.append((cr, j2, j)); F.append((ct, M + j, M + j2))
    return Mesh(V, F, name, color)

def write_stl(meshes, path, name="part"):
    F = sum(len(m.F) for m in meshes)
    with open(path, "wb") as f:
        f.write(name.encode()[:80].ljust(80, b" ")); f.write(struct.pack("<I", F))
        for m in meshes:
            for t in m.F:
                a, b, c = m.V[t]; n = np.cross(b - a, c - a); nn = np.linalg.norm(n); n = n / nn if nn > 0 else n
                f.write(struct.pack("<12fH", *n, *a, *b, *c, 0))

def write_obj(meshes, path):
    with open(path, "w") as f:
        off = 1
        for m in meshes:
            f.write(f"o {m.name}\n"); [f.write(f"v {x:.5f} {y:.5f} {z:.5f}\n") for x, y, z in m.V]
            [f.write(f"f {a + off} {b + off} {c + off}\n") for a, b, c in m.F]; off += len(m.V)
