"""Layer 14 - low-bandwidth swarm coordination: tiny packets, dead-man heartbeat, deterministic self-healing.

Idea: the whole task allocation is a PURE FUNCTION of a 16-bit 'alive mask' (who is believed alive). Every drone holds one
mask, computes the same patrol slots locally, and only the mask (2 bytes) plus 8-byte heartbeats cross the water.
No leader election, no negotiation rounds, so packet loss only delays convergence and never deadlocks.
"""
from __future__ import annotations
import math, random, struct
from dataclasses import dataclass, field
from . import acoustics as ac

SWARM_MODEM = ac.ModemSpec(center_hz=12_000.0, bandwidth_hz=3_000.0, source_level_db=150.0, bitrate_bps=300.0, required_snr_db=10.0)

# ---------------------------------------------------------------- wire formats (bytes)
HB = struct.Struct(">BBhhBH")         # id, state(mode 3b|battery 5b), x/8m, y/8m, seq, alive-mask = 9 B (+1 B CRC8) = 10 B
LOST = struct.Struct(">BBhhB")        # reporter, lost_id, last x/8m, last y/8m, seq     = 7 B (+1 B CRC8)

def crc8(b: bytes) -> int:
    c = 0
    for x in b:
        c ^= x
        for _ in range(8): c = ((c << 1) ^ 0x07) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return c

def pack_heartbeat(did: int, mode: int, battery_pct: float, x_m: float, y_m: float, seq: int, alive_mask: int = 0) -> bytes:
    body = HB.pack(did, (mode & 7) << 5 | min(31, int(battery_pct / 100 * 31)), int(x_m / 8), int(y_m / 8), seq & 255, alive_mask & 0xFFFF)
    return body + bytes([crc8(body)])

def unpack_heartbeat(raw: bytes):
    if len(raw) != 10 or crc8(raw[:9]) != raw[9]: return None
    did, st, x, y, seq, mask = HB.unpack(raw[:9]); return dict(id=did, mode=st >> 5, battery_pct=(st & 31) / 31 * 100, x_m=x * 8, y_m=y * 8, seq=seq, alive_mask=mask)

def pack_lost(reporter: int, lost: int, x_m: float, y_m: float, seq: int) -> bytes:
    body = LOST.pack(reporter, lost, int(x_m / 8), int(y_m / 8), seq & 255); return body + bytes([crc8(body)])

# ---------------------------------------------------------------- link model
def link(range_m: float, nbytes: int = 10):
    """(success probability, one-way latency s) for a heartbeat-size packet at this range."""
    p = ac.packet_success_prob(SWARM_MODEM, range_m)
    return p, range_m / 1490.0 + ac.airtime_s(SWARM_MODEM, nbytes, overhead_bytes=12)

def latency_drop_table(ranges_m=(500, 1000, 2000, 3000, 4000, 5000)):
    return [(r, link(r)[1], 1 - link(r)[0]) for r in ranges_m]       # (range, latency s, drop prob)

# ---------------------------------------------------------------- patrol allocation (pure function of alive mask)
def patrol_slots(alive_mask: int, n: int, fence_len_m: float):
    """Alive drones sorted by id take equally spaced slot centres along the fence."""
    ids = [i for i in range(n) if alive_mask >> i & 1]
    if not ids: return {}
    spacing = fence_len_m / len(ids)
    return {d: (k + 0.5) * spacing for k, d in enumerate(ids)}

@dataclass
class Drone:
    did: int
    x: float; y: float
    speed: float = 0.5
    alive: bool = True
    view: int = 0
    last_heard: dict = field(default_factory=dict)
    last_pos: dict = field(default_factory=dict)
    seq: int = 0
    standoff: list = field(default_factory=list)    # [(x,y,until_t)]
    tx_bytes: int = 0
    tx_count: int = 0
    dist_m: float = 0.0
    reposition_s: float = 0.0

class Swarm:
    def __init__(self, n=10, fence_len_m=30_000.0, hb_period_s=60.0, miss_limit=3, cover_radius_m=2000.0, seed=0, gateway_x=-1500.0):
        self.n, self.L, self.Th, self.miss, self.R = n, fence_len_m, hb_period_s, miss_limit, cover_radius_m
        self.rng = random.Random(seed); self.t = 0.0; self.gateway_x = gateway_x
        full = (1 << n) - 1; slots = patrol_slots(full, n, fence_len_m)
        self.d = [Drone(i, slots[i], 0.0, view=full) for i in range(n)]
        self.events = []; self.threat_zones = []; self.alert_log = []; self.min_sep = 1e9

    def alive(self): return [d for d in self.d if d.alive]
    def kill(self, did: int, last_breath_prob: float = 0.7):
        """Destroy a drone. A shock/leak sensor can often emit ONE last-breath burst before the hull/electronics die."""
        d = self.d[did]; self.events.append((self.t, "KILL", did, d.x, d.y)); self.killed_at = (self.t, did, d.x, d.y)
        if self.rng.random() < last_breath_prob:
            self._send(d, 10)
            for b in self.alive():
                if b is d: continue
                ok, lat = self._hop_deliver(d, b)
                if ok:
                    self._declare_lost(b, did, d.x, d.y, self.t + lat, "NODE_LOST_LASTBREATH")
        d.alive = False

    def _declare_lost(self, b: Drone, did: int, lx: float, ly: float, when: float, kind: str):
        if not (b.view >> did & 1): return
        b.view &= ~(1 << did)
        self.events.append((when, kind, b.did, did, lx, ly))
        b.standoff.append((lx, ly, when + 1200.0))
        self._send(b, 8)
        if not any(e[1] == "ALERT_AT_GATEWAY" and e[2] == did for e in self.events):
            lat = self.relay_to_gateway(b)
            if lat is not None: self.events.append((when + lat, "ALERT_AT_GATEWAY", did, lx, ly))

    def _send(self, src: Drone, nbytes: int):
        src.tx_bytes += nbytes; src.tx_count += 1

    def _hop_deliver(self, a: Drone, b: Drone):
        p, lat = link(math.hypot(a.x - b.x, a.y - b.y)); return (self.rng.random() < p), lat

    def relay_to_gateway(self, origin: Drone):
        """Bucket brigade: hand the alert to the neighbour closer to the gateway until the gateway end is reached."""
        chain = sorted([d for d in self.alive()], key=lambda d: d.x); t = 0.0
        cur = origin
        while True:
            closer = [d for d in chain if d.x < cur.x - 1.0 and math.hypot(d.x - cur.x, d.y - cur.y) < 5500]
            if not closer:
                p, lat = link(abs(cur.x - self.gateway_x)) if abs(cur.x - self.gateway_x) < 5500 else (0.0, 0.0)
                for _ in range(3):
                    self._send(cur, 8); t += lat
                    if self.rng.random() < p: return t
                return None
            nxt = closer[-1]
            for _ in range(3):
                self._send(cur, 8); ok, lat = self._hop_deliver(cur, nxt); t += lat
                if ok: break
            else: return None
            cur = nxt

    def step(self, dt=1.0):
        self.t += dt
        al = self.alive()
        # heartbeats
        if int(self.t) % int(self.Th) == 0:
            for a in al:
                a.seq += 1; self._send(a, 10)
                for b in al:
                    if a is b: continue
                    ok, _ = self._hop_deliver(a, b)
                    if ok:
                        b.last_heard[a.did] = self.t; b.last_pos[a.did] = (a.x, a.y)
                        b.view = (b.view & a.view) | (1 << a.did)       # gossip: deaths spread, a directly heard drone is alive
        # dead-man detection + gossip of node-lost
        for b in al:
            for did in range(self.n):
                if did == b.did or not (b.view >> did & 1): continue
                heard = b.last_heard.get(did)
                if heard is None: continue
                lx, ly = b.last_pos[did]
                drop = max(1e-3, 1 - link(math.hypot(lx - b.x, ly - b.y))[0])
                if drop > 0.7: continue                         # not a real neighbour: learned about via gossip only
                need = min(24, max(self.miss, math.ceil(math.log(1e-7) / math.log(drop))))   # P(false 'lost') ~1e-7 per neighbour
                if self.t - heard > need * self.Th:
                    if self.d[did].alive: self.events.append((self.t, "FALSE_LOST", b.did, did, lx, ly))
                    self._declare_lost(b, did, lx, ly, self.t, "NODE_LOST_DETECTED")
                    for c in al:                                     # immediate gossip of the news to anyone who can hear us
                        if c is not b and self._hop_deliver(b, c)[0]: c.view &= b.view
        # motion toward slot (thruster 1 kt for repositioning)
        for a in al:
            slot = patrol_slots(a.view, self.n, self.L).get(a.did, a.x); tx, ty = slot, 0.0
            for sx, sy, until in a.standoff:
                if self.t < until and math.hypot(tx - sx, ty - sy) < 1500.0:
                    tx = sx + math.copysign(1500.0, a.x - sx) if abs(a.x - sx) > 1 else sx + 1500.0
            dx = tx - a.x
            v = 0.514 if abs(dx) > 300 else 0.15                  # transit at 1 kt, trim at glider speed
            step = max(-v * dt, min(v * dt, dx)); a.x += step; a.dist_m += abs(step)
            if abs(dx) > 300: a.reposition_s += dt
        for i, a in enumerate(al):
            for b in al[i + 1:]: self.min_sep = min(self.min_sep, math.hypot(a.x - b.x, a.y - b.y))

    def coverage(self, step_m=250.0):
        xs = [i * step_m for i in range(int(self.L / step_m) + 1)]; al = self.alive()
        return sum(any(abs(x - a.x) <= self.R for a in al) for x in xs) / len(xs)

    def views_converged(self):
        al = self.alive(); true_mask = sum(1 << d.did for d in al)
        return all(d.view == true_mask for d in al)

def heartbeat_tradeoff(periods=(10, 60, 300, 1800), intercept_range_km=None):
    """Detection latency vs acoustic exposure for the dead-man heartbeat."""
    rows = []
    # enemy intercept range: SNR>=0 dB at a hydrophone with 8 dB DI (conservative for the defender)
    lo, hi = 100.0, 100_000.0
    for _ in range(50):
        mid = (lo + hi) / 2
        snr = SWARM_MODEM.source_level_db - ac.transmission_loss_db(mid, SWARM_MODEM.center_hz) - (ac.ambient_noise_db_per_hz(SWARM_MODEM.center_hz) + 10 * math.log10(SWARM_MODEM.bandwidth_hz)) + 8.0
        lo, hi = (mid, hi) if snr >= 0 else (lo, mid)
    ir = lo / 1000
    tx_j = ac.tx_electrical_energy_j(SWARM_MODEM, ac.airtime_s(SWARM_MODEM, 8))
    for T in periods:
        rows.append(dict(period_s=T, detect_latency_s=3 * T, pings_per_day=86400 / T, energy_j_per_day=86400 / T * tx_j, intercept_km=ir))
    return rows

if __name__ == "__main__":
    print("range  latency  drop"); [print(f"{r:5d} m {l:5.2f} s {d:5.1%}") for r, l, d in latency_drop_table()]
    print("max link range:", round(ac.max_link_range_m(SWARM_MODEM) / 1000, 1), "km")
    s = Swarm(); cov0 = s.coverage()
    for _ in range(3 * 3600): s.step()
    s.kill(3); s.kill(6)
    for _ in range(4 * 3600): s.step()
    print("coverage before", cov0, "after", round(s.coverage(), 3), "converged", s.views_converged(), "min sep", round(s.min_sep))
    print([e for e in s.events if e[1] != "KILL"][:4])
    print(heartbeat_tradeoff())
