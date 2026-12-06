"""Layer 4 - self-healing acoustic mesh (stealth-first).

Key stealth decisions:
  * NO periodic hello beacons. Link state is learned from (a) deployment survey and
    (b) rare scheduled check-ins (default every 12 h, TDMA-slotted using synced clocks).
  * Between check-ins routes are STALE. Failures are discovered reactively: a hop that gets no
    ACK is retried, then the next-best neighbour is tried, and the dead neighbour is remembered
    (local `suspect` set). Controlled detour (TTL-limited) handles holes.
  * Silent death: a node that stops answering is detected by missing check-in -> reported.
"""
from __future__ import annotations
import heapq, math, random
from dataclasses import dataclass, field
from . import acoustics as ac

@dataclass
class Node:
    nid: int
    x_m: float
    y_m: float
    depth_m: float = 1500.0
    alive: bool = True
    gateway: bool = False
    suspect: set = field(default_factory=set)      # neighbours this node believes dead
    tx_count: int = 0

def dist(a: Node, b: Node) -> float:
    return math.hypot(a.x_m - b.x_m, a.y_m - b.y_m)

class Network:
    def __init__(self, nodes: list[Node], modem: ac.ModemSpec | None = None, min_link_p: float = 0.35):
        self.nodes = {n.nid: n for n in nodes}
        self.modem = modem or ac.ModemSpec()
        self.min_link_p = min_link_p
        self.links: dict[int, dict[int, float]] = {n.nid: {} for n in nodes}   # static survey: p success
        ids = list(self.nodes)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                d = dist(self.nodes[a], self.nodes[b])
                if d > 25_000:
                    continue
                p = ac.packet_success_prob(self.modem, d)
                if p >= min_link_p:
                    self.links[a][b] = p
                    self.links[b][a] = p
        self.cost: dict[int, float] = {}
        self.checkin()

    # ---- routing state (distributed Bellman-Ford == Dijkstra from gateways on alive graph)
    def checkin(self):
        """Scheduled check-in: refresh next-hop cost-to-gateway over currently alive nodes."""
        INF = float("inf")
        self.cost = {nid: INF for nid in self.nodes}
        pq = []
        for n in self.nodes.values():
            if n.gateway and n.alive:
                self.cost[n.nid] = 0.0
                heapq.heappush(pq, (0.0, n.nid))
        while pq:
            c, u = heapq.heappop(pq)
            if c > self.cost[u]:
                continue
            for v, p in self.links[u].items():
                if not self.nodes[v].alive:
                    continue
                nc = c + 1.0 / p                      # ETX
                if nc < self.cost[v]:
                    self.cost[v] = nc
                    heapq.heappush(pq, (nc, v))
        for n in self.nodes.values():
            n.suspect.clear()
        return {nid for nid, c in self.cost.items() if c == INF and self.nodes[nid].alive}

    def isolated_nodes(self):
        return {nid for nid, c in self.cost.items() if c == float("inf") and self.nodes[nid].alive}

    def destroy(self, nid: int):
        self.nodes[nid].alive = False

    # ---- packet delivery with stale routes + reactive healing
    def deliver(self, src: int, rng: random.Random, payload_bytes: int = 47, ttl: int = 30, retries: int = 2):
        """Returns dict(ok, latency_s, hops, tx, path)."""
        m = self.modem
        air = ac.airtime_s(m, payload_bytes)
        cur, visited, path, t, tx = src, {src}, [src], 0.0, 0
        if not self.nodes[src].alive:
            return dict(ok=False, latency_s=0, hops=0, tx=0, path=path)
        for _ in range(ttl):
            if self.nodes[cur].gateway:
                return dict(ok=True, latency_s=t, hops=len(path) - 1, tx=tx, path=path)
            me = self.nodes[cur]
            cands = [v for v in self.links[cur] if v not in visited and v not in me.suspect]
            # prefer lower stale cost; keep detour candidates after
            cands.sort(key=lambda v: (self.cost[v] if self.cost[v] != float("inf") else 1e9) + 1.0 / self.links[cur][v])
            moved = False
            for nb in cands[:4]:
                p = self.links[cur][nb]
                d = dist(me, self.nodes[nb])
                for _try in range(retries + 1):
                    tx += 1; me.tx_count += 1
                    t += air + ac.propagation_delay_s(d, 1490.0)
                    if self.nodes[nb].alive and rng.random() < p:
                        t += ac.propagation_delay_s(d, 1490.0) + 0.1    # short ACK
                        moved = True
                        break
                if moved:
                    cur = nb; visited.add(nb); path.append(nb)
                    break
                me.suspect.add(nb)                                       # learned reactively
            if not moved:
                return dict(ok=False, latency_s=t, hops=len(path) - 1, tx=tx, path=path)
        return dict(ok=False, latency_s=t, hops=len(path) - 1, tx=tx, path=path)

def grid_network(rows: int, cols: int, spacing_m: float, jitter_m: float, n_gateways: int,
                 seed: int = 0, modem: ac.ModemSpec | None = None) -> Network:
    rng = random.Random(seed)
    nodes, nid = [], 1
    for r in range(rows):
        for c in range(cols):
            nodes.append(Node(nid, c * spacing_m + rng.uniform(-jitter_m, jitter_m),
                              r * spacing_m + rng.uniform(-jitter_m, jitter_m)))
            nid += 1
    # gateway buoys placed at the shore-side edge (row 0), evenly spaced
    for i in range(n_gateways):
        x = (i + 0.5) * (cols * spacing_m) / n_gateways
        nodes.append(Node(9000 + i, x, -spacing_m * 0.8, depth_m=0.0, gateway=True))
    return Network(nodes, modem)

def resilience_monte_carlo(rows=12, cols=12, spacing_m=7000, destroy_frac=0.3, trials=60,
                           msgs_per_trial=20, seed=1, recheck: bool = False):
    """REAL graph simulation replacing the old fake 'count survivors' script."""
    rng = random.Random(seed)
    ok = tot = 0
    lat = []
    for t in range(trials):
        net = grid_network(rows, cols, spacing_m, 1200, 4, seed=seed + t)
        ids = [n for n in net.nodes if not net.nodes[n].gateway]
        for nid in rng.sample(ids, int(len(ids) * destroy_frac)):
            net.destroy(nid)
        if recheck:
            net.checkin()
        alive = [n for n in ids if net.nodes[n].alive]
        for src in rng.sample(alive, min(msgs_per_trial, len(alive))):
            r = net.deliver(src, rng)
            tot += 1; ok += r["ok"]
            if r["ok"]: lat.append(r["latency_s"])
    return ok / tot, (sum(lat) / len(lat) if lat else float("nan"))

if __name__ == "__main__":
    m = ac.ModemSpec()
    print(f"link range {ac.max_link_range_m(m)/1000:.1f} km")
    for f in (0.0, 0.2, 0.4, 0.6):
        d, l = resilience_monte_carlo(destroy_frac=f)
        d2, _ = resilience_monte_carlo(destroy_frac=f, recheck=True)
        print(f"destroyed {f:4.0%}: delivery stale-route+reactive {d:6.1%} (lat {l:5.1f}s) | after check-in {d2:6.1%}")
