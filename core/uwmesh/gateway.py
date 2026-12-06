"""Layer 8 - surface gateway buoy (Python reference; Go port in gateway-buoy/).

Duties: authenticate+decrypt mesh packets, drop replays, de-duplicate multi-path copies,
fuse nearby alerts into one contact, add the buoy's REAL GPS fix, store-and-forward over a
satellite link that is only available in passes/windows. The buoy is the one loud/visible part,
so it uplinks in short bursts and keeps radar cross-section low (hardware concern, noted in docs).
"""
from __future__ import annotations
import json, time
from dataclasses import dataclass, field, asdict
from . import security as sec

CLASS_NAMES = {0: "ambient", 1: "biologic", 2: "surface_ship", 3: "submarine"}

@dataclass
class Contact:
    contact_id: int
    t_first_s: float
    nodes: list = field(default_factory=list)
    classification: str = "submarine"
    confidence_pct: int = 0
    priority: str = "HIGH"

class Gateway:
    def __init__(self, master: bytes, gps_fix=(0.0, 0.0), fuse_window_s: float = 1800.0):
        self.crypto = sec.GatewayCrypto(master)
        self.gps = gps_fix
        self.fuse_window_s = fuse_window_s
        self.queue: list[dict] = []          # store-and-forward
        self.contacts: list[Contact] = []
        self.last_seen: dict[int, float] = {}
        self.stats = {"rx": 0, "ok": 0, "bad": 0}

    def ingest(self, raw: bytes, t_now_s: float):
        self.stats["rx"] += 1
        try:
            pkt = sec.Packet.from_bytes(raw)
        except ValueError:
            self.stats["bad"] += 1; return None
        pt = self.crypto.open(pkt)
        if pt is None:
            self.stats["bad"] += 1; return None
        self.stats["ok"] += 1
        self.last_seen[pkt.origin] = t_now_s
        if pkt.msg_type == sec.MSG_CHECKIN:
            return {"type": "checkin", "node": pkt.origin, "t": t_now_s}
        if pkt.msg_type == sec.MSG_LAST_GASP:
            ev = {"type": "node_last_gasp", "node": pkt.origin, "t": t_now_s, "priority": "MEDIUM"}
            self.queue.append(ev); return ev
        if pkt.msg_type == sec.MSG_ALERT:
            cls, conf, seq, t_ms, freq, snr, brg = sec.unpack_alert(pt)
            ev = {"type": "alert", "node": pkt.origin, "class": CLASS_NAMES.get(cls, "?"), "confidence_pct": conf,
                  "freq_hz": round(freq, 1), "snr_db": round(snr, 1), "bearing_deg": round(brg, 1),
                  "node_time_ms": t_ms, "t": t_now_s, "gateway_gps": self.gps}
            self._fuse(ev); self.queue.append(ev); return ev
        return None

    def _fuse(self, ev):
        for c in reversed(self.contacts):
            if ev["t"] - c.t_first_s <= self.fuse_window_s and ev["class"] == c.classification:
                if ev["node"] not in c.nodes: c.nodes.append(ev["node"])
                c.confidence_pct = max(c.confidence_pct, ev["confidence_pct"]); ev["contact_id"] = c.contact_id; return
        c = Contact(len(self.contacts) + 1, ev["t"], [ev["node"]], ev["class"], ev["confidence_pct"])
        self.contacts.append(c); ev["contact_id"] = c.contact_id

    def silent_nodes(self, expected: list[int], t_now_s: float, max_silence_s: float = 36 * 3600):
        """Silent-death detector: nodes with no packet for > max_silence (check-ins are every 12 h)."""
        return [n for n in expected if t_now_s - self.last_seen.get(n, -1e18) > max_silence_s]

    def drain(self, link_up: bool):
        if not link_up: return []
        out, self.queue = self.queue, []
        return out

def write_jsonl(events, path):
    with open(path, "w") as f:
        for e in events: f.write(json.dumps(e) + "\n")
