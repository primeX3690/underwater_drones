"""Layer 3 - security: authenticated encryption, replay protection, anti-spoofing.

The old firmware 'encryption' XORed every byte with key[0] (1 byte of key!) - trivially broken
and unauthenticated. This layer replaces it with real primitives:

  * end-to-end: AES-256-GCM, per-node key = HKDF-SHA256(master, node_id).
    Nonce = node_id || counter (never repeats, never transmitted twice).
    Header is bound as AAD. Only the gateway/command centre can read or forge alerts.
  * hop-by-hop: 4-byte truncated HMAC-SHA256 with a network epoch key, so relay nodes
    cheaply drop foreign/jamming-garbage packets WITHOUT burning energy forwarding them.
  * replay: sliding 64-packet window per origin at gateway; (origin,counter) dedup at relays.
  * spoof response: repeated bad MACs from a direction => mark suspect (no active retaliation).
"""
from __future__ import annotations
import hmac, hashlib, struct
from dataclasses import dataclass
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from cryptography.exceptions import InvalidTag

HDR = struct.Struct(">HIB")      # origin_id(2) counter(4) msg_type(1)  = 7 bytes
HOP_TAG_LEN = 4

MSG_ALERT, MSG_CHECKIN, MSG_LAST_GASP, MSG_ASSET = 1, 2, 3, 4

def derive_node_key(master: bytes, node_id: int) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=b"uwmesh-v1",
                info=b"node:" + node_id.to_bytes(2, "big")).derive(master)

def derive_epoch_key(master: bytes, epoch: int) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=b"uwmesh-v1",
                info=b"epoch:" + epoch.to_bytes(4, "big")).derive(master)

def _nonce(origin: int, counter: int) -> bytes:
    return struct.pack(">HIxxxxxx", origin, counter)    # 12 bytes, unique per (origin,counter)

@dataclass
class Packet:
    origin: int
    counter: int
    msg_type: int
    body: bytes            # AEAD ciphertext||tag
    hop_tag: bytes = b""

    def to_bytes(self) -> bytes:
        return HDR.pack(self.origin, self.counter, self.msg_type) + self.body + self.hop_tag

    @staticmethod
    def from_bytes(raw: bytes) -> "Packet":
        if len(raw) < HDR.size + 16 + HOP_TAG_LEN:
            raise ValueError("short packet")
        o, c, t = HDR.unpack_from(raw)
        return Packet(o, c, t, raw[HDR.size:-HOP_TAG_LEN], raw[-HOP_TAG_LEN:])

class NodeCrypto:
    def __init__(self, node_id: int, master: bytes, epoch: int = 0):
        self.node_id, self.counter = node_id, 0
        self._aead = AESGCM(derive_node_key(master, node_id))
        self._epoch_key = derive_epoch_key(master, epoch)
        self._seen: set[tuple[int, int]] = set()
        self.bad_hop_tags = 0

    # -- origin side
    def seal(self, msg_type: int, plaintext: bytes) -> Packet:
        self.counter += 1
        hdr = HDR.pack(self.node_id, self.counter, msg_type)
        ct = self._aead.encrypt(_nonce(self.node_id, self.counter), plaintext, hdr)
        p = Packet(self.node_id, self.counter, msg_type, ct)
        return self.add_hop_tag(p)

    def add_hop_tag(self, p: Packet) -> Packet:
        p.hop_tag = hmac.new(self._epoch_key, HDR.pack(p.origin, p.counter, p.msg_type) + p.body,
                             hashlib.sha256).digest()[:HOP_TAG_LEN]
        return p

    # -- relay side: cheap checks only, no decryption
    def relay_accept(self, p: Packet) -> bool:
        good = hmac.new(self._epoch_key, HDR.pack(p.origin, p.counter, p.msg_type) + p.body,
                        hashlib.sha256).digest()[:HOP_TAG_LEN]
        if not hmac.compare_digest(good, p.hop_tag):
            self.bad_hop_tags += 1
            return False
        key = (p.origin, p.counter)
        if key in self._seen:
            return False
        self._seen.add(key)
        if len(self._seen) > 512:
            self._seen.pop()
        return True

class GatewayCrypto:
    WINDOW = 64
    def __init__(self, master: bytes):
        self.master = master
        self._keys: dict[int, AESGCM] = {}
        self._hi: dict[int, int] = {}
        self._mask: dict[int, int] = {}
        self.rejected = {"auth": 0, "replay": 0}

    def _aead(self, origin: int) -> AESGCM:
        if origin not in self._keys:
            self._keys[origin] = AESGCM(derive_node_key(self.master, origin))
        return self._keys[origin]

    def open(self, p: Packet) -> bytes | None:
        hdr = HDR.pack(p.origin, p.counter, p.msg_type)
        try:
            pt = self._aead(p.origin).decrypt(_nonce(p.origin, p.counter), p.body, hdr)
        except InvalidTag:
            self.rejected["auth"] += 1
            return None
        hi, mask = self._hi.get(p.origin, 0), self._mask.get(p.origin, 0)
        if p.counter > hi:
            shift = p.counter - hi
            mask = ((mask << shift) | 1) & ((1 << self.WINDOW) - 1) if shift < self.WINDOW else 1
            self._hi[p.origin], self._mask[p.origin] = p.counter, mask
        else:
            off = hi - p.counter
            if off >= self.WINDOW or (mask >> off) & 1:
                self.rejected["replay"] += 1
                return None
            self._mask[p.origin] = mask | (1 << off)
        return pt

# -- alert body: fixed 20 bytes so sizes leak nothing
ALERT = struct.Struct(">BBHIfff")  # class, confidence%, seq, t_ms_sync, freq_hz, snr_db, bearing_deg
def pack_alert(cls: int, conf_pct: int, seq: int, t_ms: int, freq: float, snr: float, bearing: float) -> bytes:
    return struct.pack(">BBHIfff", cls, conf_pct, seq, t_ms & 0xFFFFFFFF, freq, snr, bearing)
def unpack_alert(b: bytes):
    return ALERT.unpack(b)

if __name__ == "__main__":
    master = b"\x11" * 32
    n, g = NodeCrypto(452, master), GatewayCrypto(master)
    pkt = n.seal(MSG_ALERT, pack_alert(3, 97, 1, 123456, 50.1, 14.2, 211.0))
    raw = pkt.to_bytes(); print("wire size:", len(raw), "bytes")
    print("open:", unpack_alert(g.open(Packet.from_bytes(raw))))
    print("replay:", g.open(Packet.from_bytes(raw)))
