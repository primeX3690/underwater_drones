"""Layer 9 - end-to-end scenario: submarine transit through a mesh patch.

Chain tested for real: sonar equation -> node feature vector -> MLP -> N-of-M confirm ->
AES-GCM packet -> mesh routing with destroyed nodes -> gateway fusion -> JSONL for command centre.
Feature vectors are drawn from a cached pool produced by the real DSP chain at the same SNR.
"""
from __future__ import annotations
import json, math, os, random
import numpy as np
from . import acoustics as ac, edge_ai as ai, mesh, security as sec, gateway as gw, power

# Calibration: the AI pool is indexed by broadband signal-to-ambient SNR, the sonar equation gives
# narrow-band (0.1 Hz bin, with array gain) SNR. Classification needs ~14 dB narrow-band SNR
# (recognition differential > detection differential), which is where the pool becomes reliable (-8 dB).
NB_TO_POOL_DB = -22.0

POOL = os.path.join(os.path.dirname(__file__), "..", "data", "feature_pool.npz")
BINS = np.arange(-24, 9, 3)          # dB signal-to-ambient bins

def build_pool(per_bin=24, seed=7):
    rng = np.random.default_rng(seed); F, C, B = [], [], []
    for bi, snr in enumerate(BINS):
        for c in range(4):
            for _ in range(per_bin if c else per_bin * 2):
                F.append(ai.features(ai.synth(c, float(snr) + rng.uniform(-1.5, 1.5), rng))); C.append(c); B.append(bi)
    np.savez_compressed(POOL, F=np.array(F), C=np.array(C), B=np.array(B))

def load_pool():
    if not os.path.exists(POOL): build_pool()
    d = np.load(POOL); return d["F"], d["C"], d["B"]

def sample_features(pool, cls, snr_db, rng):
    F, C, B = pool
    bi = int(np.clip(np.argmin(np.abs(BINS - snr_db)), 0, len(BINS) - 1))
    idx = np.where((C == cls) & (B == bi))[0]
    return F[rng.choice(idx)]

def run(seed=3, rows=10, cols=10, spacing_m=7000, destroyed_frac=0.2, hours=4.0, target="normal_sub",
        model: ai.MLP | None = None, out_jsonl: str | None = None, verbose=True):
    rng = random.Random(seed); nrng = np.random.default_rng(seed)
    pool = load_pool()
    model = model or ai.MLP.from_json(json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "edge_sonar_model.json"))))
    net = mesh.grid_network(rows, cols, spacing_m, 1200, 4, seed=seed)
    master = bytes([7]) * 32
    gate = gw.Gateway(master, gps_fix=(8.4, 76.9))
    crypto = {n: sec.NodeCrypto(n, master) for n in net.nodes}
    conf = {n: ai.Confirmer() for n in net.nodes}
    sensors = [n for n in net.nodes.values() if not n.gateway]
    for n in rng.sample(sensors, int(len(sensors) * destroyed_frac)): net.destroy(n.nid)
    tgt = ac.TARGET_CLASSES[target]
    width, height = cols * spacing_m, rows * spacing_m
    x0, y0, hdg = -5000.0, height * 0.9, math.radians(-8)          # enters from the open-sea side, heads to coast
    v = 2.0                                                         # m/s (~4 kn quiet transit)
    merchant = (width * 0.2, height * 0.5, 4.5)                     # crossing merchant ship (should NOT alert)
    cycle = 32.0; events, tx_total = [], 0; recent = []      # (t, x, y) of alerts nodes could overhear
    HOLD_S, SUPPRESS_R = 1800.0, 15_000.0
    fa_alerts = 0; suppressed = 0; first_alert_t = None; first_gw_t = None
    t = 0.0
    while t < hours * 3600:
        tx_, ty_ = x0 + v * t * math.cos(hdg), y0 + v * t * math.sin(hdg)
        mx, my = merchant[0] + merchant[2] * t * 0.6, merchant[1] + merchant[2] * t * 0.8
        for n in sensors:
            if not n.alive: continue
            ds = math.hypot(n.x_m - tx_, n.y_m - ty_); dm = math.hypot(n.x_m - mx, n.y_m - my)
            snr_s = ac.passive_snr_db(tgt, max(ds, 50.0)) + NB_TO_POOL_DB if ds < 100_000 else -99
            snr_m = ac.passive_snr_db(ac.TARGET_CLASSES["merchant"], max(dm, 50.0)) + NB_TO_POOL_DB if dm < 100_000 else -99
            # what the node hears. Narrow-band lines of different sources fall in different 0.1 Hz bins,
            # so a quiet sub is still separable from a louder ship if its own line SNR is high enough
            # (3 dB penalty while a louder ship is present). Otherwise the louder source wins.
            if snr_s > -8.0:
                cls, snr = 3, min(snr_s - (3.0 if snr_m > snr_s else 0.0), 8)
            elif snr_m > -22: cls, snr = 2, min(snr_m, 8)
            elif snr_s > -22: cls, snr = 3, min(snr_s, 8)
            else: cls, snr = (1, 0.0) if nrng.random() < 0.03 else (0, 0.0)
            p = model.predict_proba(sample_features(pool, cls, snr, nrng)[None, :])[0]
            if conf[n.nid].update(p):
                conf[n.nid].reset()
                # stealth rule: stay silent if a neighbour already reported this contact (overheard) recently
                if any(t - rt < HOLD_S and math.hypot(n.x_m - rx, n.y_m - ry) < SUPPRESS_R for rt, rx, ry in recent):
                    suppressed += 1
                    continue
                recent.append((t, n.x_m, n.y_m))
                truth_sub = (cls == 3)
                pkt = crypto[n.nid].seal(sec.MSG_ALERT, sec.pack_alert(3, int(p[3] * 100), 0, int(t * 1000), 50.0, float(snr - NB_TO_POOL_DB), 0.0))
                r = net.deliver(n.nid, rng); tx_total += r["tx"]
                if first_alert_t is None and truth_sub: first_alert_t = t
                if not truth_sub: fa_alerts += 1
                if r["ok"]:
                    ev = gate.ingest(pkt.to_bytes(), t + r["latency_s"])
                    if ev:
                        ev.update(node_xy=[round(n.x_m), round(n.y_m)], truth_sub=truth_sub, hops=r["hops"], latency_s=round(r["latency_s"], 1))
                        events.append(ev)
                        if truth_sub and first_gw_t is None: first_gw_t = t + r["latency_s"]
        t += cycle
    res = dict(suppressed_alerts=suppressed, first_true_alert_s=first_alert_t, first_gateway_s=first_gw_t, false_alerts=fa_alerts,
               gateway_events=len(events), contacts=len(gate.contacts), tx_total=tx_total,
               replays_rejected=gate.crypto.rejected, nodes_destroyed=sum(1 for n in sensors if not n.alive), nodes=len(sensors))
    if out_jsonl:
        gw.write_jsonl(events, out_jsonl)
        topo = [dict(id=n.nid, x=round(n.x_m), y=round(n.y_m), alive=n.alive, gateway=n.gateway) for n in net.nodes.values()]
        json.dump(dict(spacing_m=spacing_m, width_m=width, height_m=height, nodes=topo), open(os.path.join(os.path.dirname(out_jsonl), "topology.json"), "w"))
    if verbose: print(json.dumps(res, indent=1, default=str))
    return res, events

if __name__ == "__main__":
    run(out_jsonl=os.path.join(os.path.dirname(__file__), "..", "data", "scenario_events.jsonl"))
