# simulations/hitl_socket_bridge.py - hardware-in-the-loop bridge: answers each firmware request with the
# 10 hydrophone features (same order as core/uwmesh/edge_ai.FEATURE_NAMES) + ambient pressure.
import os, socket, struct, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "core"))
from uwmesh import scenario

class HITLBridgeServer:
    def __init__(self, host="127.0.0.1", port=8080, depth_m=1500.0, seed=0):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.sock.bind((host, port))
        self.pool, self.rng, self.depth, self.window = scenario.load_pool(), np.random.default_rng(seed), depth_m, 0
        print(f"[HITL Bridge] {host}:{port} replaying feature windows (ambient, then a submarine pass)")

    def telemetry(self):
        in_pass = 40 <= self.window % 120 < 52
        cls, snr = (3, 0.0) if in_pass else (0, 0.0)
        f = scenario.sample_features(self.pool, cls, snr, self.rng); self.window += 1
        pressure_bar = 1.01325 + self.depth / 10.0 * 1.0     # ~1 bar per 10 m
        return struct.pack("!f10f", pressure_bar, *[float(x) for x in f])

    def serve(self):
        while True:
            try:
                _, addr = self.sock.recvfrom(1024); self.sock.sendto(self.telemetry(), addr); time.sleep(0.01)
            except KeyboardInterrupt:
                print("[HITL] bridge stopped"); break

if __name__ == "__main__":
    HITLBridgeServer().serve()
