# simulations/mesh_failure_monte_carlo.py - REAL graph-based resilience test (old one only counted survivors).
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "core"))
from uwmesh import mesh

if __name__ == "__main__":
    print("destroyed | delivery with stale routes + reactive healing | after next 12h check-in | mean latency")
    for f in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        d, lat = mesh.resilience_monte_carlo(destroy_frac=f, trials=40)
        d2, _ = mesh.resilience_monte_carlo(destroy_frac=f, trials=40, recheck=True)
        print(f"{f:8.0%} | {d:8.1%} | {d2:8.1%} | {lat:6.1f} s")
