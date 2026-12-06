"""uwmesh - reference model of the stealth underwater acoustic mesh (SwarmOS-UW).

Layers (bottom to top):
  acoustics -> timesync -> security -> mesh -> edge_ai -> power -> assets -> scenario
Design rule (core principle of the project): drones are slow/stationary and QUIET.
Nothing in this package transmits except (a) confirmed alerts, (b) rare scheduled check-ins.
"""
__version__ = "0.2.0"
