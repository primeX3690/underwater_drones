"""Layer 17 - hardware-agnostic Swarm middleware: one mission, many vendors.

Each vendor vehicle speaks its own native protocol. A VehicleAdapter translates the COMMON command set
(GOTO / HOLD / SURFACE / SET_MODE) and exposes COMMON state + capabilities, so the fleet layer never sees vendor details.
Adding a vendor = one adapter class. Native strings below are illustrative of the three styles seen in practice."""
from __future__ import annotations
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

@dataclass
class Capabilities:
    vendor: str; max_depth_m: float; max_speed_ms: float; can_hold_position: bool; payload_kg: float; comm: str

@dataclass
class State:
    x: float; y: float; depth: float; battery_pct: float; mode: str

class VehicleAdapter(ABC):
    def __init__(self, vid, x=0.0, y=0.0, depth=50.0):
        self.vid, self.x, self.y, self.depth, self.battery = vid, x, y, depth, 100.0
        self.native_log: list[str] = []; self.mode = "IDLE"
    @property
    @abstractmethod
    def capabilities(self) -> Capabilities: ...
    @abstractmethod
    def goto(self, x, y, depth): ...
    @abstractmethod
    def tick(self, dt): ...
    def hold(self): self.goto(self.x, self.y, self.depth)
    def surface(self): self.goto(self.x, self.y, 0.0)
    def state(self) -> State: return State(self.x, self.y, self.depth, self.battery, self.mode)

class WaypointGlider(VehicleAdapter):
    """Slocum-style: waypoint file, fixed glide speed, cannot hold station."""
    capabilities = Capabilities("WaypointGlider Inc.", 1000, 0.35, False, 8, "iridium-style short burst")
    def goto(self, x, y, depth):
        self.native_log.append(f"GOTO_L10 lat_lon_wpt[{x:.0f},{y:.0f}] DEPTH={depth:.0f} HOW_CLOSE=50"); self.target = (x, y, depth); self.mode = "GLIDE"
    def tick(self, dt):
        self._move(0.33, dt)
    def _move(self, v, dt):
        tx, ty, td = getattr(self, "target", (self.x, self.y, self.depth)); d = math.hypot(tx - self.x, ty - self.y)
        if d > 1: s = min(v * dt, d); self.x += (tx - self.x) / d * s; self.y += (ty - self.y) / d * s
        self.depth += max(-0.15 * dt, min(0.15 * dt, td - self.depth)); self.battery -= 1e-5 * dt

class VelocityROV(VehicleAdapter):
    """Hybrid AUV style: continuous velocity-vector commands from an external controller."""
    capabilities = Capabilities("HybridROV Systems", 300, 1.5, True, 12, "tether-or-acoustic, JSON")
    def goto(self, x, y, depth): self.target = (x, y, depth); self.mode = "NAV"
    def tick(self, dt):
        tx, ty, td = self.target; d = math.hypot(tx - self.x, ty - self.y); v = min(1.0, d / 5.0 + 0.0)
        ux, uy = ((tx - self.x) / d, (ty - self.y) / d) if d > 1 else (0.0, 0.0)
        self.native_log.append(f'{{"cmd":"vel","vx":{ux*v:.2f},"vy":{uy*v:.2f},"vz":{max(-.3,min(.3,(td-self.depth)*.1)):.2f}}}') if len(self.native_log) < 4 else None
        s = v * dt if d > 1 else 0.0; self.x += ux * s; self.y += uy * s; self.depth += max(-0.3 * dt, min(0.3 * dt, td - self.depth)); self.battery -= 4e-5 * dt

class HeadingSpeedAUV(VehicleAdapter):
    """Defense-style AUV: text commands HDG/SPD/DEP, nautical bearings."""
    capabilities = Capabilities("DefenseAUV Ltd.", 600, 2.0, True, 10, "NMEA-like over acoustic modem")
    def goto(self, x, y, depth):
        self.target = (x, y, depth); self.mode = "HDG_HOLD"
        brg = math.degrees(math.atan2(x - self.x, y - self.y)) % 360
        self.native_log.append(f"$CMD,HDG,{brg:.1f}*;$CMD,SPD,{min(1.0, 2.0):.1f}*;$CMD,DEP,{depth:.0f}*")
    def tick(self, dt):
        tx, ty, td = self.target; d = math.hypot(tx - self.x, ty - self.y)
        if d > 2: s = min(1.0 * dt, d); self.x += (tx - self.x) / d * s; self.y += (ty - self.y) / d * s
        self.depth += max(-0.2 * dt, min(0.2 * dt, td - self.depth)); self.battery -= 3e-5 * dt

class FleetCommander:
    """Vendor-blind: assigns the same common task to every vehicle the capabilities allow."""
    def __init__(self, vehicles): self.v = vehicles
    def assign_goto(self, goals):
        refused = []
        for veh, (x, y, d) in zip(self.v, goals):
            if d > veh.capabilities.max_depth_m: refused.append(veh.vid); continue
            veh.goto(x, y, d)
        return refused
    def run(self, seconds, dt=1.0):
        for _ in range(int(seconds / dt)):
            for veh in self.v: veh.tick(dt)
    def summary(self): return [(v.vid, v.capabilities.vendor, v.state()) for v in self.v]

if __name__ == "__main__":
    fleet = FleetCommander([WaypointGlider("G1", 0, 0), VelocityROV("R1", 0, 100), HeadingSpeedAUV("A1", 0, -100)])
    print("refused:", fleet.assign_goto([(600, 600, 100), (600, 600, 100), (600, 600, 100)])); fleet.run(3000)
    for vid, vendor, st in fleet.summary(): print(vid, vendor, f"({st.x:.0f},{st.y:.0f}) depth {st.depth:.0f}")
    for v in fleet.v: print(v.vid, "native:", v.native_log[0])
