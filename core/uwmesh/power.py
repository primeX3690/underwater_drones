"""Layer 6 - energy budget for a 1-year (or longer) stealth deployment.

The old firmware drained 0.0001 %/s = 100 % in ~11.6 days (not a year) and used println!/f32 percent.
This model is energy-based (Wh), with every consumer explicit so design trade-offs are visible.
All component powers are ASSUMED typical values for low-power embedded + acoustic hardware.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from . import acoustics as ac

@dataclass
class PowerConfig:
    battery_wh: float = 3000.0           # primary Li pack, usable after derating (~8-10 kg of cells)
    derate: float = 0.80                 # cold seabed + ageing + reserve margin
    # listening: hydrophone preamp + ADC + DSP/NN duty-cycled
    listen_s: float = 8.0
    cycle_s: float = 32.0
    p_listen_w: float = 0.150
    p_sleep_w: float = 0.005
    p_wakeup_rx_w: float = 0.003         # always-on low-power wake-up tone detector (needed to relay for neighbours)
    p_housekeeping_w: float = 0.004      # RTC, leak/pressure sensors, MCU retention
    # transmit
    modem: ac.ModemSpec = field(default_factory=ac.ModemSpec)
    alert_airtime_s: float = ac.airtime_s(ac.ModemSpec(), 47)
    checkin_period_h: float = 12.0
    checkin_airtime_s: float = 1.2
    p_rx_active_w: float = 0.35          # modem decoding while receiving a relayed packet
    # Hybrid propulsion duty is explicit; zero by default for a listening seabed node.
    thruster_active_hours_per_year: float = 0.0
    thruster_power_w: float = 0.0
    buoyancy_pump_active_hours_per_year: float = 0.0
    buoyancy_pump_power_w: float = 0.0

    def duty(self) -> float: return self.listen_s / self.cycle_s

def yearly_energy_wh(cfg: PowerConfig, alerts_tx_per_year: float = 40, relayed_pkts_per_year: float = 400) -> dict:
    h = 8760.0
    d = cfg.duty()
    e = {}
    e["listening"] = (d * cfg.p_listen_w + (1 - d) * cfg.p_sleep_w) * h
    e["wakeup_rx"] = cfg.p_wakeup_rx_w * h
    e["housekeeping"] = cfg.p_housekeeping_w * h
    tx_j = ac.tx_electrical_energy_j(cfg.modem, 1.0)
    e["alert_tx"] = alerts_tx_per_year * cfg.alert_airtime_s * tx_j / 3600.0
    e["checkin_tx"] = (h / cfg.checkin_period_h) * cfg.checkin_airtime_s * tx_j / 3600.0
    e["relay_rx_tx"] = relayed_pkts_per_year * cfg.alert_airtime_s * (tx_j + cfg.p_rx_active_w) / 3600.0   # J -> Wh
    e["rim_thruster"] = cfg.thruster_active_hours_per_year * cfg.thruster_power_w
    e["buoyancy_pump"] = cfg.buoyancy_pump_active_hours_per_year * cfg.buoyancy_pump_power_w
    e["total"] = sum(e.values())
    return e

def life_years(cfg: PowerConfig, **kw) -> float:
    return cfg.battery_wh * cfg.derate / yearly_energy_wh(cfg, **kw)["total"]

class PowerManager:
    """On-node state machine mirrored by firmware/src/kernel/power_manager.rs."""
    def __init__(self, cfg: PowerConfig | None = None):
        self.cfg = cfg or PowerConfig(); self.used_wh = 0.0; self.last_gasp_sent = False
    @property
    def remaining_frac(self) -> float:
        return max(0.0, 1.0 - self.used_wh / (self.cfg.battery_wh * self.cfg.derate))
    def spend(self, wh: float): self.used_wh += wh
    def mode(self) -> str:
        r = self.remaining_frac
        if r <= 0.02: return "LAST_GASP"
        if r <= 0.10: return "SURVIVAL"        # listen 1/4 duty, no relays of low-priority traffic
        return "NORMAL"
    def listen_cycle_s(self) -> float:
        return {"NORMAL": self.cfg.cycle_s, "SURVIVAL": self.cfg.cycle_s * 2.0, "LAST_GASP": self.cfg.cycle_s * 4.0}[self.mode()]

if __name__ == "__main__":
    cfg = PowerConfig(); e = yearly_energy_wh(cfg)
    for k, v in e.items(): print(f"  {k:13s} {v:8.1f} Wh/yr")
    print(f"battery life ~ {life_years(cfg):.1f} years  (duty {cfg.duty():.0%})")
    c2 = PowerConfig(listen_s=32, cycle_s=32); print(f"continuous listening instead: {life_years(c2):.1f} years")
    c3 = PowerConfig(thruster_active_hours_per_year=12.0, thruster_power_w=35.0)
    print(f"12 h/y rim-thruster operation: {life_years(c3):.1f} years")
