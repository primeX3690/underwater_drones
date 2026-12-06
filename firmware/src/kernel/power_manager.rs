// firmware/src/kernel/power_manager.rs
// Energy-based (Wh) battery model mirroring core/uwmesh/power.py. The old version removed 0.0001 %/s,
// i.e. a dead battery after ~11.6 days instead of a year, and printed from kernel code.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PowerMode {
    Normal,
    Survival, // <10 %: halve listen duty, relay only high-priority traffic
    LastGasp, // <2 %: one final beacon so the navy knows to replace this node
}

pub const BATTERY_WH: f32 = 3000.0;
pub const DERATE: f32 = 0.80;
pub const LISTEN_S: f32 = 8.0;
pub const CYCLE_S: f32 = 32.0;
pub const P_LISTEN_W: f32 = 0.150;
pub const P_SLEEP_W: f32 = 0.005;
pub const P_WAKEUP_RX_W: f32 = 0.003; // always-on wake-up tone detector (needed to relay for neighbours)
pub const P_HOUSEKEEPING_W: f32 = 0.004;

pub struct PowerManager {
    used_wh: f32,
    last_gasp_sent: bool,
}

impl PowerManager {
    pub fn new() -> Self {
        Self { used_wh: 0.0, last_gasp_sent: false }
    }

    fn usable_wh() -> f32 {
        BATTERY_WH * DERATE
    }

    pub fn remaining_frac(&self) -> f32 {
        let r = 1.0 - self.used_wh / Self::usable_wh();
        if r < 0.0 {
            0.0
        } else {
            r
        }
    }

    pub fn mode(&self) -> PowerMode {
        let r = self.remaining_frac();
        if r <= 0.02 {
            PowerMode::LastGasp
        } else if r <= 0.10 {
            PowerMode::Survival
        } else {
            PowerMode::Normal
        }
    }

    /// Seconds between listen windows for the current mode (longer when the battery is low).
    pub fn listen_cycle_s(&self) -> f32 {
        match self.mode() {
            PowerMode::Normal => CYCLE_S,
            PowerMode::Survival => CYCLE_S * 2.0,
            PowerMode::LastGasp => CYCLE_S * 4.0,
        }
    }

    /// Account for one listen cycle of `cycle_s` seconds that included `listen_s` of active listening.
    pub fn account_cycle(&mut self, cycle_s: f32, listen_s: f32) {
        let base = (P_SLEEP_W + P_WAKEUP_RX_W + P_HOUSEKEEPING_W) * cycle_s;
        let listen = (P_LISTEN_W - P_SLEEP_W) * listen_s;
        self.used_wh += (base + listen) / 3600.0;
    }

    pub fn account_tx(&mut self, joules: f32) {
        self.used_wh += joules / 3600.0;
    }

    /// True exactly once, when the node should send its final beacon.
    pub fn take_last_gasp(&mut self) -> bool {
        if self.mode() == PowerMode::LastGasp && !self.last_gasp_sent {
            self.last_gasp_sent = true;
            true
        } else {
            false
        }
    }

    pub fn is_dead(&self) -> bool {
        self.remaining_frac() <= 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_year_uses_about_half_the_pack() {
        let mut p = PowerManager::new();
        let cycles = (365.0 * 86400.0 / CYCLE_S) as u64;
        for _ in 0..cycles {
            p.account_cycle(CYCLE_S, LISTEN_S);
        }
        assert!(p.remaining_frac() > 0.7, "remaining {}", p.remaining_frac());
        assert_eq!(p.mode(), PowerMode::Normal);
    }
    #[test]
    fn last_gasp_fires_once() {
        let mut p = PowerManager::new();
        p.account_tx(BATTERY_WH * DERATE * 3600.0 * 0.985);
        assert!(p.take_last_gasp());
        assert!(!p.take_last_gasp());
    }
}
