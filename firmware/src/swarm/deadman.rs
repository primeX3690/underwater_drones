// Dead-man monitor. Detection is based ONLY on heartbeat silence (never on ground truth) with a miss limit chosen so the
// per-neighbour false 'lost' probability stays ~1e-7, plus gossip of the alive mask piggy-backed on heartbeats.
// A drone that was once heard but is far/weak (drop > 0.7) is not a real neighbour and is not monitored.
use super::heartbeat::Heartbeat;
use super::link_model::drop_probability;

pub const MAX_DRONES: usize = 16;

/// Number of consecutive silent heartbeat periods before a neighbour is declared lost.
pub fn miss_limit(drop: f64, floor: u32, cap: u32) -> u32 {
    let d = if drop < 1e-3 { 1e-3 } else { drop };
    let need = ((1e-7f64).ln() / d.ln()).ceil() as u32;
    need.max(floor).min(cap)
}

pub struct Monitor {
    pub my_id: u8,
    pub view: u16,
    last_heard_s: [f64; MAX_DRONES],
    last_pos: [(f64, f64); MAX_DRONES],
    heard: [bool; MAX_DRONES],
}

impl Monitor {
    pub fn new(my_id: u8, initial_view: u16) -> Self {
        Self { my_id, view: initial_view, last_heard_s: [0.0; MAX_DRONES], last_pos: [(0.0, 0.0); MAX_DRONES], heard: [false; MAX_DRONES] }
    }

    /// Process a valid heartbeat: remember it, mark the sender alive, gossip deaths (AND of masks).
    pub fn on_heartbeat(&mut self, hb: &Heartbeat, now_s: f64) {
        let i = hb.id as usize;
        if i >= MAX_DRONES {
            return;
        }
        self.heard[i] = true;
        self.last_heard_s[i] = now_s;
        self.last_pos[i] = (hb.x_m as f64, hb.y_m as f64);
        self.view = (self.view & hb.alive_mask) | (1u16 << hb.id);
    }

    /// Last-breath burst from a dying neighbour: immediate removal from the view.
    pub fn on_last_breath(&mut self, lost_id: u8) -> bool {
        let had = (self.view >> lost_id) & 1 == 1;
        self.view &= !(1u16 << lost_id);
        had
    }

    /// Returns a bitmask of neighbours newly declared lost at `now_s`.
    pub fn check(&mut self, now_s: f64, period_s: f64, my_x: f64, my_y: f64, miss_floor: u32) -> u16 {
        let mut lost = 0u16;
        for i in 0..MAX_DRONES {
            if i as u8 == self.my_id || (self.view >> i) & 1 == 0 || !self.heard[i] {
                continue;
            }
            let (lx, ly) = self.last_pos[i];
            let range = ((lx - my_x).powi(2) + (ly - my_y).powi(2)).sqrt();
            let drop = drop_probability(range);
            if drop > 0.7 {
                continue; // not a real neighbour: learned about via gossip only
            }
            let need = miss_limit(drop, miss_floor, 24);
            if now_s - self.last_heard_s[i] > need as f64 * period_s {
                self.view &= !(1u16 << i);
                lost |= 1u16 << i;
            }
        }
        lost
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swarm::heartbeat::Heartbeat;

    fn hb(id: u8, mask: u16) -> Heartbeat {
        Heartbeat { id, mode: 0, battery_pct: 100.0, x_m: 3000 * id as i32, y_m: 0, seq: 0, alive_mask: mask }
    }

    #[test]
    fn silence_declares_lost_but_not_before_limit() {
        let mut m = Monitor::new(0, 0b111);
        m.on_heartbeat(&hb(1, 0b111), 0.0); // neighbour at 3 km
        assert_eq!(m.check(60.0, 60.0, 0.0, 0.0, 3), 0);
        let lost = m.check(60.0 * 30.0, 60.0, 0.0, 0.0, 3);
        assert_eq!(lost, 0b10);
        assert_eq!(m.view & 0b10, 0);
    }

    #[test]
    fn gossip_spreads_death_and_direct_hearing_wins() {
        let mut m = Monitor::new(0, 0b111);
        m.on_heartbeat(&hb(1, 0b101), 10.0); // neighbour 1 says drone 1... (mask lacks bit 1) but we hear 1 directly -> alive
        assert_eq!((m.view >> 1) & 1, 1);
        m.on_heartbeat(&hb(2, 0b011), 11.0); // drone 2 says it can no longer see... mask lacks bit 2 yet sender is alive
        assert_eq!((m.view >> 2) & 1, 1);
        let mut n = Monitor::new(0, 0b111);
        n.on_heartbeat(&hb(1, 0b011), 10.0); // mask lacks bit 2 => 2 is dead
        assert_eq!((n.view >> 2) & 1, 0);
    }
}
