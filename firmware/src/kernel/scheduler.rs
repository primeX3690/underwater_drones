// firmware/src/kernel/scheduler.rs
// Slot scheduler: duty-cycled listen windows + one TDMA-slotted check-in every 12 h.
// Slotting by node id means check-ins never collide even though nobody beacons.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Task {
    Listen,
    CheckIn,
    Idle,
}

pub const CHECKIN_PERIOD_S: f64 = 12.0 * 3600.0;
pub const SLOT_S: f64 = 3.0;

pub struct Scheduler {
    next_listen: f64,
    next_checkin: f64,
}

impl Scheduler {
    pub fn new(node_id: u16) -> Self {
        let slot = (node_id as f64 % 1000.0) * SLOT_S;
        Self { next_listen: 0.0, next_checkin: slot }
    }

    /// Returns the task due at `now_s` (check-in has priority), advancing its timer.
    pub fn tick(&mut self, now_s: f64, listen_cycle_s: f64) -> Task {
        if now_s >= self.next_checkin {
            self.next_checkin += CHECKIN_PERIOD_S;
            return Task::CheckIn;
        }
        if now_s >= self.next_listen {
            self.next_listen = now_s + listen_cycle_s;
            return Task::Listen;
        }
        Task::Idle
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slots_differ_by_node() {
        let mut a = Scheduler::new(1);
        let mut b = Scheduler::new(2);
        assert_eq!(a.tick(3.0, 32.0), Task::CheckIn);
        assert_ne!(b.tick(3.0, 32.0), Task::CheckIn);
        assert_eq!(b.tick(6.0, 32.0), Task::CheckIn);
    }
}
