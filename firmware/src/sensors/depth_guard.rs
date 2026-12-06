// firmware/src/sensors/depth_guard.rs - pressure, depth-rating alerts (op range 60-300 m, hull rated 500 m).
const RHO: f32 = 1025.0;
const G: f32 = 9.81;

pub fn pressure_bar(depth_m: f32) -> f32 {
    1.01325 + RHO * G * depth_m / 1.0e5
}

pub fn bar_to_psi(bar: f32) -> f32 {
    bar * 14.5038
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum DepthState {
    Ok,
    Warning,  // below the operating limit
    Critical, // within 10 % of the hull rating: abort dive, blow ballast
}

pub fn state(depth_m: f32, op_limit_m: f32, hull_rating_m: f32) -> DepthState {
    if !depth_m.is_finite()
        || !op_limit_m.is_finite()
        || !hull_rating_m.is_finite()
        || depth_m < 0.0
        || op_limit_m <= 0.0
        || hull_rating_m <= op_limit_m
    {
        DepthState::Critical
    } else if depth_m >= 0.9 * hull_rating_m {
        DepthState::Critical
    } else if depth_m > op_limit_m {
        DepthState::Warning
    } else {
        DepthState::Ok
    }
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct DepthDecision {
    pub state: DepthState,
    pub emergency_buoyancy: bool,
    pub inhibit_thruster: bool,
    pub release_ballast: bool,
}

/// Deterministic threshold decision. The fail-safe activates at 90% of the
/// rated depth, before the hull's specified crush-depth limit.
pub fn decision(depth_m: f32, op_limit_m: f32, hull_rating_m: f32) -> DepthDecision {
    let valid = depth_m.is_finite()
        && op_limit_m.is_finite()
        && hull_rating_m.is_finite()
        && depth_m >= 0.0
        && op_limit_m > 0.0
        && hull_rating_m > op_limit_m;
    let emergency = !valid || depth_m >= 0.9 * hull_rating_m;
    DepthDecision {
        state: state(depth_m, op_limit_m, hull_rating_m),
        emergency_buoyancy: emergency,
        inhibit_thruster: emergency,
        release_ballast: emergency,
    }
}

/// Stateful latch prevents a transient shallowing reading from re-enabling drive.
pub struct DepthGuard {
    emergency_latched: bool,
}

impl DepthGuard {
    pub const fn new() -> Self {
        Self {
            emergency_latched: false,
        }
    }

    pub fn update(&mut self, depth_m: f32, op_limit_m: f32, hull_rating_m: f32) -> DepthDecision {
        let current = decision(depth_m, op_limit_m, hull_rating_m);
        self.emergency_latched |= current.emergency_buoyancy;
        if self.emergency_latched {
            DepthDecision {
                state: current.state,
                emergency_buoyancy: true,
                inhibit_thruster: true,
                release_ballast: true,
            }
        } else {
            current
        }
    }

    /// Explicit recovery acknowledgement; refuses reset above the operating limit.
    pub fn reset_after_recovery(&mut self, depth_m: f32, op_limit_m: f32) -> bool {
        if depth_m.is_finite() && op_limit_m.is_finite() && depth_m >= 0.0 && depth_m <= op_limit_m {
            self.emergency_latched = false;
            true
        } else {
            false
        }
    }

    pub fn emergency_is_latched(&self) -> bool {
        self.emergency_latched
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn states() {
        assert_eq!(state(250.0, 300.0, 500.0), DepthState::Ok);
        assert_eq!(state(320.0, 300.0, 500.0), DepthState::Warning);
        assert_eq!(state(460.0, 300.0, 500.0), DepthState::Critical);
        assert!((bar_to_psi(31.2) - 452.5).abs() < 1.0);
    }

    #[test]
    fn fail_safe_latches_on_crush_depth_approach_and_sensor_fault() {
        let mut guard = DepthGuard::new();
        let active = guard.update(450.0, 300.0, 500.0);
        assert!(active.emergency_buoyancy && active.inhibit_thruster && active.release_ballast);
        assert!(guard.update(200.0, 300.0, 500.0).emergency_buoyancy);
        assert!(!guard.reset_after_recovery(301.0, 300.0));
        assert!(guard.reset_after_recovery(200.0, 300.0));
        assert!(guard.update(f32::NAN, 300.0, 500.0).inhibit_thruster);
    }
}
