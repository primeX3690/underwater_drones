// firmware/src/sensors/six_dof_kinematics.rs
// Rigid-body state with SIGNED quadratic drag (the old code used powi(2), which made drag always
// negative regardless of direction) and a seabed-rest model: the normal case is "do not move".

pub struct SixDofState {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub orientation: [f32; 3],
    pub angular_velocity: [f32; 3],
}

const RHO: f32 = 1025.0;
const CD: f32 = 1.0;
const AREA_M2: f32 = 0.10;
const MASS_KG: f32 = 45.0;

fn drag(v_rel: f32) -> f32 {
    -0.5 * RHO * CD * AREA_M2 * v_rel * v_rel.abs() // opposes relative motion
}

impl SixDofState {
    pub fn new() -> Self {
        Self { position: [0.0, 0.0, -1500.0], velocity: [0.0; 3], orientation: [0.0; 3], angular_velocity: [0.0; 3] }
    }

    pub fn step_free(&mut self, thrust_n: [f32; 3], current: [f32; 3], dt: f32) {
        for i in 0..3 {
            let f = thrust_n[i] + drag(self.velocity[i] - current[i]);
            self.velocity[i] += f / MASS_KG * dt;
            self.position[i] += self.velocity[i] * dt;
        }
        for i in 0..3 {
            self.angular_velocity[i] *= 0.95;
            self.orientation[i] += self.angular_velocity[i] * dt;
        }
    }
}

/// Resting on the seabed: stays put while current drag <= mu * weight-in-water.
pub struct SeabedRest {
    pub weight_in_water_n: f32,
    pub mu: f32,
}

impl SeabedRest {
    pub fn new() -> Self {
        Self { weight_in_water_n: 100.0, mu: 0.4 }
    }
    pub fn drag_n(current_mps: f32) -> f32 {
        0.5 * RHO * CD * AREA_M2 * current_mps * current_mps
    }
    pub fn holds(&self, current_mps: f32) -> bool {
        Self::drag_n(current_mps) <= self.mu * self.weight_in_water_n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drag_opposes_motion_both_ways() {
        assert!(drag(1.0) < 0.0);
        assert!(drag(-1.0) > 0.0);
    }
    #[test]
    fn rests_in_normal_deep_currents() {
        let r = SeabedRest::new();
        assert!(r.holds(0.2));
        assert!(!r.holds(1.2));
    }
}
