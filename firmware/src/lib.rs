#![no_std]

#[path = "sensors/depth_guard.rs"]
pub mod depth_guard;
#[path = "sensors/thruster_buoyancy_ctrl.rs"]
pub mod thruster_buoyancy_ctrl;

pub mod sensors {
    pub use crate::depth_guard;
    pub use crate::thruster_buoyancy_ctrl;
}

#[cfg(test)]
#[path = "sensors/kat_tests.rs"]
mod sensor_kat_tests;
