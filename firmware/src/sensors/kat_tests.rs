use super::depth_guard::{decision, DepthGuard, DepthState};
use super::thruster_buoyancy_ctrl::{
    ControlError, PumpDirection, ThrusterBuoyancyCtrl,
};

#[test]
fn rim_thruster_esc_ramps_and_ballast_pid_drives_pump() {
    let mut ctrl = ThrusterBuoyancyCtrl::new();
    let out = ctrl.update(1200.0, 0.0005, 0.0, 0.1).unwrap();
    assert_eq!(out.thruster_rpm, 30.0);
    assert_eq!(out.pump_direction, PumpDirection::IncreaseBuoyancy);
    assert!(out.pump_pwm_us > 1100);
    assert!((1000..=2000).contains(&out.esc_pwm_us));
}

#[test]
fn emergency_depth_action_inhibits_thruster_and_latches_until_acknowledged() {
    let action = decision(450.0, 300.0, 500.0);
    assert_eq!(action.state, DepthState::Critical);
    assert!(action.emergency_buoyancy && action.inhibit_thruster && action.release_ballast);

    let mut guard = DepthGuard::new();
    assert!(guard.update(450.0, 300.0, 500.0).emergency_buoyancy);
    assert!(guard.update(100.0, 300.0, 500.0).inhibit_thruster);
    assert!(guard.reset_after_recovery(100.0, 300.0));
    assert!(!guard.update(100.0, 300.0, 500.0).inhibit_thruster);
}

#[test]
fn depth_guard_drives_actuator_emergency_output() {
    let mut guard = DepthGuard::new();
    let mut ctrl = ThrusterBuoyancyCtrl::new();
    let out = ctrl
        .update_with_depth_guard(
            &mut guard, 450.0, 300.0, 500.0, 600.0, 0.0005, 0.0, 0.1,
        )
        .unwrap();
    assert_eq!(out.esc_pwm_us, 1500);
    assert_eq!(out.pump_pwm_us, 2000);
    assert_eq!(out.thruster_rpm, 0.0);
    assert!(out.emergency_buoyancy && out.release_ballast);
}

#[test]
fn invalid_actuator_sensor_value_latches_emergency() {
    let mut ctrl = ThrusterBuoyancyCtrl::new();
    assert_eq!(
        ctrl.update(0.0, f32::NAN, 0.0, 0.1),
        Err(ControlError::InvalidInput)
    );
    assert!(ctrl.emergency_is_latched());
    let out = ctrl.emergency_buoyancy();
    assert_eq!(out.thruster_rpm, 0.0);
    assert_eq!(out.pump_direction, PumpDirection::IncreaseBuoyancy);
    assert!(out.emergency_buoyancy && out.release_ballast);
}
