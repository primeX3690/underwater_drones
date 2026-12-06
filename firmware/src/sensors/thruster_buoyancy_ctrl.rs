use crate::sensors::depth_guard::DepthGuard;

/// No-heap actuator-control core. The board-specific PWM/ESC and pump drivers
/// consume `ActuatorOutput`; this module deliberately performs no register I/O.
const ESC_MIN_US: u16 = 1000;
const ESC_NEUTRAL_US: u16 = 1500;
const ESC_MAX_US: u16 = 2000;
const PUMP_OFF_US: u16 = 1000;
const PUMP_MIN_US: u16 = 1100;
const PUMP_MAX_US: u16 = 2000;
const MAX_BUOYANCY_VOLUME_M3: f32 = 0.001;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ControlError {
    InvalidInput,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PumpDirection {
    Off,
    IncreaseBuoyancy,
    DecreaseBuoyancy,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActuatorOutput {
    pub esc_pwm_us: u16,
    pub pump_pwm_us: u16,
    pub pump_direction: PumpDirection,
    pub thruster_rpm: f32,
    pub emergency_buoyancy: bool,
    pub release_ballast: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControllerConfig {
    pub max_rpm: f32,
    pub max_rpm_slew_rpm_s: f32,
    pub pump_kp: f32,
    pub pump_ki: f32,
    pub pump_kd: f32,
}

impl ControllerConfig {
    pub const fn default() -> Self {
        Self {
            max_rpm: 1200.0,
            max_rpm_slew_rpm_s: 300.0,
            pump_kp: 1000.0,
            pump_ki: 20.0,
            pump_kd: 0.0,
        }
    }

    fn valid(self) -> bool {
        self.max_rpm.is_finite()
            && self.max_rpm > 0.0
            && self.max_rpm_slew_rpm_s.is_finite()
            && self.max_rpm_slew_rpm_s > 0.0
            && self.pump_kp.is_finite()
            && self.pump_kp >= 0.0
            && self.pump_ki.is_finite()
            && self.pump_ki >= 0.0
            && self.pump_kd.is_finite()
            && self.pump_kd >= 0.0
    }
}

pub struct ThrusterBuoyancyCtrl {
    config: ControllerConfig,
    rpm_applied: f32,
    pump_integral: f32,
    previous_pump_error: f32,
    has_previous_error: bool,
    emergency_latched: bool,
}

impl ThrusterBuoyancyCtrl {
    pub const fn new() -> Self {
        Self::with_config(ControllerConfig::default())
    }

    pub const fn with_config(config: ControllerConfig) -> Self {
        Self {
            config,
            rpm_applied: 0.0,
            pump_integral: 0.0,
            previous_pump_error: 0.0,
            has_previous_error: false,
            emergency_latched: false,
        }
    }

    pub fn update(
        &mut self,
        thruster_rpm_setpoint: f32,
        target_buoyancy_volume_m3: f32,
        measured_buoyancy_volume_m3: f32,
        dt_s: f32,
    ) -> Result<ActuatorOutput, ControlError> {
        let valid = self.config.valid()
            && thruster_rpm_setpoint.is_finite()
            && target_buoyancy_volume_m3.is_finite()
            && measured_buoyancy_volume_m3.is_finite()
            && dt_s.is_finite()
            && dt_s > 0.0
            && target_buoyancy_volume_m3.abs() <= MAX_BUOYANCY_VOLUME_M3
            && measured_buoyancy_volume_m3.abs() <= MAX_BUOYANCY_VOLUME_M3;
        if !valid {
            self.emergency_latched = true;
            self.rpm_applied = 0.0;
            self.pump_integral = 0.0;
            return Err(ControlError::InvalidInput);
        }
        if self.emergency_latched {
            return Ok(self.emergency_output());
        }

        let rpm_target = clamp(
            thruster_rpm_setpoint,
            -self.config.max_rpm,
            self.config.max_rpm,
        );
        let max_delta = self.config.max_rpm_slew_rpm_s * dt_s;
        self.rpm_applied += clamp(rpm_target - self.rpm_applied, -max_delta, max_delta);

        let error = target_buoyancy_volume_m3 - measured_buoyancy_volume_m3;
        let derivative = if self.has_previous_error {
            (error - self.previous_pump_error) / dt_s
        } else {
            0.0
        };
        let candidate_integral = clamp(
            self.pump_integral + self.config.pump_ki * error * dt_s,
            -1.0,
            1.0,
        );
        let candidate_command = self.config.pump_kp * error
            + candidate_integral
            + self.config.pump_kd * derivative;
        let pump_command = clamp(candidate_command, -1.0, 1.0);
        if candidate_command == pump_command
            || (candidate_command > 1.0 && error < 0.0)
            || (candidate_command < -1.0 && error > 0.0)
        {
            self.pump_integral = candidate_integral;
        }
        self.previous_pump_error = error;
        self.has_previous_error = true;
        Ok(self.normal_output(pump_command))
    }

    pub fn update_with_depth_guard(
        &mut self,
        depth_guard: &mut DepthGuard,
        depth_m: f32,
        op_limit_m: f32,
        hull_rating_m: f32,
        thruster_rpm_setpoint: f32,
        target_buoyancy_volume_m3: f32,
        measured_buoyancy_volume_m3: f32,
        dt_s: f32,
    ) -> Result<ActuatorOutput, ControlError> {
        let depth_decision = depth_guard.update(depth_m, op_limit_m, hull_rating_m);
        if depth_decision.emergency_buoyancy || depth_decision.inhibit_thruster {
            Ok(self.emergency_buoyancy())
        } else {
            self.update(
                thruster_rpm_setpoint,
                target_buoyancy_volume_m3,
                measured_buoyancy_volume_m3,
                dt_s,
            )
        }
    }

    /// Latch maximum positive buoyancy, ballast release, and thruster inhibit.
    pub fn emergency_buoyancy(&mut self) -> ActuatorOutput {
        self.emergency_latched = true;
        self.rpm_applied = 0.0;
        self.pump_integral = 0.0;
        self.emergency_output()
    }

    /// Reset is explicit; callers should only invoke it after a reviewed recovery.
    pub fn clear_emergency(&mut self) {
        self.emergency_latched = false;
        self.previous_pump_error = 0.0;
        self.has_previous_error = false;
        self.pump_integral = 0.0;
    }

    pub fn emergency_is_latched(&self) -> bool {
        self.emergency_latched
    }

    fn normal_output(&self, pump_command: f32) -> ActuatorOutput {
        let esc_fraction = self.rpm_applied / self.config.max_rpm;
        let esc_pwm_us = (ESC_NEUTRAL_US as f32 + esc_fraction * 500.0)
            .round()
            .clamp(ESC_MIN_US as f32, ESC_MAX_US as f32) as u16;
        let magnitude = pump_command.abs();
        let pump_direction = if magnitude < 0.001 {
            PumpDirection::Off
        } else if pump_command > 0.0 {
            PumpDirection::IncreaseBuoyancy
        } else {
            PumpDirection::DecreaseBuoyancy
        };
        let pump_pwm_us = if pump_direction == PumpDirection::Off {
            PUMP_OFF_US
        } else {
            (PUMP_MIN_US as f32 + magnitude * (PUMP_MAX_US - PUMP_MIN_US) as f32)
                .round()
                .clamp(PUMP_MIN_US as f32, PUMP_MAX_US as f32) as u16
        };
        ActuatorOutput {
            esc_pwm_us,
            pump_pwm_us,
            pump_direction,
            thruster_rpm: self.rpm_applied,
            emergency_buoyancy: false,
            release_ballast: false,
        }
    }

    fn emergency_output(&self) -> ActuatorOutput {
        ActuatorOutput {
            esc_pwm_us: ESC_NEUTRAL_US,
            pump_pwm_us: PUMP_MAX_US,
            pump_direction: PumpDirection::IncreaseBuoyancy,
            thruster_rpm: 0.0,
            emergency_buoyancy: true,
            release_ballast: true,
        }
    }
}

const fn clamp(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}
