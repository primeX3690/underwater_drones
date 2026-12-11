#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace subsea {

using Vec3 = std::array<double, 3>;
using Vec6 = std::array<double, 6>;
using Quaternion = std::array<double, 4>;  // x, y, z, w, body to NED
using Mat3 = std::array<Vec3, 3>;
using Mat6 = std::array<Vec6, 6>;

constexpr double gravity = 9.81;
constexpr double sound_speed_mps = 1500.0;
constexpr double nav_period_s = 0.05;

double depth_from_pressure(double pressure_pa, double surface_pa, double surface_density,
                           double density_gradient) noexcept;
double two_way_range(double elapsed_s, double turnaround_s) noexcept;

class Navigator {
public:
    Navigator(const Vec3& position, const Quaternion& attitude) noexcept;
    bool step(const Vec3& gyro, const Vec3& force, double depth, const Vec3* dvl,
              double dt = nav_period_s, const Quaternion* ahrs = nullptr) noexcept;
    bool step_pressure(const Vec3& gyro, const Vec3& force, double pressure_pa, const Vec3* dvl,
                       double surface_pa, double density, double gradient, double dt = nav_period_s,
                       const Quaternion* ahrs = nullptr) noexcept;
    bool delayed_fix(const Vec3& fix, const Mat3& noise, const Vec3& query_position,
                     double age_s) noexcept;

    const Vec6& state() const noexcept { return state_; }
    const Mat6& covariance() const noexcept { return covariance_; }
    const Quaternion& attitude() const noexcept { return attitude_; }
    std::uint32_t fix_count() const noexcept { return fix_count_; }
    bool dvl_locked() const noexcept { return dvl_locked_; }

private:
    template <std::size_t N>
    bool update(const std::array<double, N>& measurement, const std::array<std::size_t, N>& rows,
                const std::array<std::array<double, N>, N>& noise, double gate) noexcept;

    Vec6 state_{};
    Mat6 covariance_{};
    Quaternion attitude_{};
    std::uint32_t fix_count_{};
    bool dvl_locked_{};
};

constexpr std::size_t sample_count = 1024;
constexpr std::size_t max_witnesses = 8;
using HydrophoneBlock = std::array<double, sample_count>;

struct Spectrum { double low; double middle; double snr_db; };

class AcousticDsp {
public:
    AcousticDsp() noexcept;
    Spectrum analyze(const HydrophoneBlock& samples) const noexcept;

private:
    HydrophoneBlock hann_{};
    std::array<double, sample_count / 2> cosine_{};
    std::array<double, sample_count / 2> sine_{};
};

enum class Cause : std::uint8_t { inconclusive, marine_contact, mechanical_failure };
struct Gasp { double peak_accel; double speed_change; double supply; };
struct Witness { std::uint16_t node; Spectrum spectrum; };
using Witnesses = std::array<Witness, max_witnesses>;

struct Diagnostic {
    Cause cause{};
    std::array<std::uint16_t, max_witnesses> nodes{};
    std::size_t count{};
    std::uint8_t agreement_mask{};
};

Diagnostic fuse(std::uint16_t lost_node, const Gasp* gasp, const Witnesses& witnesses,
                std::size_t count) noexcept;
using ModemFrame = std::array<std::uint8_t, 32>;
ModemFrame encode_diagnostic(std::uint16_t incident, const Gasp* gasp,
                             const Diagnostic& diagnostic) noexcept;

enum SafetyReason : std::uint8_t { depth_margin = 1, leak = 2, battery = 4, sensor = 8 };

struct SafetyStatus {
    std::uint8_t reasons{};
    bool depth_warning{};
    bool ascent_requested() const noexcept { return reasons != 0; }
    bool thruster_inhibit() const noexcept { return reasons != 0; }
    bool simulated_ballast_release() const noexcept { return (reasons & (depth_margin | leak)) != 0; }
};

class SafetyGuard {
public:
    SafetyGuard(double hull_rating_m, double operating_limit_m, double minimum_charge) noexcept;
    SafetyStatus update(double depth_m, bool wet, double state_of_charge) noexcept;
    bool reset(double depth_m, bool wet, double state_of_charge) noexcept;

private:
    bool valid(double depth_m, double charge) const noexcept;
    double rating_;
    double operating_limit_;
    double minimum_charge_;
    std::uint8_t reasons_{};
};

struct DockAlignment {
    bool capture_ready{};
    bool inductive_ready{};
    double forward_request{};  // dimensionless SITL advisory in [0, 1]
    double yaw_request{};      // dimensionless SITL advisory in [-1, 1]
};

DockAlignment align_dock(double range_m, double incidence_rad, double speed_mps,
                         bool restrained, bool inhibited) noexcept;

}  // namespace subsea
