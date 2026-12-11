#include "subsea_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace subsea {
namespace {

template <std::size_t N>
bool finite(const std::array<double, N>& values) noexcept {
    return std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
}

bool normalize(Quaternion& q) noexcept {
    const double length = std::hypot(std::hypot(q[0], q[1]), std::hypot(q[2], q[3]));
    if (!std::isfinite(length) || length == 0.) return false;
    for (auto& value : q) value /= length;
    return true;
}

Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Quaternion multiply(const Quaternion& a, const Quaternion& b) noexcept {
    return {a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]};
}

Quaternion gyro_rotation(const Vec3& gyro, double dt) noexcept {
    const double half_angle = std::hypot(gyro[0], gyro[1], gyro[2]) * (.5 * dt);
    const double scale = .5 * dt * (half_angle < 1e-8 ? 1. : std::sin(half_angle) / half_angle);
    return {scale * gyro[0], scale * gyro[1], scale * gyro[2], std::cos(half_angle)};
}

Vec3 rotate(const Quaternion& q, const Vec3& vector) noexcept {
    const Vec3 imaginary{q[0], q[1], q[2]};
    const Vec3 first = cross(imaginary, vector);
    const Vec3 second = cross(imaginary, first);
    Vec3 result{};
    for (std::size_t i = 0; i < 3; ++i) result[i] = vector[i] + 2. * (q[3] * first[i] + second[i]);
    return result;
}

template <std::size_t N>
using Matrix = std::array<std::array<double, N>, N>;

template <std::size_t N>
bool cholesky(const Matrix<N>& input, Matrix<N>& lower) noexcept {
    for (std::size_t row = 0; row < N; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            double value = input[row][col];
            for (std::size_t k = 0; k < col; ++k) value -= lower[row][k] * lower[col][k];
            if (row == col) {
                if (!std::isfinite(value) || value <= 0.) return false;
                lower[row][col] = std::sqrt(value);
            } else {
                lower[row][col] = value / lower[col][col];
            }
        }
    }
    return true;
}

template <std::size_t N>
std::array<double, N> solve(const Matrix<N>& lower, std::array<double, N> rhs) noexcept {
    for (std::size_t row = 0; row < N; ++row) {
        for (std::size_t col = 0; col < row; ++col) rhs[row] -= lower[row][col] * rhs[col];
        rhs[row] /= lower[row][row];
    }
    for (std::size_t row = N; row-- > 0;) {
        for (std::size_t col = row + 1; col < N; ++col) rhs[row] -= lower[col][row] * rhs[col];
        rhs[row] /= lower[row][row];
    }
    return rhs;
}

}  // namespace

double depth_from_pressure(double pressure_pa, double surface_pa, double density, double gradient) noexcept {
    if (!finite(std::array<double, 4>{pressure_pa, surface_pa, density, gradient}) ||
        pressure_pa < surface_pa || surface_pa < 0. || density <= 0. || gradient < 0.) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double head = (pressure_pa - surface_pa) / gravity;
    return head / (.5 * density + .5 * std::sqrt(density * density + 2. * gradient * head));
}

double two_way_range(double elapsed_s, double turnaround_s) noexcept {
    if (!std::isfinite(elapsed_s) || !std::isfinite(turnaround_s) ||
        elapsed_s < turnaround_s || turnaround_s < 0.) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (elapsed_s - turnaround_s) * (.5 * sound_speed_mps);
}

Navigator::Navigator(const Vec3& position, const Quaternion& attitude) noexcept : attitude_(attitude) {
    std::copy(position.begin(), position.end(), state_.begin());
    if (!normalize(attitude_)) attitude_ = {0., 0., 0., 1.};
    const Vec6 diagonal{4., 4., .5, .1, .1, .1};
    for (std::size_t i = 0; i < diagonal.size(); ++i) covariance_[i][i] = diagonal[i];
}

bool Navigator::step_pressure(const Vec3& gyro, const Vec3& force, double pressure_pa, const Vec3* dvl,
                              double surface_pa, double density, double gradient, double dt,
                              const Quaternion* ahrs) noexcept {
    return step(gyro, force, depth_from_pressure(pressure_pa, surface_pa, density, gradient), dvl, dt, ahrs);
}

bool Navigator::step(const Vec3& gyro, const Vec3& force, double depth, const Vec3* dvl,
                     double dt, const Quaternion* ahrs) noexcept {
    if (!(dt > 0. && dt <= .1) || !finite(gyro) || !finite(force) || !std::isfinite(depth) ||
        (dvl && !finite(*dvl))) return false;
    Quaternion start = ahrs ? *ahrs : attitude_;
    if (!normalize(start)) return false;
    Vec3 acceleration = rotate(multiply(start, gyro_rotation(gyro, .5 * dt)), force);
    acceleration[2] += gravity;
    Quaternion end = multiply(start, gyro_rotation(gyro, dt));
    if (!normalize(end) || !finite(acceleration)) return false;

    const std::array<double, 2> b{.5 * dt * dt, dt};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        state_[axis] += dt * state_[axis + 3] + b[0] * acceleration[axis];
        state_[axis + 3] += b[1] * acceleration[axis];
    }
    Mat6 predicted{};
    for (std::size_t i = 0; i < 6; ++i) {
        for (std::size_t j = 0; j < 6; ++j) {
            double value = covariance_[i][j];
            if (i < 3) value += dt * covariance_[i + 3][j];
            if (j < 3) value += dt * covariance_[i][j + 3];
            if (i < 3 && j < 3) value += dt * dt * covariance_[i + 3][j + 3];
            if (i % 3 == j % 3) value += .045 * .045 * b[i / 3] * b[j / 3];
            predicted[i][j] = value;
        }
    }
    covariance_ = predicted;
    attitude_ = end;
    const double no_gate = std::numeric_limits<double>::infinity();
    dvl_locked_ = dvl != nullptr;
    if (dvl) {
        Mat3 noise{};
        for (std::size_t i = 0; i < 3; ++i) noise[i][i] = .016 * .016;
        if (!update<3>(rotate(attitude_, *dvl), {3, 4, 5}, noise, no_gate)) return false;
    }
    return update<1>({depth}, {2}, {{{.08 * .08}}}, no_gate);
}

bool Navigator::delayed_fix(const Vec3& fix, const Mat3& noise, const Vec3& query_position,
                            double age_s) noexcept {
    if (!finite(fix) || !finite(query_position) || !(age_s >= 0.) || !std::isfinite(age_s)) return false;
    Mat3 scratch{};
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            if (!std::isfinite(noise[i][j]) || std::abs(noise[i][j] - noise[j][i]) > 1e-10) return false;
        }
    }
    if (!cholesky(noise, scratch)) return false;
    Vec3 projected{};
    Mat3 inflated = noise;
    for (std::size_t i = 0; i < 3; ++i) {
        projected[i] = state_[i] + fix[i] - query_position[i];
        inflated[i][i] += (.12 * age_s) * (.12 * age_s);
    }
    if (!update<3>(projected, {0, 1, 2}, inflated, 16.3)) return false;
    ++fix_count_;
    return true;
}

template <std::size_t N>
bool Navigator::update(const std::array<double, N>& measurement, const std::array<std::size_t, N>& rows,
                       const Matrix<N>& noise, double gate) noexcept {
    Matrix<N> innovation{};
    Matrix<N> lower{};
    std::array<double, N> residual{};
    for (std::size_t i = 0; i < N; ++i) {
        residual[i] = measurement[i] - state_[rows[i]];
        for (std::size_t j = 0; j < N; ++j) innovation[i][j] = covariance_[rows[i]][rows[j]] + noise[i][j];
    }
    if (!cholesky(innovation, lower)) return false;
    const auto weighted_residual = solve(lower, residual);
    double squared_distance = 0.;
    for (std::size_t i = 0; i < N; ++i) squared_distance += residual[i] * weighted_residual[i];
    if (!std::isfinite(squared_distance) || squared_distance > gate) return false;

    std::array<std::array<double, N>, 6> gain{};
    Mat6 joseph{};
    for (std::size_t i = 0; i < 6; ++i) {
        std::array<double, N> covariance_column{};
        for (std::size_t k = 0; k < N; ++k) covariance_column[k] = covariance_[rows[k]][i];
        gain[i] = solve(lower, covariance_column);
        joseph[i][i] = 1.;
        for (std::size_t k = 0; k < N; ++k) {
            state_[i] += gain[i][k] * residual[k];
            joseph[i][rows[k]] -= gain[i][k];
        }
    }

    Mat6 left{};
    for (std::size_t i = 0; i < 6; ++i) {
        for (std::size_t j = 0; j < 6; ++j) {
            for (std::size_t k = 0; k < 6; ++k) left[i][j] += joseph[i][k] * covariance_[k][j];
        }
    }
    for (std::size_t i = 0; i < 6; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double value = 0.;
            for (std::size_t k = 0; k < 6; ++k) value += left[i][k] * joseph[j][k];
            for (std::size_t k = 0; k < N; ++k) {
                for (std::size_t l = 0; l < N; ++l) value += gain[i][k] * noise[k][l] * gain[j][l];
            }
            covariance_[i][j] = covariance_[j][i] = value;
        }
    }
    return true;
}

}  // namespace subsea
