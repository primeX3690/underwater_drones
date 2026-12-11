#include "subsea_core.hpp"

#include <algorithm>
#include <cmath>

namespace subsea {

SafetyGuard::SafetyGuard(double hull_rating_m, double operating_limit_m, double minimum_charge) noexcept
    : rating_(hull_rating_m), operating_limit_(operating_limit_m), minimum_charge_(minimum_charge) {}

bool SafetyGuard::valid(double depth, double charge) const noexcept {
    return std::isfinite(depth) && depth >= 0. && std::isfinite(rating_) &&
           operating_limit_ > 0. && operating_limit_ < .9 * rating_ &&
           charge >= 0. && charge <= 1. && minimum_charge_ > 0. && minimum_charge_ < 1.;
}

SafetyStatus SafetyGuard::update(double depth, bool wet, double charge) noexcept {
    const bool healthy = valid(depth, charge);
    if (!healthy) reasons_ |= SafetyReason::sensor;
    if (healthy && depth >= .9 * rating_) reasons_ |= SafetyReason::depth_margin;
    if (wet) reasons_ |= SafetyReason::leak;
    if (healthy && charge <= minimum_charge_) reasons_ |= SafetyReason::battery;
    return {reasons_, healthy && depth > operating_limit_};
}

bool SafetyGuard::reset(double depth, bool wet, double charge) noexcept {
    if (!valid(depth, charge) || wet || charge <= minimum_charge_ || depth > operating_limit_) return false;
    reasons_ = 0;
    return true;
}

DockAlignment align_dock(double range, double incidence, double speed, bool restrained, bool inhibited) noexcept {
    if (inhibited || !std::isfinite(range) || range < 0. || range > 3. || !std::isfinite(incidence) ||
        !std::isfinite(speed) || speed < 0.) return {};
    const double angle = std::abs(incidence);
    const bool slow = speed <= .20;
    const bool ready = slow && range <= .20 && angle <= .25;
    if (restrained) return {ready, slow && range <= .25 && angle <= .55, 0., 0.};
    const double surge = slow && !ready && angle <= .25 ? std::clamp((range - .20) / 2., 0., 1.) : 0.;
    return {ready, false, surge, std::clamp(-incidence / .55, -1., 1.)};
}

}  // namespace subsea
