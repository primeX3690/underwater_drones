#include "subsea_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace subsea {
namespace {

constexpr double pi = 3.141592653589793238462643383279502884;
constexpr std::size_t fft_bins = sample_count / 2;
constexpr std::size_t first_noise_bin = 251;  // strictly above 500 Hz at 2048 samples/s

std::uint16_t quantize(double value, double scale) noexcept {
    if (!std::isfinite(value)) return 0;
    return static_cast<std::uint16_t>(std::clamp(std::round(value * scale), 0., 65535.));
}

void write_u16(ModemFrame& frame, std::size_t offset, std::uint16_t value) noexcept {
    frame[offset] = static_cast<std::uint8_t>(value);
    frame[offset + 1] = static_cast<std::uint8_t>(value >> 8);
}

std::uint16_t crc16(const ModemFrame& frame) noexcept {
    std::uint16_t crc = 0xffff;
    for (std::size_t i = 0; i < frame.size() - 2; ++i) {
        crc ^= static_cast<std::uint16_t>(frame[i]) << 8;
        for (int bit = 0; bit < 8; ++bit) {
            const std::uint16_t polynomial = (crc & 0x8000) ? 0x1021 : 0;
            crc = static_cast<std::uint16_t>((crc << 1) ^ polynomial);
        }
    }
    return crc;
}

}  // namespace

AcousticDsp::AcousticDsp() noexcept {
    for (std::size_t i = 0; i < sample_count; ++i) {
        hann_[i] = .5 - .5 * std::cos(2. * pi * i / (sample_count - 1));
    }
    for (std::size_t i = 0; i < fft_bins; ++i) {
        const double angle = -2. * pi * i / sample_count;
        cosine_[i] = std::cos(angle);
        sine_[i] = std::sin(angle);
    }
}

Spectrum AcousticDsp::analyze(const HydrophoneBlock& samples) const noexcept {
    HydrophoneBlock real{};
    HydrophoneBlock imaginary{};
    std::size_t reverse = 0;
    for (std::size_t i = 0; i < sample_count; ++i) {
        if (!std::isfinite(samples[i])) return {};
        real[reverse] = samples[i] * hann_[i];
        std::size_t bit = fft_bins;
        while (bit && (reverse & bit)) {
            reverse ^= bit;
            bit >>= 1;
        }
        reverse ^= bit;
    }
    for (std::size_t width = 2; width <= sample_count; width *= 2) {
        const std::size_t half = width / 2;
        const std::size_t stride = sample_count / width;
        for (std::size_t first = 0; first < sample_count; first += width) {
            for (std::size_t j = 0; j < half; ++j) {
                const std::size_t even = first + j;
                const std::size_t odd = even + half;
                const double c = cosine_[j * stride];
                const double s = sine_[j * stride];
                const double r = c * real[odd] - s * imaginary[odd];
                const double im = s * real[odd] + c * imaginary[odd];
                real[odd] = real[even] - r;
                imaginary[odd] = imaginary[even] - im;
                real[even] += r;
                imaginary[even] += im;
            }
        }
    }

    std::array<double, fft_bins - first_noise_bin + 1> noise{};
    double total = 0.;
    double peak = 0.;
    double low = 0.;
    double middle = 0.;
    for (std::size_t bin = 1; bin <= fft_bins; ++bin) {
        const double power = real[bin] * real[bin] + imaginary[bin] * imaginary[bin];
        total += power;
        peak = std::max(peak, power);
        if (bin >= 23 && bin < 73) low += power;
        if (bin >= 118 && bin < 188) middle += power;
        if (bin >= first_noise_bin) noise[bin - first_noise_bin] = power;
    }
    if (!std::isfinite(total)) return {};
    std::sort(noise.begin(), noise.end());
    const double floor = std::max(1e-12, .5 * (noise[noise.size() / 2 - 1] + noise[noise.size() / 2]));
    return {low / std::max(1e-12, total), middle / std::max(1e-12, total),
            10. * std::log10(std::max(1e-12, peak) / floor)};
}

Diagnostic fuse(std::uint16_t lost_node, const Gasp* gasp,
                const Witnesses& witnesses, std::size_t count) noexcept {
    Diagnostic result{};
    Witnesses usable{};
    for (std::size_t i = 0; i < std::min(count, witnesses.size()); ++i) {
        const auto& candidate = witnesses[i];
        const auto& spectrum = candidate.spectrum;
        if (candidate.node == lost_node || !std::isfinite(spectrum.snr_db) || spectrum.snr_db < 13. ||
            !(spectrum.low >= 0. && spectrum.low <= 1.) ||
            !(spectrum.middle >= 0. && spectrum.middle <= 1.)) continue;
        std::size_t position = 0;
        while (position < result.count && usable[position].node < candidate.node) ++position;
        if (position < result.count && usable[position].node == candidate.node) {
            usable[position] = candidate;
            continue;
        }
        if (result.count == usable.size()) continue;
        for (std::size_t j = result.count; j > position; --j) usable[j] = usable[j - 1];
        usable[position] = candidate;
        ++result.count;
    }
    std::uint8_t marine_mask = 0;
    std::uint8_t mechanical_mask = 0;
    std::size_t marine_count = 0;
    std::size_t mechanical_count = 0;
    for (std::size_t i = 0; i < result.count; ++i) {
        result.nodes[i] = usable[i].node;
        if (usable[i].spectrum.low >= .60) {
            marine_mask |= static_cast<std::uint8_t>(1u << i);
            ++marine_count;
        }
        if (usable[i].spectrum.middle >= .60) {
            mechanical_mask |= static_cast<std::uint8_t>(1u << i);
            ++mechanical_count;
        }
    }
    if (!gasp || !std::isfinite(gasp->peak_accel) || !(gasp->supply >= 0. && gasp->supply <= 1.) ||
        !std::isfinite(gasp->speed_change) || gasp->speed_change < 0.) return result;
    if (marine_count >= 2 && mechanical_count == 0 && gasp->supply > .8 && gasp->speed_change < .55) {
        result.cause = Cause::marine_contact;
        result.agreement_mask = marine_mask;
    }
    if (mechanical_count >= 2 && marine_count == 0 && gasp->supply < .4) {
        result.cause = Cause::mechanical_failure;
        result.agreement_mask = mechanical_mask;
    }
    return result;
}

ModemFrame encode_diagnostic(std::uint16_t incident, const Gasp* gasp, const Diagnostic& diagnostic) noexcept {
    ModemFrame frame{};
    frame[0] = 1;
    frame[1] = static_cast<std::uint8_t>(diagnostic.cause);
    frame[2] = static_cast<std::uint8_t>((gasp ? 1 : 0) | (diagnostic.agreement_mask ? 2 : 0));
    const std::size_t count = std::min(diagnostic.count, diagnostic.nodes.size());
    frame[3] = static_cast<std::uint8_t>(count);
    write_u16(frame, 4, incident);
    if (gasp) {
        write_u16(frame, 6, quantize(gasp->peak_accel, 100.));
        write_u16(frame, 8, quantize(gasp->speed_change, 100.));
        write_u16(frame, 10, quantize(gasp->supply, 1000.));
    }
    frame[12] = diagnostic.agreement_mask;
    for (std::size_t i = 0; i < count; ++i) write_u16(frame, 14 + 2 * i, diagnostic.nodes[i]);
    write_u16(frame, 30, crc16(frame));
    return frame;
}

}  // namespace subsea
