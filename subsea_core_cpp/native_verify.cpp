#include "subsea_core.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
bool measuring = false;
std::size_t allocations = 0;

void record() noexcept {
    if (measuring) ++allocations;
}

void release_aligned(void* p) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
}  // namespace

void* operator new(std::size_t size) {
    record();
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new(std::size_t size, std::align_val_t alignment) {
    record();
    const auto bytes = static_cast<std::size_t>(alignment);
    const auto aligned_size = size ? ((size - 1) / bytes + 1) * bytes : bytes;
#if defined(_WIN32)
    void* p = _aligned_malloc(aligned_size, bytes);
#else
    void* p = std::aligned_alloc(bytes, aligned_size);
#endif
    if (p) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) { return ::operator new(size, alignment); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    using namespace subsea;
    HydrophoneBlock block{};
    for (std::size_t i = 0; i < block.size(); ++i) block[i] = std::sin(.94 * static_cast<double>(i));
    const Gasp gasp{1.7, .2, .23};
    const Vec3 position{0., 0., 44.};
    const Vec3 zero{};
    const Mat3 noise{{{.04, 0., 0.}, {0., .04, 0.}, {0., 0., .04}}};

    measuring = true;
    Navigator nav(position, {0., 0., 0., 1.});
    AcousticDsp fft;
    SafetyGuard guard(500., 300., .08);
    bool ok = true;
    for (unsigned i = 0; i < 2000; ++i) {
        const auto spectrum = fft.analyze(block);
        Witnesses witnesses{};
        witnesses[0] = {1, spectrum};
        witnesses[1] = {2, spectrum};
        const Diagnostic event = fuse(3, &gasp, witnesses, 2);
        const ModemFrame frame = encode_diagnostic(3, &gasp, event);
        const double pressure = 101325. + 1025. * gravity * 44.;
        const bool predicted = nav.step_pressure(zero, {0., 0., -gravity}, pressure, &zero, 101325., 1025., 0.);
        const bool fixed = nav.delayed_fix(position, noise, position, two_way_range(.02, 0.) * 2. / sound_speed_mps);
        const auto alignment = align_dock(.15, .05, .01, true, false);
        const auto status = guard.update(nav.state()[2], false, .9);
        ok &= predicted && fixed && alignment.inductive_ready && !status.ascent_requested() && frame[1] == 2;
    }
    measuring = false;
    std::printf("C++ operator new calls in 2000 complete cycles: %zu\n", allocations);
    return ok && allocations == 0 ? 0 : 1;
}
