# Subsea C++ SITL validation

The C++17 kernels were checked against the existing Python/NumPy model in the seeded inspection SITL. The run sampled the three-vehicle fleet and all relayed events once per simulated second for 32 seconds. The native filter also ran 480 controlled updates with bottom-lock outages and accepted and rejected delayed fixes.

| Check | Acceptance | Measured |
| --- | --- | --- |
| Native SITL telemetry and events, maximum absolute numeric error | < 1e-5 | 3.24178e-10 |
| Python fallback SITL telemetry and events, maximum absolute numeric error | < 1e-5 | 0 |
| Navigation state, covariance and attitude matrix, maximum absolute error | < 1e-5 | 4.9738e-14 |
| FFT band fractions and SNR in dB, maximum absolute error | < 1e-5 | 2.84217e-14 |
| 1024-sample FFT, EKF and delayed fix through pybind11, p99 | < 5 ms | 0.027603 ms |
| Same workload, median | Recorded | 0.0153 ms |
| Diagnostic frame | < 64 bytes | 32 bytes including CRC-16 |
| C++ allocation operators, initialization plus 2,000 cycles | 0 regular or aligned `new` calls | 0 calls |

Test run: 8 checks, 0 failures, 0 errors, 0 skipped. Host: Windows-11-10.0.26300-SP0, AMD64, Python 3.14.6. The timing sample contains 2,000 iterations after 200 warmup iterations and includes Python argument conversion. Host p99 does not establish worst-case timing on an embedded target. A separate CTest executable checks the C++ kernels for calls to regular and aligned C++ allocation operators during initialization and 2,000 processing cycles.

The simulator supplies calibrated depth, receiver samples and USBL timestamps. The native API also exposes a hydrostatic pressure-depth conversion, 1500 m/s two-way ranging and an optional AHRS attitude update. The filter uses the same six-state predict/update equations and covariance gates as the baseline. Pressure and sound-speed assumptions follow [NOAA pressure basics](https://oceanservice.noaa.gov/facts/pressure.html) and [NOAA ocean sound basics](https://oceanservice.noaa.gov/facts/sound.html).

Verification includes the emergency latch under a simulated leak, depth and battery thresholds, invalid input, release from emergency state, docking interlocks, diagnostic CRC, and corroboration with missing evidence. The vehicle simulates ascent with its existing VBE model and exposes a ballast-release flag in telemetry. Incident results are synthetic mechanical or environmental failure, possible marine contact, and inconclusive. Python still owns the SITL dynamics, modem timing and sensor models. See [build and run instructions](../subsea_core_cpp/README.md).
