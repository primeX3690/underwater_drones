# Native subsea SITL kernels

The optional C++17 module accelerates navigation, synthetic acoustic diagnostics, and vehicle-safety decisions in the existing inspection SITL. The headless entry point calls the original runner and reuses its CAD data, physics, sensor models, and acoustic scheduling. It accepts the same scenario and telemetry options and adds `kernel_backend` to the snapshots. See the [Python SITL guide](../sim/README.md) for scene and telemetry details.

## Build and run

From the repository root with Python 3.10+, a C++17 compiler, CMake 3.18+, and Ninja available:

```powershell
python -m pip install -r requirements.txt "pybind11>=3.0.1"
cmake -S subsea_core_cpp -B subsea_core_cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build subsea_core_cpp/build
cmake --install subsea_core_cpp/build --prefix .
python -B -m subsea_core_cpp.sitl --duration 32 --speed 0
```

The entry point uses `--backend auto` by default. It loads the extension when it is installed for the active interpreter and uses the Python implementation when it is absent. Use `--backend native` to require the compiled module or `--backend python` to force the fallback. Binary loader or ABI errors surface during import. Add `--jsonl` to emit one snapshot per simulated second and check `kernel_backend` in the output.

Run `npm.cmd start` from the repository root for the existing dashboard and Python reference runner. See the [project quick start](../README.md#run-the-integrated-inspection-sitl) for both launch paths.

## Verification

```powershell
ctest --test-dir subsea_core_cpp/build --output-on-failure -V
python -B tests/test_subsea_cpp_equiv.py --require-native --ctest-dir subsea_core_cpp/build --report docs/SUBSEA_CPP_REPORT.md
```

The Windows Release build passed eight parity and integration checks and the CTest allocation check. The seeded three-vehicle run matched Python within **3.24e-10** over 32 simulated seconds. The combined 1,024-sample FFT, EKF and delayed USBL update measured **0.028 ms p99** through pybind11. CTest observed **zero C++ allocation calls** during initialization and 2,000 kernel cycles. The benchmark includes Python argument conversion and measures desktop latency. See the [validation report](../docs/SUBSEA_CPP_REPORT.md).

Configure with `-DSUBSEA_BUILD_BINDINGS=OFF` for the standalone static library and CTest without Python development headers. The kernels use fixed-size state and stack scratch memory. Python object conversion and interpreter scheduling remain part of the pybind11 path.

## Interfaces

- The 20 Hz path keeps a position-velocity estimate and separate quaternion attitude. `step` accepts gyro and specific force, optional bottom-track velocity, and calibrated depth. `step_pressure` accepts absolute pressure and converts it using surface pressure, surface density, and an optional linear density gradient. Both accept an optional AHRS quaternion aligned to the start of the update. `two_way_range` subtracts transponder turnaround and uses 1500 m/s. The delayed USBL update carries the query-time position innovation forward and inflates its covariance for fix age.
- Each hydrophone produces one 1,024-sample block at 2,048 samples/s. The C++ kernel applies the baseline Hann window, FFT and spectral ratios. Fusion uses up to eight independent witness IDs, the synthetic last-gasp summary, and the baseline corroboration thresholds for possible marine contact, environmental or mechanical failure, and inconclusive evidence.
- The safety kernel latches depth margin, leak, low battery, and invalid-input conditions. The simulation uses a 90% hull-rating threshold and an 8% charge reserve. Positive-buoyancy ascent and thruster inhibition use the existing simulated vehicle dynamics. Ballast release is reported as a simulated flag. Dock capture and inductive coupling depend on range, incidence, speed, and restraint. The normalized approach outputs are advisories for the synthetic docking case.

## Diagnostic frame

The `modem_frame_hex` event field is a 32-byte payload encoded as hex for JSON. It describes a relayed synthetic diagnostic using little-endian integers and CRC-16/CCITT-FALSE over bytes 0–29.

| Offset | Field |
| --- | --- |
| 0–3 | Version 1, cause (`0` inconclusive, `1` marine contact, `2` mechanical or environmental failure), flags (bit 0 last gasp received, bit 1 corroborated), witness count |
| 4–11 | Incident ID, peak acceleration in cm/s², speed change in cm/s, supply level in permille, each as a 16-bit unsigned integer |
| 12–13 | Agreement mask over the witness slots and one reserved zero byte |
| 14–29 | Eight ascending 16-bit witness ID slots with zero padding |
| 30–31 | CRC-16 |

The frame is also emitted by the Python fallback. The existing Python channel continues to model in-water transmissions and frame arrival times.
