# underwater-main - SwarmOS-UW

Stealth underwater acoustic mesh: slow/stationary seabed drones, passive sonar + edge AI, secure self-healing mesh,
surface gateway buoy -> satellite -> naval command centre; also guards subsea pipelines and cables.
Architecture: `docs/system_architecture.md`. Run steps: `docs/deployment_guide.md`.

## Run the integrated inspection SITL

From the repository root, use Python 3.10+ and Node.js with npm. Install the dependencies once, then start the dashboard and Python simulator together.

```powershell
python -m pip install -r requirements.txt
npm.cmd ci --prefix sim
npm.cmd start
```

Open the [Command Center](http://localhost:5000/) for live vehicle positions and the [SITL view](http://localhost:5000/sitl/) for 3D tracks, inspection alerts, charging, and vehicle diagnostics. The dashboard receives snapshots via Socket.IO and exposes the latest state at `/api/state`.

The runner reads the recommended CAD mass budget and reuses the repository's Python models. It simulates up to eight vehicles with 6-DoF hydrodynamics, variable buoyancy, rim-thruster propulsion, GPS-denied navigation, and acoustic messaging. The default scene shows a cable and pipeline survey, dock capture and charging, data offload, and a synthetic mechanical-loss incident. The marine-contact and inconclusive fixtures exercise additional diagnostic outcomes. See the [Python SITL guide](sim/README.md) for scenario options, telemetry, and optional loopback MAVLink.

### Choose a headless runner

| Run | Command from the repository root |
| --- | --- |
| Python reference SITL | `python -B -m sim.sitl_runner --duration 45 --speed 0` |
| SITL with automatic C++17 selection | `python -B -m subsea_core_cpp.sitl --duration 32 --speed 0` |

The optional C++17 kernels handle the 20 Hz navigation update, FFT-based incident diagnostics, and simulated safety and docking decisions. The native entry point uses pybind11 when built for the active Python interpreter and falls back to Python when the extension is absent. Snapshots expose the selected `kernel_backend`. The `npm.cmd start` dashboard uses the Python reference runner. See the [C++ build and run guide](subsea_core_cpp/README.md).

### Verification

```powershell
python -B -m sim.verify_subsea_sitl
```

Add `--integration` to exercise REST, WebSocket, and optional MAVLink loopback. The seeded 32-second native comparison reported a maximum telemetry difference of **3.24e-10** from Python, **0.028 ms** host p99 for FFT plus navigation and delayed USBL update, and **zero C++ allocation calls** in the native allocation check. These results describe the tested Windows build. See the [native validation report](docs/SUBSEA_CPP_REPORT.md) for the full results and the [C++ guide](subsea_core_cpp/README.md#verification) to reproduce them.

## What the simulations say (assumed source levels - replace with measured data)
* Sound speed at 1500 m: ~1492 m/s. Modem (170 dB, 10 kHz) reaches ~13 km -> ~7 s per 7 km hop, so an alert crosses a
  12-hop chain in 1-2 minutes, not "seconds".
* Passive detection (6 dB) / classification (14 dB): quiet sub 7 / 2 km, normal sub 60 / 18 km, noisy sub and merchants 100+ km.
  Coverage therefore needs dense nodes at chokepoints; blanket coverage of the whole IOR for quiet boats is very large.
* Edge AI (synthetic data): ~97% at signal SNR > -8 dB, weak below -14 dB. Needs real recordings before any field claim.
* Mesh: 30% nodes destroyed -> 98% delivery; 50% -> 76% (93% after next check-in); 60% -> 48% (79%).
* Battery (3 kWh pack): ~5.7 years with 25% listen duty; ~1.7 years if listening continuously. Active rim-thruster and buoyancy-pump hours are configurable in the energy budget and must be included for each mission.
* Pipelines: seabed nodes hear anchor drag at ~1.2 km, large leaks ~0.5 km, small leaks ~30 m - leak detection needs nodes ON the line.

## Mode B - hybrid glider swarm: what the brief got right and wrong (computed in `reports/mission_dashboard.html`)
* Endurance 45-90 d: baseline 250 Wh/kg gives ~38 d; a 350 Wh/kg pack + 1.5 W thermal assist gives ~79 d glide-only / ~66 d with 5 % inspection.
* "85 % glide + 15 % thruster" is impossible: 6 kt costs ~586 W, so 15 % duty empties the pack in ~3 days. Sprint budget is ~1.6 min/day; use 1 kt (10 W) inspection instead.
* Glide speed is ~0.64 kt for a 1.2 m wing glider, not 1.5-2 kt; 2 kt needs the thruster (~23 W). 6 kt lasts ~10 h, 8 kt ~4 h.
* 1-2 kt currents exceed glider speed: it cannot hold position (needs 4-23 W thruster); seabed Mode A nodes hold station for free.
* Dead reckoning drifts ~270 m in 12 h; cooperative range fixes from one INS leader keep it at ~12 m.
* Dead-man: ~3 s with a last-breath burst, ~4 min by heartbeat silence alone; heartbeat period trades latency vs how often an enemy can hear you.
* Comm: 4 km max link, 5 % drop at 2 km, 17 % at 3 km, 83 % at 5 km. Space drones <= 3 km. 8 drones after 2 losses still cover the fence.
* TDOA: ~140 m median at < 5 km, ~580 m at 15-30 km (line array, 20 ms timing noise).
* Cable patrol finds persistent damage in ~7 h median, but transient anchor drag only 19 % of the time: use fixed sentinel nodes at the asset for real-time.
* 55 kg dry mass vs ~77 kg displaced hull: needs ballast or more battery for neutral buoyancy.

## Round 3: Rust DSP port, Mode B firmware, CAD
* `firmware/src/dsp/` ports the hydrophone DSP (radix-2 FFT, Welch, harmonicity, DEMON ...) to Rust. `core/uwmesh/dsp_ref_f32.py` is a float32 mirror of the Rust code; it matches the float64 reference to < 2 % on every class/SNR tested, and
  `cargo test` runs the same parity check on recorded windows (`firmware/test_data/*.f32`). Window changed to 16384 samples @ 2048 Hz so a plain radix-2 FFT works; the classifier was retrained (same accuracy).
* `firmware/src/swarm/` ports Mode B node logic: 10-byte heartbeat codec with CRC8 + alive mask, deterministic patrol allocation, dead-man monitor with link-aware miss limits, acoustic link model; plus `sensors/depth_guard.rs`. Known-answer tests are generated from Python (`python3 core/tools/gen_vectors.py`).
* `cad/` parametric CAD (STL/OBJ/OpenSCAD) with component mass budget. Finding: **55 kg dry mass is impossible** - a 500 m-rated 2 m x 0.23 m CFRP glider weighs ~74 kg before trim but its pressure hull displaces only ~61 kg.
  Recommended design: hull D = 0.25 m with a 1.57 m pressure section: ~79 kg at 500 m rating (3.4 L trim foam) or ~76 kg at 300 m rating; wing reference area 0.26 m2 matches the glide model; BG ~15 mm.
* DSP memory: 16384-sample window needs ~200 KB RAM (use an STM32H7-class MCU or external RAM); compute ~10 MFLOP per window.

## Known gaps (honest list)
0. Mode B is simulation + firmware actuator logic + concept CAD; there is no pressure-rated oil-bladder/piston hardware, calibrated rim-thruster, dock hardware, CFD or FEA yet (shell uses a closed-form buckling formula). The control and acoustic coefficients require hardware calibration before deployment.
1. Rust/Go were written carefully and cross-checked with known-answer vectors; toolchain availability varies - run `cargo test` and `go test`.
2. Real acoustic modem, SATCOM, and GPS serial integration remain at the interface or stub stage.
3. Inspection SITL uses a direct-path acoustic link model with spreading and absorption. Full acoustic ray tracing and site calibration remain open.
4. Inspection SITL estimates inertia from the CAD component data. A CAD or measured inertia tensor and calibrated hydrodynamic coefficients remain open.
5. Incident diagnostics and edge AI have synthetic validation. Real recordings and sea trials remain open.
6. The optional MAVLink bridge provides outbound loopback telemetry. ArduSub firmware-in-the-loop remains unverified.
7. Master-key provisioning and rotation, gateway signature measurements, and pressure-rated hardware validation remain open.
