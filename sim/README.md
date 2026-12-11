# Subsea inspection SITL

Run from the repository root with Python 3.10+ and the dependencies in `requirements.txt`.

```powershell
python -m pip install -r requirements.txt
python -B -m sim.verify_subsea_sitl
python -B -m sim.sitl_runner --duration 45 --speed 0
```

The default three-vehicle fixture exercises a dock capture and release, a powered pipeline pass, a buoyancy-driven cable survey, and a simulated mechanical loss. Each run uses seed 7 by default. `--incident marine`, `--incident unknown`, and `--incident none` select alternate fixtures. The demo uses a nearly charged vehicle for a visible charging cycle. It advances buoyancy, propulsion, power, communication and charging in simulation seconds. `--count` accepts 1–8 vehicles. `--rating 300` selects the lighter CAD budget. Use `--jsonl` for 1 Hz snapshots on stdout and `--duration 0` for a continuous run.

## Dashboard

```powershell
npm.cmd ci --prefix sim
npm.cmd start -- --duration 45
```

Open `http://localhost:5000/` for the existing Command Center UI and `http://localhost:5000/sitl/` for 3D tracks, depth, charging, inspection alerts, and vehicle diagnostics. The loopback sidecar serves the checked-in frontend build and starts its own Python runner. Use `SITL_PYTHON` to select a different interpreter if needed. Port 5000 is the prebuilt UI’s configured server address. If that port is occupied, set `SITL_PORT` for the sidecar and use the same port in `VITE_SERVER_URL` when starting the existing frontend dev server. The detailed view works on the sidecar’s own port.

`GET /api/state` exposes the latest frame, including truth position, the independent navigation estimate, navigation uncertainty, raw inspection streams, and relayed events. Both position arrays are in north/east/down metres. Socket.IO event `sitl` carries that same state on each update. The existing UI receives compatible `snapshot` and `event` messages for its topology and event feed. Its original detection tabs expect a different contact schema. Inspection and diagnostic cards are available in the companion `/sitl/` view. A finished run stays visible until the sidecar is stopped.

To stream MAVLink, install `pymavlink` and add `--mavlink-port 14550` to the Python runner or sidecar command. The local UDP stream sends `HEARTBEAT`, `LOCAL_POSITION_NED`, and `ATTITUDE` with separate system IDs for each UUV. MAVLink support covers outbound telemetry for compatible software clients. ArduSub firmware-in-the-loop and autopilot command handling require a separate software integration.

```powershell
python -B -m sim.verify_subsea_sitl --integration
```

The integration checks exercise the repository’s Socket.IO client against the sidecar over WebSocket, the REST endpoints, and the MAVLink UDP encoder. Install the sidecar dependencies first. The MAVLink check runs when `pymavlink` is available. The Socket.IO check uses the existing frontend’s installed client.

## Model scope and validation limits

| Area | SITL model and assumptions |
| --- | --- |
| Vehicle | Fossen rigid-body and added-mass terms, separate absolute and water-relative velocities, quaternion attitude, drag, wing and fin forces, gravity, buoyancy, and rate-limited actuators. The 500 m CAD mass is 79.43 kg and the 300 m mass is 75.96 kg. The JSON supplies displacement and CG/CB but omits a measured inertia tensor. The SITL tensor uses component centers, a cylindrical shell, and an estimated spanwise wing mass distribution. Drag, added mass, lift, pump efficiency and static propulsor coefficients are engineering assumptions. |
| Environment and navigation | Synthetic depth-varying temperature, salinity, density and current. The navigator integrates gyro and specific force and fuses bottom-track DVL, a noisy calibrated pressure-depth reading, and delayed two-leg USBL fixes from the surveyed seabed node. Independent truth and estimate are available for error analysis. |
| Network and dock | Shared scheduled acoustic channel with a 1500 m/s direct-path delay, finite bitrate and payload size, spreading, frequency-dependent absorption and seeded fading/error loss. Scheduled airtime includes a propagation guard. Acoustic positions are sampled at enqueue. Short-range offload models optical visibility, inductive fallback, capture geometry and coupling efficiency. The seeded dock fixture starts within the modeled capture envelope. |
| Inspection | A synthetic flat seabed with a cable and pipe. Uncalibrated dual-sided sonar returns, signed transverse magnetic anomaly and body-frame laser line points exercise visibility and defect candidates. Backscatter raises a possible leak indicator. The alerts require interpretation even in simulation. |
| Loss diagnostics | Synthetic mechanical and marine-contact fixtures produce a last-gasp IMU and supply summary plus an independently sampled passive acoustic transient at each witness. The seabed relay requires two agreeing witnesses and consistent last-gasp evidence for corroboration, with inconclusive and unreachable outcomes for missing or conflicting evidence. Spectral bands are fixture parameters, so corroboration describes agreement within the simulation. |

The reference equations and telemetry message definitions are documented by [Fossen’s Marine Craft Model](https://www.fossen.biz/html/marineCraftModel.html), [NOAA’s ocean acoustics overview](https://oceanservice.noaa.gov/facts/sound.html), and the [MAVLink common message set](https://mavlink.io/en/messages/common.html).
