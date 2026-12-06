# Deployment Guide

## 0. Environment
```
pip install -r requirements.txt
python3 core/tests/test_core.py            # 20 tests, all layers
python3 -m uwmesh.scenario                 # run from core/: end-to-end sim + writes data/scenario_events.jsonl
```
## 1. Firmware (needs Rust toolchain; not compiled in the authoring sandbox)
```
cd firmware && cargo test && cargo run      # host simulation; cross-compile for the target MCU afterwards
```
Inject the node key from the master secret into secure storage; persist `counter` to NVM (nonce must never repeat).
## 2. Gateway buoy (needs Go >= 1.20)
```
cd gateway-buoy && go test ./...
MESH_MASTER_KEY_HEX=<64 hex> GATEWAY_LAT=.. GATEWAY_LON=.. COMMAND_CENTER_URL=http://host:5000/api/alerts go run .
```
## 3. Command center
```
cd command-center/backend  && npm install && REPLAY=1 npm start      # REPLAY=1 for demo; omit for live, set API_TOKEN
cd command-center/frontend && npm install && npm run dev             # http://localhost:5173
```
## 4. Retrain model
`python3 edge-ai/train_model.py` then regenerate `core/data/kat.json` and the Rust/Go test vectors.

## 5. Mode B mission simulation + dashboard
```
python3 core/tests/test_mode_b.py                 # 15 tests
cd core && python3 -m uwmesh.mission_sim          # writes reports/mission_dashboard.html + core/data/mission_results.json
```
Open `reports/mission_dashboard.html` in a browser. The command-center "Mission Parameters" tab reads the same JSON via `/api/mission`.

## 6. Round 3 commands
```
python3 core/tools/gen_vectors.py            # regenerate Rust/Go known-answer vectors after changing model / DSP / crypto
python3 core/tests/test_dsp_cad.py           # DSP f32-mirror parity + CAD checks (10 tests)
python3 cad/generate_cad.py                  # rebuild STL/OBJ/SCAD + mass budget in cad/out/
cd firmware && cargo test                    # includes dsp::kat_tests (Rust DSP vs Python) and swarm::kat_tests
```
