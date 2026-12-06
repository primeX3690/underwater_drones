# edge-ai/train_model.py - trains the node classifier with the numpy reference in core/uwmesh/edge_ai.py.
# No torch needed. Output: core/data/edge_sonar_model.json + firmware/src/ai_inference/model_weights.rs
# (weights compiled into the firmware as consts; no ONNX runtime on the microcontroller).
#
# Old bugs fixed: (1) export_to_onnx.py exported a freshly initialised, UNTRAINED network;
# (2) the synthetic classes were trivially separable, so training "accuracy" meant nothing.
import os, sys, json
import numpy as np
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "core"))
from uwmesh import edge_ai as ai

if __name__ == "__main__":
    Xtr, ytr = ai.make_dataset(500, seed=1)
    Xte, yte, ste = ai.make_dataset(150, seed=2, return_snr=True)
    m = ai.MLP(); m.fit(Xtr, ytr, epochs=250)
    pred = m.predict_proba(Xte).argmax(1)
    print(f"held-out accuracy {np.mean(pred == yte):.3f} (synthetic data - a regression baseline, not a field claim)")
    for lo, hi, a in ai.accuracy_by_snr(m, Xte, yte, ste):
        print(f"  signal SNR [{lo:+d},{hi:+d}) dB: {a:.2f}")
    json.dump(m.to_json(), open(os.path.join(ROOT, "core", "data", "edge_sonar_model.json"), "w"))
    ai.export_rust_consts(m, os.path.join(ROOT, "firmware", "src", "ai_inference", "model_weights.rs"))
    print("exported model JSON + Rust consts (re-run `python3 core/tests/test_core.py` and regenerate KAT after retraining)")
