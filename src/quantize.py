"""Phase 6: TensorFlow Lite post-training quantisation + benchmark (Gap 4).

Converts a trained Keras model to TFLite with dynamic-range quantisation
and compares size, single-record latency and accuracy against the original.

Usage:  python src/quantize.py --tag hybrid-weights --task 19
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from evaluate import load, record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="hybrid-weights")
    ap.add_argument("--task", default="19")
    args = ap.parse_args()

    kpath = config.find_model(f"{args.tag}_{args.task}class.keras")
    model = tf.keras.models.load_model(kpath)
    d, enc = load()
    X_te, y_te = d["X_test"], d[f"y{args.task}_test"].astype(int)
    names = list(enc[args.task].classes_)

    # The LSTMs are unrolled (models.py), so the network converts to plain
    # built-in TFLite ops. We convert twice: float32 (reference size) and
    # dynamic-range int8 quantised (the deployable model).
    float_tfl = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    tfl = conv.convert()
    tpath = config.MODELS_DIR / f"{args.tag}_{args.task}class.tflite"
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tpath.write_bytes(tfl)

    # Accuracy of the quantised model on a stratified evaluation subset
    # (the interpreter runs one record at a time, as a gateway would).
    rng = np.random.default_rng(config.SEED)
    idx = np.concatenate([rng.permutation(np.flatnonzero(y_te == c))[:2000]
                          for c in np.unique(y_te)])
    interp = tf.lite.Interpreter(model_content=tfl, num_threads=1)
    interp.allocate_tensors()
    i_in = interp.get_input_details()[0]["index"]
    i_out = interp.get_output_details()[0]["index"]
    preds = np.empty(len(idx), dtype=int)
    t0 = time.perf_counter()
    for j, i in enumerate(idx):
        interp.set_tensor(i_in, X_te[i:i + 1, :, None])
        interp.invoke()
        preds[j] = interp.get_tensor(i_out).argmax()
    batch_s = time.perf_counter() - t0
    keras_preds = model.predict(X_te[idx, :, None], batch_size=4096, verbose=0).argmax(1)
    (config.RESULTS_DIR / "runs").mkdir(parents=True, exist_ok=True)
    np.save(config.RESULTS_DIR / "runs" / f"{args.tag}_{args.task}class_tflite_eval_idx.npy", idx)

    single = tf.lite.Interpreter(model_content=tfl, num_threads=1)
    single.allocate_tensors()
    s_in = single.get_input_details()[0]["index"]
    t0 = time.perf_counter()
    for i in range(500):
        single.set_tensor(s_in, X_te[i:i + 1, :, None])
        single.invoke()
    single_us = (time.perf_counter() - t0) / 500 * 1e6

    from evaluate import score
    res = record(f"{args.tag}-tflite", args.task, y_te[idx], preds, names, {
        "eval_records": int(len(idx)),
        "keras_same_subset": {k: round(float(v), 6) for k, v in score(y_te[idx], keras_preds).items()},
        "agreement_with_keras": float((preds == keras_preds).mean()),
        "latency_us_per_record_batch": batch_s / len(idx) * 1e6,
        "latency_us_single_record": single_us,
        "model_kb": tpath.stat().st_size / 1024,
        "float32_tflite_kb": len(float_tfl) / 1024,
        "keras_file_kb_incl_optimizer": kpath.stat().st_size / 1024,
    })
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
