"""Compare the saved results and models with the numbers printed in the report.

  python check_results.py           recalculates every score; if the dataset has been prepared
                                    (src/data.py), also runs the saved models on the full test set
  python check_results.py --fast    only the first part (a few seconds)

Nothing is trained and no file is changed.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
import config

# (model, classes): (accuracy %, macro F1 %) exactly as printed in the report
REPORT = {
    ("LR", 2): (99.63, 95.87), ("LR", 6): (99.40, 88.77), ("LR", 19): (98.74, 77.63),
    ("RF", 2): (99.80, 97.78), ("RF", 6): (99.74, 91.45), ("RF", 19): (99.19, 87.31),
    ("XGB", 2): (99.87, 98.61), ("XGB", 6): (99.77, 92.06), ("XGB", 19): (99.57, 91.93),
    ("MLP", 2): (99.70, 96.54), ("MLP", 6): (99.67, 90.88), ("MLP", 19): (98.95, 83.76),
    ("hybrid-weights", 2): (99.85, 98.31), ("hybrid-weights", 6): (99.73, 91.64),
    ("hybrid-weights", 19): (99.15, 84.56),
    ("cnn_only-weights", 19): (99.22, 85.55), ("cnn_lstm-weights", 19): (99.04, 82.87),
    ("bilstm_only-weights", 19): (98.58, 78.89), ("hybrid-none", 19): (99.14, 85.70),
    ("hybrid-smote", 19): (99.06, 83.87), ("hybrid-weights-minmax", 19): (63.44, 62.08),
    ("hybrid-weights-s7", 19): (99.22, 85.23), ("hybrid-weights-s123", 19): (99.09, 83.34),
}
TOLERANCE = 0.011   # percentage points: rounding only
failed = 0


def show(model, task, acc, f1):
    global failed
    want = REPORT[(model, task)]
    ok = abs(acc - want[0]) <= TOLERANCE and abs(f1 - want[1]) <= TOLERANCE
    failed += not ok
    print(f"  {'OK  ' if ok else 'DIFF'} {model:22s} {task:>2} classes   accuracy {acc:6.2f} (report {want[0]:5.2f})"
          f"   macro F1 {f1:6.2f} (report {want[1]:5.2f})", flush=True)


def from_saved_results():
    print("1. Scores recalculated from the saved confusion matrices")
    for model, task in REPORT:
        cm = np.load(config.REPORT_RESULTS / "runs" / f"{model}_{task}class_confusion.npy").astype(float)
        hit = np.diag(cm)
        f1 = 2 * hit / np.maximum(cm.sum(0) + cm.sum(1), 1)
        show(model, task, 100 * hit.sum() / cm.sum(), 100 * f1.mean())


def from_saved_models():
    import joblib
    import tensorflow as tf
    from xgboost import XGBClassifier
    from evaluate import score
    data = np.load(config.DATA_PROCESSED / "dataset.npz")
    X = data["X_test"]
    print(f"\n2. Saved models tested again on {len(X):,} test records (this takes a while)")
    for model, task in REPORT:
        base = config.REPORT_MODELS / f"{model}_{task}class"
        y = data[f"y{task}_test"].astype(int)
        if model == "RF":
            print(f"  --   RF {task} classes: not included in the package (too large); see README Part C")
            continue
        if model == "XGB":
            m = XGBClassifier()
            m.load_model(f"{base}.ubj")
            pred = m.predict(X)
        elif model in ("LR", "MLP"):
            pred = joblib.load(f"{base}.joblib").predict(X)
        else:
            inputs = np.load(config.DATA_PROCESSED / "dataset_minmax.npz")["X_test"] if "minmax" in model else X
            net = tf.keras.models.load_model(f"{base}.keras")
            pred = net.predict(inputs[..., None], batch_size=8192, verbose=0).argmax(1)
        s = score(y, pred)
        show(model, task, 100 * s["accuracy"], 100 * s["f1_macro"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    from_saved_results()
    if not args.fast:
        if (config.DATA_PROCESSED / "dataset.npz").exists():
            from_saved_models()
        else:
            print("\n2. Skipped: the dataset has not been prepared (README Part C, Steps 1 and 2).")
    print("\nEverything matches the report." if not failed else f"\n{failed} result(s) differ from the report.")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
