"""Phase 4a: classical baselines (LR, RF, XGBoost, MLP) on 2/6/19 classes.

LR, RF and a neural network mirror the baselines published with
CICIoMT2024, so improvements are attributable to the model rather than to
preprocessing. XGBoost is added as the strongest modern tabular learner.

Usage:  python src/train_baselines.py [--tasks 2 6 19] [--models RF XGB]
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from evaluate import load, record, timed

BUILDERS = {
    "LR": lambda: LogisticRegression(**config.BASELINES["LR"]),
    "RF": lambda: RandomForestClassifier(**config.BASELINES["RF"]),
    "XGB": lambda: XGBClassifier(**config.BASELINES["XGB"]),
    "MLP": lambda: MLPClassifier(**config.BASELINES["MLP"]),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["2", "6", "19"])
    ap.add_argument("--models", nargs="+", default=list(BUILDERS))
    ap.add_argument("--scaling", choices=["quantile", "minmax"], default="quantile",
                    help="minmax = the scaling proposed in CP1 (report Section 3.2.1)")
    args = ap.parse_args()

    d, enc = load()
    X_tr, X_te = d["X_train"], d["X_test"]
    suffix = ""
    if args.scaling == "minmax":
        mm = np.load(config.DATA_PROCESSED / "dataset_minmax.npz")
        X_tr, X_te, suffix = mm["X_train"], mm["X_test"], "-minmax"
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        y_tr, y_te = d[f"y{task}_train"], d[f"y{task}_test"]
        names = list(enc[task].classes_)
        for m in args.models:
            model = BUILDERS[m]()
            fit_kw = {}
            if m == "XGB":   # balance classes through sample weights
                fit_kw["sample_weight"] = compute_sample_weight("balanced", y_tr)
            _, t_fit = timed(lambda: model.fit(X_tr, y_tr, **fit_kw))
            pred, t_inf = timed(model.predict, X_te)
            if m == "XGB":   # portable format: opens on Windows, macOS and Linux
                path = config.MODELS_DIR / f"{m}{suffix}_{task}class.ubj"
                model.save_model(path)
            else:
                path = config.MODELS_DIR / f"{m}{suffix}_{task}class.joblib"
                joblib.dump(model, path)
            record(m + suffix, task, y_te, np.asarray(pred).astype(int), names, {
                "train_seconds": t_fit,
                "latency_us_per_record_batch": t_inf / len(X_te) * 1e6,
                "model_kb": path.stat().st_size / 1024,
            })


if __name__ == "__main__":
    main()
