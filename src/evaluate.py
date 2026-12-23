"""Phase 5: shared evaluation. Macro-averaged metrics are the headline
numbers because CICIoMT2024 is heavily imbalanced; accuracy alone lets the
large flood classes hide failures on rare attacks."""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def load():
    d = np.load(config.DATA_PROCESSED / "dataset.npz")
    enc = joblib.load(config.DATA_PROCESSED / "encoders.joblib")
    return d, enc


def load_baseline(name: str, task: str):
    """Load a trained baseline. XGBoost uses its own portable .ubj format, because a
    pickled XGBoost model from Linux cannot be opened on Windows."""
    if name == "XGB":
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(config.find_model(f"XGB_{task}class.ubj"))
        return model
    return joblib.load(config.find_model(f"{name}_{task}class.joblib"))


def score(y_true, y_pred) -> dict:
    kw = dict(average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, **kw),
        "recall_macro": recall_score(y_true, y_pred, **kw),
        "f1_macro": f1_score(y_true, y_pred, **kw),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def record(name: str, task: str, y_true, y_pred, class_names, extra=None) -> dict:
    res = {"model": name, "task": int(task), **score(y_true, y_pred), **(extra or {})}
    res = {k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
           for k, v in res.items()}
    stem = f"{name}_{task}class"
    out = config.RESULTS_DIR / "runs"
    out.mkdir(parents=True, exist_ok=True)
    rep = classification_report(y_true, y_pred, labels=range(len(class_names)),
                                target_names=class_names, zero_division=0,
                                output_dict=True)
    (out / f"{stem}_report.json").write_text(json.dumps(rep, indent=1))
    np.save(out / f"{stem}_confusion.npy",
            confusion_matrix(y_true, y_pred, labels=range(len(class_names))))
    (out / f"{stem}_summary.json").write_text(json.dumps(res, indent=1))
    print(f"  {name:22s} {task:>2}-class  acc={res['accuracy']:.4f}  "
          f"macroF1={res['f1_macro']:.4f}")
    return res


def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0
