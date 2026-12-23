"""Extra experiments (Figure 4.2, Table 4.9 and the reproducibility check):
  verify   re-evaluate the saved 19-class hybrid on the test set (reproducibility check)
  binary   ROC and precision-recall curves for the binary task (promised in CP1 Section 3.5)
  deploy   matched single-record latency and size for every model, plus TFLite for the CNN-only variant

Usage: python src/extra_experiments.py verify|binary|deploy
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from evaluate import load, load_baseline, score

OUT = config.RESULTS_DIR / "extra"
OUT.mkdir(parents=True, exist_ok=True)


def keras_model(tag, task):
    import tensorflow as tf
    return tf.keras.models.load_model(config.find_model(f"{tag}_{task}class.keras"))


def verify():
    d, enc = load()
    m = keras_model("hybrid-weights", "19")
    p = m.predict(d["X_test"][..., None], batch_size=4096, verbose=0).argmax(1)
    s = score(d["y19_test"].astype(int), p)
    print(json.dumps(s, indent=1))
    (OUT / "verify_hybrid19.json").write_text(json.dumps(s, indent=1))


def binary():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (average_precision_score, precision_recall_curve,
                                 roc_auc_score, roc_curve)
    d, enc = load()
    names = list(enc["2"].classes_)
    atk = names.index("Attack")
    X_tr, y_tr = d["X_train"], d["y2_train"].astype(int)
    X_te, y_te = d["X_test"], d["y2_test"].astype(int)
    pos = (y_te == atk).astype(int)
    scores = {}
    scores["Hybrid CNN-BiLSTM"] = keras_model("hybrid-weights", "2").predict(
        X_te[..., None], batch_size=4096, verbose=0)[:, atk]
    for lab, f in (("XGBoost", "XGB"), ("MLP", "MLP"), ("Logistic regression", "LR")):
        scores[lab] = load_baseline(f, "2").predict_proba(X_te)[:, atk]
    rf = RandomForestClassifier(**config.BASELINES["RF"]).fit(X_tr, y_tr)   # CP1 baseline, same settings
    scores["Random forest"] = rf.predict_proba(X_te)[:, atk]

    colours = {"Hybrid CNN-BiLSTM": "#d62728", "Random forest": "#1f77b4", "MLP": "#2ca02c",
               "XGBoost": "#ff7f0e", "Logistic regression": "#7f7f7f"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    res = {}
    for lab, s in scores.items():
        fpr, tpr, _ = roc_curve(pos, s)
        pr, rc, _ = precision_recall_curve(pos, s)
        auc, ap = roc_auc_score(pos, s), average_precision_score(pos, s)
        # PR for the minority class (Benign): shows false alarms that the Attack-positive PR hides
        ap_b = average_precision_score(1 - pos, 1 - s)
        res[lab] = {"roc_auc": auc, "ap_attack": ap, "ap_benign": ap_b}
        ax[0].plot(fpr, tpr, color=colours[lab], lw=2.2, label=f"{lab} (AUC = {auc:.5f})")
        pb, rb, _ = precision_recall_curve(1 - pos, 1 - s)
        ax[1].plot(rb, pb, color=colours[lab], lw=2.2, label=f"{lab} (AP = {ap_b:.5f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate (Attack)",
              title="ROC curve, binary task (test split)", xlim=(0, 0.1), ylim=(0.9, 1.0005))
    ax[1].set(xlabel="Recall (Benign)", ylabel="Precision (Benign)",
              title="Precision-recall curve, Benign (minority) class", xlim=(0.5, 1.0), ylim=(0.5, 1.005))
    for a in ax:
        a.grid(alpha=.3); a.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "fig_roc_pr_binary.png", dpi=200)
    (OUT / "binary_roc_pr.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("test positives (attack):", int(pos.sum()), "benign:", int((1 - pos).sum()))


def deploy():
    import tensorflow as tf
    from sklearn.ensemble import RandomForestClassifier
    d, enc = load()
    X_te, y_te = d["X_test"], d["y19_test"].astype(int)
    rng = np.random.default_rng(config.SEED)
    idx = np.concatenate([rng.permutation(np.flatnonzero(y_te == c))[:2000] for c in np.unique(y_te)])
    res = {}

    def tfl_bench(tag):
        model = keras_model(tag, "19")
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        tfl = conv.convert()
        it = tf.lite.Interpreter(model_content=tfl, num_threads=1); it.allocate_tensors()
        i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
        preds = np.empty(len(idx), dtype=int)
        for j, i in enumerate(idx):
            it.set_tensor(i_in, X_te[i:i + 1, :, None]); it.invoke(); preds[j] = it.get_tensor(i_out).argmax()
        kp = model.predict(X_te[idx, :, None], batch_size=4096, verbose=0).argmax(1)
        blocks = []
        for _ in range(2 if config.QUICK else 9):   # best of 9 blocks of 1000 records: robust to background load
            t0 = time.perf_counter()
            for i in range(1000):
                it.set_tensor(i_in, X_te[i:i + 1, :, None]); it.invoke(); it.get_tensor(i_out)
            blocks.append((time.perf_counter() - t0) / 1000 * 1e6)
        us = min(blocks)
        res[f"{tag}-tflite"] = {"size_kb": len(tfl) / 1024, "single_record_us": us,
                                "agreement_with_keras": float((preds == kp).mean()),
                                "f1_macro_subset": score(y_te[idx], preds)["f1_macro"],
                                "keras_f1_macro_subset": score(y_te[idx], kp)["f1_macro"]}
        print(tag, res[f"{tag}-tflite"])

    for tag in ("hybrid-weights", "cnn_only-weights"):
        tfl_bench(tag)

    def sk_bench(name, model):
        if hasattr(model, "n_jobs"):
            model.set_params(n_jobs=1)
        model.predict(X_te[:1])
        n = 20 if config.QUICK else 200
        blocks = []
        for _ in range(1 if config.QUICK else 5):   # slower models: best of 5 blocks of 200 records
            t0 = time.perf_counter()
            for i in range(n):
                model.predict(X_te[i:i + 1])
            blocks.append((time.perf_counter() - t0) / n * 1e6)
        us = min(blocks)
        res.setdefault(name, {})["single_record_us"] = us
        print(name, res[name])

    for lab, f in (("MLP", "MLP"), ("XGBoost", "XGB"), ("Logistic regression", "LR")):
        m = load_baseline(f, "19")
        sk_bench(lab, m)
        res[lab]["size_kb_saved_file"] = config.find_model(f"{f}_19class." + ("ubj" if f == "XGB" else "joblib")).stat().st_size / 1024
    rf = RandomForestClassifier(**config.BASELINES["RF"]).fit(d["X_train"], d["y19_train"])
    p = rf.predict(X_te)
    res["Random forest"] = {"f1_macro_full_test": score(y_te, p)["f1_macro"], "accuracy": score(y_te, p)["accuracy"]}
    sk_bench("Random forest", rf)
    (OUT / "deploy_matched.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"verify": verify, "binary": binary, "deploy": deploy}[sys.argv[1]]()
