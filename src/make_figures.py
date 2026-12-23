"""Build every results figure and the summary table for the report.

Reads the results in rerun/ if there are any, otherwise the reported results in
results/. Writes PNGs and a consolidated summary.csv to rerun/.

Usage:  python src/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

# Validated categorical palette (light mode), fixed order; text never in series colour.
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
CAT_COLOR = {"Benign": PAL[0], "DDoS": PAL[1], "DoS": PAL[2], "Recon": PAL[3],
             "MQTT": PAL[4], "Spoofing": PAL[6]}
MODEL_LABEL = {"LR": "Logistic Regression", "RF": "Random Forest", "XGB": "XGBoost",
               "MLP": "MLP", "hybrid-weights": "Proposed 1D-CNN + BiLSTM"}
MODEL_ORDER = ["LR", "RF", "XGB", "MLP", "hybrid-weights"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": SURF, "savefig.dpi": 220,
})
RESULTS = config.results_to_read()
RUNS = RESULTS / "runs"
FIG = config.FIGURES_DIR


def runs() -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in RUNS.glob("*_summary.json")]
    return pd.DataFrame(rows)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


def class_distribution():
    p = RESULTS / "data_summary.json"
    if not p.exists():
        p = config.REPORT_RESULTS / "data_summary.json"
    s = json.loads(p.read_text())
    raw = pd.Series(s["raw_train_rows_per_class"]).sort_values()
    cats = [config.CLASS_MAP_19_TO_6[k] for k in raw.index]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.barh(raw.index, raw.values, color=[CAT_COLOR[c] for c in cats],
            height=0.72, edgecolor=SURF, linewidth=1.5)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Records in official training split (log scale)")
    for y, v in enumerate(raw.values):
        ax.text(v * 1.08, y, f"{v:,}", va="center", fontsize=8, color=INK2)
    ax.set_xlim(right=raw.max() * 8)
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CAT_COLOR[c]) for c in CAT_COLOR]
    ax.legend(handles, CAT_COLOR.keys(), loc="lower right", title="Category")
    ax.set_title("CICIoMT2024 class distribution (19 classes)", loc="left")
    save(fig, "fig_class_distribution")


def model_comparison(df):
    base = df[df.model.isin(MODEL_ORDER)]
    if base.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    tasks = [2, 6, 19]
    w = 0.16
    for ax, metric, title in zip(axes, ["accuracy", "f1_macro"],
                                 ["Accuracy", "Macro F1-score"]):
        for i, m in enumerate([m for m in MODEL_ORDER if m in set(base.model)]):
            vals = [base[(base.model == m) & (base.task == t)][metric].mean() for t in tasks]
            xs = np.arange(len(tasks)) + (i - 2) * w
            ax.bar(xs, vals, width=w - 0.02, color=PAL[i], label=MODEL_LABEL[m])
            if m == "hybrid-weights":
                for x, v in zip(xs, vals):
                    ax.text(x, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(len(tasks)), [f"{t}-class" for t in tasks])
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1.08)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Score on official test split")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8.5,
               bbox_to_anchor=(0.5, -0.06))
    save(fig, "fig_model_comparison")


def confusion(tag="hybrid-weights", task=19):
    p = RUNS / f"{tag}_{task}class_confusion.npy"
    if not p.exists():
        return
    rep = json.loads((RUNS / f"{tag}_{task}class_report.json").read_text())
    names = [k for k in rep if k not in ("accuracy", "macro avg", "weighted avg")]
    cm = np.load(p).astype(float)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            if cmn[i, j] >= 0.01:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if cmn[i, j] > 0.55 else INK)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.colorbar(im, ax=ax, fraction=0.04, label="Share of true class (row-normalised)")
    ax.set_title(f"Normalised confusion matrix: proposed model, {task}-class", loc="left")
    save(fig, f"fig_confusion_{task}")


def per_class_f1(df, task=19):
    rep = RUNS / f"hybrid-weights_{task}class_report.json"
    if not rep.exists():
        return
    base = df[(df.task == task) & df.model.isin(["LR", "RF", "XGB", "MLP"])]
    if base.empty:
        return
    best = base.sort_values("f1_macro").iloc[-1].model
    a = json.loads(rep.read_text())
    b = json.loads((RUNS / f"{best}_{task}class_report.json").read_text())
    names = [k for k in a if k not in ("accuracy", "macro avg", "weighted avg")]
    fa = np.array([a[n]["f1-score"] for n in names])
    fb = np.array([b[n]["f1-score"] for n in names])
    order = np.argsort(fa)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    y = np.arange(len(names))
    ax.barh(y + 0.19, fa[order], 0.36, color=PAL[0], label=MODEL_LABEL["hybrid-weights"])
    ax.barh(y - 0.19, fb[order], 0.36, color=PAL[1], label=f"Best baseline ({MODEL_LABEL[best]})")
    ax.set_yticks(y, [names[i] for i in order], fontsize=8.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-score on official test split")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title(f"Per-class F1-score, {task}-class task", loc="left")
    save(fig, f"fig_per_class_f1_{task}")


def training_curves(tag="hybrid-weights", task=19):
    p = RUNS / f"{tag}_{task}class_history.json"
    if not p.exists():
        return
    h = json.loads(p.read_text())
    ep = np.arange(1, len(h["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, title in zip(axes, ["loss", "accuracy"], ["Loss", "Accuracy"]):
        ax.plot(ep, h[key], color=PAL[0], lw=2, marker="o", ms=4, label="Training")
        ax.plot(ep, h[f"val_{key}"], color=PAL[1], lw=2, marker="o", ms=4, label="Validation")
        ax.set_xlabel("Epoch")
        ax.set_title(title, loc="left")
    axes[1].legend(loc="lower right")
    save(fig, f"fig_training_curves_{task}")


ABLATION = [("hybrid-weights", "Proposed: 1D-CNN + BiLSTM\n(class weights)"),
            ("cnn_lstm-weights", "1D-CNN + LSTM\n(no bidirectionality)"),
            ("cnn_only-weights", "1D-CNN only\n(no recurrent layer)"),
            ("bilstm_only-weights", "BiLSTM only\n(no CNN front-end)"),
            ("hybrid-none", "Proposed, no imbalance\nhandling"),
            ("hybrid-smote", "Proposed with SMOTE\n(instead of weights)"),
            ("hybrid-weights-minmax", "Proposed with Min–Max\n(instead of quantile scaling)")]


def ablation(df, task=19):
    sub = df[df.task == task].set_index("model")
    rows = [(lab, sub.loc[t, "f1_macro"], sub.loc[t, "accuracy"]) for t, lab in ABLATION if t in sub.index]
    if len(rows) < 2:
        return
    labs, f1, acc = zip(*rows)
    labs = [l.replace("\n", " ") for l in labs][::-1]
    f1, acc = list(f1)[::-1], list(acc)[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(labs) + 1.3))
    y = np.arange(len(labs))
    # Dot plot: positions, not lengths, carry the value, so a zoomed axis is honest.
    ref = f1[-1]  # proposed model (listed first, plotted last)
    ax.axvline(ref, color=PAL[2], lw=1, ls=(0, (3, 3)), alpha=0.7)
    for yi, a_, b_ in zip(y, f1, acc):
        ax.plot([a_, b_], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter(acc, y, s=70, color=PAL[0], edgecolor=SURF, linewidth=1.5, zorder=3, label="Accuracy")
    ax.scatter(f1, y, s=70, color=PAL[2], edgecolor=SURF, linewidth=1.5, zorder=3, label="Macro F1-score")
    for yi, v in zip(y, f1):
        ax.text(v, yi + 0.3, f"{v:.3f}", ha="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, labs, fontsize=8.5)
    ax.set_ylim(-0.6, len(labs) - 0.3)
    lo = min(min(f1), min(acc)) - 0.02
    ax.set_xlim(lo, 1.005)
    ax.set_xlabel("Score on official test split (axis zoomed)")
    ax.grid(axis="y", visible=False)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.12))
    ax.set_title(f"Ablation study, {task}-class task", loc="left")
    save(fig, f"fig_ablation_{task}")


def deployment(df, task=19):
    keep = [m for m in ["RF", "XGB", "MLP", "hybrid-weights", "hybrid-weights-tflite"]
            if ((df.model == m) & (df.task == task)).any()]
    if len(keep) < 2:
        return
    sub = df[df.task == task].set_index("model").loc[keep]
    size = sub["model_kb"].copy()
    speed = sub["latency_us_per_record_batch"].copy()
    if "hybrid-weights-tflite" in keep:   # same measurements as Table 4.8
        size["hybrid-weights"] = sub.loc["hybrid-weights-tflite", "float32_tflite_kb"]  # weights only, no optimizer state
        speed["hybrid-weights-tflite"] = sub.loc["hybrid-weights-tflite", "latency_us_single_record"]
    lab = {**MODEL_LABEL, "hybrid-weights": "Proposed (Keras)",
           "hybrid-weights-tflite": "Proposed (TFLite int8)"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    cols = [PAL[1], PAL[2], PAL[3], PAL[0], PAL[6]][:len(keep)]
    axes[0].barh([lab[m] for m in keep], size / 1024, color=cols)
    axes[0].set_xscale("log")
    axes[0].xaxis.set_minor_locator(NullLocator())
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_xlabel("Model size on disk (MB, log scale)")
    axes[0].set_title("Footprint", loc="left")
    axes[1].barh([lab[m] for m in keep], speed, color=cols)
    axes[1].set_xlabel("Inference time per record (µs)")
    axes[1].set_title("Speed", loc="left")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    save(fig, f"fig_deployment_{task}")


LIT19 = [  # (label, reported 19-class accuracy %, protocol group)
    ("Dadkhah et al. (2024) RF", 73.30, "official"), ("Dadkhah et al. (2024) DNN", 72.90, "official"),
    ("Shaikh et al. (2025)", 77.73, "random"), ("Chethan et al. (2026)", 96.87, "unstated"),
    ("Akar et al. (2025)", 98.00, "unstated"), ("Mohammad & Abdulrahman (2026)", 98.40, "unstated"),
    ("Shambharkar & Sharma (2024)", 98.56, "unstated"), ("Makhmudov et al. (2026)", 98.60, "official"),
    ("Winanto et al. (2026)", 98.76, "random"), ("Benahmed et al. (2025)", 98.81, "official")]


def literature(df, task=19):
    r = df[(df.model == "hybrid-weights") & (df.task == task)]
    if r.empty:
        return
    rows = LIT19 + [("This project", 100 * float(r.accuracy.iloc[0]), "ours")]
    rows.sort(key=lambda x: x[1])
    col = {"official": PAL[0], "random": "#a9a8a3", "unstated": "#d3d2cd", "ours": PAL[1]}
    name = {"official": "Official train/test split", "random": "Random split",
            "unstated": "Split not stated", "ours": "This project (official split)"}
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.barh([x[0] for x in rows], [x[1] for x in rows], color=[col[x[2]] for x in rows], height=0.66)
    for i, (_, v, g) in enumerate(rows):
        ax.text(v + 0.4, i, f"{v:.2f}", va="center", fontsize=8.5, color=INK if g == "ours" else INK2,
                fontweight="bold" if g == "ours" else "normal")
    ax.set_xlim(60, 103)
    ax.set_xlabel("Reported 19-class accuracy (%)")
    ax.grid(axis="y", visible=False)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == "This project":
            lbl.set_fontweight("bold"); lbl.set_color(INK)
    h = [plt.Rectangle((0, 0), 1, 1, color=col[k]) for k in col]
    fig.legend(h, [name[k] for k in col], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=8.5)
    ax.set_title("19-class accuracy on CICIoMT2024: previous studies vs this project", loc="left")
    save(fig, f"fig_literature_{task}")


def summary_table(df):
    cols = ["model", "task", "accuracy", "precision_macro", "recall_macro", "f1_macro",
            "f1_weighted", "train_seconds", "latency_us_per_record_batch",
            "latency_us_single_record", "model_kb", "params", "epochs_run", "eval_records"]
    df = df.copy()
    test_rows = json.loads((config.REPORT_RESULTS / "data_summary.json").read_text())["test_rows"]
    if "eval_records" not in df:
        df["eval_records"] = np.nan
    # the TFLite row is scored on a balanced subset, so it is not comparable with the full-test rows
    df["eval_records"] = df["eval_records"].fillna(test_rows).astype(int)
    out = df[[c for c in cols if c in df.columns]].sort_values(["task", "model"])
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.RESULTS_DIR / "summary.csv", index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    df = runs()
    class_distribution()
    if df.empty:
        return
    model_comparison(df)
    for t in (19, 6):
        confusion(task=t)
    per_class_f1(df)
    training_curves()
    ablation(df)
    deployment(df)
    literature(df)
    summary_table(df)


if __name__ == "__main__":
    main()
