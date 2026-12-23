"""Methodology diagrams for Chapter 3: system architecture, preprocessing
pipeline and the hybrid 1D-CNN + BiLSTM model.

Usage:  python src/make_method_figures.py [--features 44]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

INK, INK2, LINE = "#0b0b0b", "#52514e", "#8a8984"
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
TINT = {BLUE: "#e7f0fb", ORANGE: "#fdeee7", AQUA: "#e4f6ef", YELLOW: "#fdf3dc", VIOLET: "#ecebfa"}


def box(ax, x, y, w, h, title, body="", color=BLUE, title_size=10, body_size=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=TINT[color], ec=color, lw=1.6))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.08), w, 0.08, boxstyle="square,pad=0",
                                fc=color, ec=color, lw=0))
    ty = y + h - 0.32 if body else y + h / 2
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=title_size,
            fontweight="bold", color=INK)
    if body:
        ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha="center", va="center",
                fontsize=body_size, color=INK2, linespacing=1.35)


def arrow(ax, p, q, color=LINE, lw=1.6, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color, lw=lw))


def architecture():
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.2); ax.axis("off")
    # stage labels
    stages = [("1  Data source", 0.2), ("2  Preprocessing", 2.55), ("3  Detection engine", 4.9),
              ("4  Evaluation", 7.55), ("5  Deployment", 9.85)]
    for t, x in stages:
        ax.text(x, 5.95, t, fontsize=10.5, fontweight="bold", color=INK2)
    box(ax, 0.2, 3.3, 2.0, 2.3, "CICIoMT2024", "40 IoMT devices\nWi-Fi + MQTT\n18 attacks + benign\nofficial train / test\nsplits (CSV)", BLUE)
    box(ax, 0.2, 0.6, 2.0, 2.2, "Hospital network\n(future)", "gateway mirror port\nflow-feature\nextractor", BLUE, title_size=9.5)
    box(ax, 2.55, 0.6, 2.0, 5.0, "Pipeline",
        "label from file name\n\nstratified sampling\n(train only)\n\nclean: inf → NaN,\nmedian impute,\nzero-variance &\nduplicate removal\n\n85 / 15 train–val\nsplit (stratified)\n\nquantile scaling\n(fit on train)\n\nreshape → (F, 1)", AQUA)
    box(ax, 4.9, 3.1, 2.3, 2.5, "Hybrid 1D-CNN\n+ BiLSTM", "Conv1D ×2 → BiLSTM\n→ Dense → Softmax\nclass-weighted loss", ORANGE)
    box(ax, 4.9, 0.6, 2.3, 2.1, "Baselines", "Logistic Regression\nRandom Forest\nXGBoost · MLP", ORANGE)
    box(ax, 7.55, 0.6, 1.95, 5.0, "Official test split",
        "2-, 6-, 19-class\n\naccuracy\nmacro P / R / F1\nweighted F1\nconfusion matrix\n\nablation study\n(6 variants)\n\n3 random seeds\n\ncomparison with\npublished work", YELLOW)
    box(ax, 9.85, 3.1, 2.0, 2.5, "TFLite int8", "post-training\nquantisation\nsize + latency\nbenchmark", VIOLET)
    box(ax, 9.85, 0.6, 2.0, 2.1, "Dashboard", "Streamlit replay\nlive alerts with\nseverity &\nconfidence", VIOLET)
    arrow(ax, (2.2, 4.45), (2.55, 4.45))
    arrow(ax, (2.2, 1.7), (2.55, 1.7), style="-|>")
    arrow(ax, (4.55, 4.35), (4.9, 4.35)); arrow(ax, (4.55, 1.65), (4.9, 1.65))
    arrow(ax, (7.2, 4.35), (7.55, 4.35)); arrow(ax, (7.2, 1.65), (7.55, 1.65))
    arrow(ax, (9.5, 4.35), (9.85, 4.35))
    arrow(ax, (10.85, 3.1), (10.85, 2.7))
    ax.plot([1.2, 1.2], [2.8, 3.3], ls=(0, (3, 3)), color=LINE, lw=1.2)
    save(fig, "fig_architecture")


def preprocessing(n_feat):
    fig, ax = plt.subplots(figsize=(12, 2.9))
    ax.set_xlim(0, 12); ax.set_ylim(0, 2.9); ax.axis("off")
    steps = [("Raw CSV files", "train: 51 files\ntest: 21 files", BLUE),
             ("Label", "file name →\n19 → 6 → 2\nclasses", AQUA),
             ("Sample", f"≤ {config.TRAIN_CAP_PER_CLASS:,} / class\n(train only;\ntest kept whole)", AQUA),
             ("Clean", "inf → NaN\nmedian impute\ndrop constant\n& duplicates", AQUA),
             ("Split", "train 85 %\nvalidation 15 %\n(stratified)", AQUA),
             ("Scale", "Quantile [0, 1]\nfit on train,\nclip test", AQUA),
             ("Reshape", f"({n_feat}, 1)\nsequence\nfor Conv1D", ORANGE)]
    w, gap = 1.45, 0.24
    for i, (t, b, c) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        box(ax, x, 0.35, w, 2.2, t, b, c, title_size=10, body_size=8)
        if i:
            arrow(ax, (x - gap, 1.45), (x, 1.45))
    save(fig, "fig_preprocessing")


def model(n_feat, n_cls=19):
    p1, p2 = n_feat // 2, n_feat // 4
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")
    layers = [
        ("Input", f"({n_feat}, 1)\nscaled flow\nfeatures", BLUE, 2.2),
        ("Conv1D", "64 filters, k = 3\nReLU\n+ BatchNorm", AQUA, 2.6),
        ("MaxPool1D", f"pool 2\n→ ({p1}, 64)", AQUA, 2.2),
        ("Conv1D", "128 filters, k = 3\nReLU\n+ BatchNorm", AQUA, 2.9),
        ("MaxPool1D", f"pool 2\n→ ({p2}, 128)", AQUA, 2.2),
        ("BiLSTM", "64 units ×\n2 directions\n→ 128", ORANGE, 3.2),
        ("Dense", "128 units\nReLU\n+ Dropout 0.4", VIOLET, 2.6),
        ("Softmax", f"{n_cls} classes\n(2 / 6 / 19)\n+ confidence", YELLOW, 2.2),
    ]
    w, gap = 1.25, 0.24
    for i, (t, b, c, h) in enumerate(layers):
        x = 0.12 + i * (w + gap)
        y = (4.0 - h) / 2 + 0.2
        box(ax, x, y, w, h, t, b, c, title_size=9.5, body_size=8)
        if i:
            arrow(ax, (x - gap, 2.2), (x, 2.2))
    def brace(x0, x1, label, color):
        ax.plot([x0, x0, x1, x1], [0.42, 0.3, 0.3, 0.42], color=color, lw=1.5)
        ax.text((x0 + x1) / 2, 0.08, label, ha="center", fontsize=9, color=INK2, fontweight="bold")
    s = lambda i: 0.12 + i * (w + gap)
    brace(s(1), s(4) + w, "Convolutional front end: local feature patterns", AQUA)
    brace(s(5), s(5) + w, "Context in both directions", ORANGE)
    brace(s(6), s(7) + w, "Classification head", VIOLET)
    save(fig, "fig_model")


def save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  wrote", name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=int, default=44)
    a = ap.parse_args()
    architecture(); preprocessing(a.features); model(a.features)
