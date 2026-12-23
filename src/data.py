"""Phases 2-3: load CICIoMT2024 CSVs, sample, clean, split, scale.

Memory-aware: files are counted first, then each file is read once and a
fixed fraction of its rows is kept, so the full 7M-row training split never
has to sit in RAM at the same time.

Usage:  python src/data.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, QuantileTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def label_from_filename(name: str) -> str | None:
    low = name.lower()
    for pattern, label in config.FILENAME_PATTERNS:
        if pattern in low:
            return label
    return None


def count_rows(path: Path) -> int:
    with open(path, "rb") as fh:
        return sum(1 for _ in fh) - 1          # minus header


def list_split(split: str) -> list[tuple[Path, str]]:
    folder = config.DATA_RAW / split
    files = []
    for p in sorted(folder.rglob("*.csv")):
        lab = label_from_filename(p.name)
        if lab is None:
            print(f"  ! skipped unrecognised file {p.name}")
            continue
        files.append((p, lab))
    if not files:
        raise SystemExit(f"No CICIoMT2024 CSVs found under {folder}")
    return files


def load_split(split: str, cap: int | None, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    files = list_split(split)
    counts = {p: count_rows(p) for p, _ in files}
    per_class = defaultdict(int)
    for p, lab in files:
        per_class[lab] += counts[p]
    frac = {lab: 1.0 if cap is None else min(1.0, cap / n)
            for lab, n in per_class.items()}

    parts = []
    for p, lab in files:
        df = pd.read_csv(p, low_memory=False)
        if frac[lab] < 1.0:
            df = df.sample(frac=frac[lab], random_state=int(rng.integers(1e9)))
        df["label_19"] = lab
        parts.append(df)
        print(f"  {split:5s} {p.name:48s} {counts[p]:>10,} -> {len(df):>8,}")
    out = pd.concat(parts, ignore_index=True)
    return out, dict(per_class)


def clean(df: pd.DataFrame, feature_cols=None, medians=None):
    """Replace missing/infinite values with the TRAINING medians (pass them in for the test
    split). CICIoMT2024 has no missing or infinite values, so this is only a safeguard."""
    df = df.replace([np.inf, -np.inf], np.nan)
    if feature_cols is None:
        feature_cols = [c for c in df.columns
                        if c != "label_19" and pd.api.types.is_numeric_dtype(df[c])
                        and c not in config.DROP_FEATURES]
    X = df[feature_cols].astype(np.float32)
    if medians is None:
        medians = X.median()
    X = X.fillna(medians)
    X["label_19"] = df["label_19"].values
    return X, feature_cols, medians


def main() -> None:
    rng = np.random.default_rng(config.SEED)
    print("[1/5] Loading official TRAIN split (stratified sample per class)")
    train_df, train_counts = load_split("train", config.TRAIN_CAP_PER_CLASS, rng)
    print("[2/5] Loading official TEST split (kept whole)")
    test_df, test_counts = load_split("test", None, rng)

    print("[3/5] Cleaning")
    train_df, feats, medians = clean(train_df)
    # drop zero-variance features (decided on training data only)
    feats = [c for c in feats if train_df[c].nunique() > 1]
    before = len(train_df)
    train_df = train_df.drop_duplicates()
    print(f"  train duplicates removed: {before - len(train_df):,}")
    test_df, _, _ = clean(test_df, feats, medians)

    for d in (train_df, test_df):
        d["label_6"] = d["label_19"].map(config.CLASS_MAP_19_TO_6)
        d["label_2"] = np.where(d["label_6"] == "Benign", "Benign", "Attack")

    print("[4/5] Train/validation split + quantile scaling (fit on train only)")
    tr, va = train_test_split(train_df, test_size=config.VAL_FRAC,
                              stratify=train_df["label_19"],
                              random_state=config.SEED)
    # Quantile scaling: each feature is mapped through its empirical CDF (estimated on
    # the training partition only) so every value lands in [0, 1] by rank. Network flow
    # features such as Rate and Header_Length are extremely heavy-tailed; plain Min-Max
    # scaling squashed most of their values to ~0, which neural networks cannot use.
    scaler = QuantileTransformer(n_quantiles=1000, output_distribution="uniform",
                                 subsample=200_000, random_state=config.SEED)
    scaler.fit(tr[feats].to_numpy())
    clip = lambda a: np.clip(scaler.transform(a), 0.0, 1.0).astype(np.float32)

    arrays = {"X_train": clip(tr[feats].to_numpy()),
              "X_val": clip(va[feats].to_numpy()),
              "X_test": clip(test_df[feats].to_numpy())}
    encoders = {}
    for task in ("2", "6", "19"):
        col = f"label_{task}"
        enc = LabelEncoder().fit(pd.concat([tr[col], test_df[col]]))
        encoders[task] = enc
        arrays[f"y{task}_train"] = enc.transform(tr[col]).astype(np.int16)
        arrays[f"y{task}_val"] = enc.transform(va[col]).astype(np.int16)
        arrays[f"y{task}_test"] = enc.transform(test_df[col]).astype(np.int16)

    print("[5/5] Saving")
    out = config.DATA_PROCESSED
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "dataset.npz", **arrays)
    # Min-Max-scaled copy of the same records, used only by the scaling ablation.
    mm = MinMaxScaler().fit(tr[feats].to_numpy())
    np.savez(out / "dataset_minmax.npz", **{k: np.clip(mm.transform(df[feats].to_numpy()), 0, 1).astype(np.float32)
                                            for k, df in (("X_train", tr), ("X_val", va), ("X_test", test_df))})
    joblib.dump(scaler, out / "scaler.joblib")
    joblib.dump(encoders, out / "encoders.joblib")
    (out / "feature_names.json").write_text(json.dumps(feats, indent=1))
    summary = {
        "features": len(feats),
        "raw_train_rows_per_class": train_counts,
        "raw_test_rows_per_class": test_counts,
        "sampled_train_rows_per_class": tr["label_19"].value_counts().to_dict(),
        "val_rows_per_class": va["label_19"].value_counts().to_dict(),
        "test_rows": len(test_df), "train_rows": len(tr), "val_rows": len(va),
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "data_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"  train {len(tr):,} | val {len(va):,} | test {len(test_df):,} | features {len(feats)}")


if __name__ == "__main__":
    main()
