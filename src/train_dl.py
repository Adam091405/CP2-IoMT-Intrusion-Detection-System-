"""Phase 4b: train a deep model (proposed hybrid or an ablation variant).

Imbalance handling (CP1 Gap 3):
  weights  inverse-frequency class weights in the loss (default)
  smote    SMOTE on the TRAINING partition only
  none     no correction (ablation)

Usage:
  python src/train_dl.py --variant hybrid --task 19 [--imbalance weights] [--seed 42] [--scaling quantile]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from evaluate import load, record
from models import VARIANTS, build


def class_weights(y, power=1.0):
    """Inverse-frequency class weights, optionally dampened (power 0.5 = square root)
    so that the rarest classes are emphasised without being over-predicted."""
    counts = np.bincount(y)
    return {i: (len(y) / (len(counts) * c)) ** power for i, c in enumerate(counts) if c}


def monitor_state(losses, patience=None, min_delta=0.0):
    """Replay finished epochs: best validation loss, and epochs waited since it improved
    (the wait restarts after `patience` epochs, as ReduceLROnPlateau does)."""
    best, wait = float("inf"), 0
    for v in losses:
        if v < best - min_delta:
            best, wait = v, 0
        else:
            wait += 1
            if patience and wait >= patience:
                wait = 0
    return best, wait


class ResumeState(callbacks.Callback):
    """BackupAndRestore restores the weights but not the memory of the other callbacks, so a
    resumed run would overwrite the best model and restart its patience. This gives it back.
    Must be listed after BackupAndRestore."""

    def __init__(self, log_csv, stopper, plateau, checkpoint):
        super().__init__()
        self.log_csv, self.stopper, self.plateau, self.checkpoint = log_csv, stopper, plateau, checkpoint

    def on_train_begin(self, logs=None):
        done = self.model._initial_epoch or 0          # set by BackupAndRestore when it resumes
        if not done or not self.log_csv.exists():
            return
        import pandas as pd
        log = pd.read_csv(self.log_csv).drop_duplicates("epoch", keep="last")
        log = log[log["epoch"] < done].sort_values("epoch")
        losses = log["val_loss"].tolist()
        if not losses:
            return
        best, wait = monitor_state(losses)
        self.stopper.best, self.stopper.wait = best, wait
        self.stopper.best_epoch = int(log["epoch"].iloc[int(np.argmin(losses))])
        self.checkpoint.best = best
        self.plateau.best, self.plateau.wait = monitor_state(
            losses, self.plateau.patience, self.plateau.min_delta)
        print(f"Resuming after epoch {done}: best val_loss so far {best:.5f}, waited {wait} epoch(s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, default="hybrid")
    ap.add_argument("--task", choices=["2", "6", "19"], default="19")
    ap.add_argument("--imbalance", choices=["weights", "smote", "none"], default="weights")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--cw-power", type=float, default=config.DL["cw_power"],
                    help="exponent applied to inverse-frequency class weights (1 = full, 0.5 = square root)")
    ap.add_argument("--epochs", type=int, default=config.DL["epochs"])
    ap.add_argument("--batch-size", type=int, default=config.DL["batch_size"])
    ap.add_argument("--patience", type=int, default=config.DL["patience"], help="early-stopping patience")
    ap.add_argument("--suffix", default="", help="extra tag suffix (used for tuning runs)")
    ap.add_argument("--eval-only", action="store_true",
                    help="evaluate the saved best checkpoint instead of training (recovery after an interruption)")
    ap.add_argument("--epochs-run", type=int, help="with --eval-only: epochs completed (default: read from the epoch log)")
    ap.add_argument("--train-seconds", type=float, help="with --eval-only: training time (default: read from the epoch log)")
    ap.add_argument("--scaling", choices=["quantile", "minmax"], default="quantile",
                    help="minmax = scaling ablation (plain Min-Max instead of quantile scaling)")
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    d, enc = load()
    names = list(enc[args.task].classes_)
    X_tr, y_tr = d["X_train"], d[f"y{args.task}_train"].astype(int)
    X_va, y_va = d["X_val"], d[f"y{args.task}_val"].astype(int)
    X_te, y_te = d["X_test"], d[f"y{args.task}_test"].astype(int)
    if args.scaling == "minmax":
        mm = np.load(config.DATA_PROCESSED / "dataset_minmax.npz")
        X_tr, X_va, X_te = mm["X_train"], mm["X_val"], mm["X_test"]

    cw = None
    if args.imbalance == "weights":
        cw = class_weights(y_tr, args.cw_power)
    elif args.imbalance == "smote":
        from imblearn.over_sampling import SMOTE
        X_tr, y_tr = SMOTE(random_state=args.seed).fit_resample(X_tr, y_tr)

    # Non-default settings go into the file name, so such a run cannot replace the normal one.
    if not args.suffix:
        for flag, value, default in (("cw", args.cw_power, config.DL["cw_power"]),
                                     ("e", args.epochs, config.DL["epochs"]),
                                     ("b", args.batch_size, config.DL["batch_size"]),
                                     ("p", args.patience, config.DL["patience"])):
            if value != default:
                args.suffix += f"-{flag}{value}"
    tag = f"{args.variant}-{args.imbalance}" + ("" if args.scaling == "quantile" else "-minmax") \
        + ("" if args.seed == config.SEED else f"-s{args.seed}") + args.suffix
    path = config.MODELS_DIR / f"{tag}_{args.task}class.keras"
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "runs").mkdir(parents=True, exist_ok=True)

    import pandas as pd
    log_csv = config.RESULTS_DIR / "runs" / f"{tag}_{args.task}class_epochs.csv"
    backup = config.MODELS_DIR / "backup" / f"{tag}_{args.task}class"
    if args.eval_only:
        path = config.find_model(path.name)
        epochs_run, train_s, history = args.epochs_run, args.train_seconds, None
        if log_csv.exists():
            done = pd.read_csv(log_csv).drop_duplicates("epoch", keep="last")
            epochs_run = epochs_run or len(done)
            train_s = train_s or float(done["epoch_seconds"].sum())
    else:
        if not backup.exists() and log_csv.exists():
            log_csv.unlink()          # fresh run: discard a stale epoch log
        model = build(args.variant, X_tr.shape[1], len(names))

        class EpochTimer(callbacks.Callback):
            def on_epoch_begin(self, epoch, logs=None):
                self.t = time.perf_counter()

            def on_epoch_end(self, epoch, logs=None):
                logs["epoch_seconds"] = time.perf_counter() - self.t

        stopper = callbacks.EarlyStopping(patience=args.patience, restore_best_weights=True)
        plateau = callbacks.ReduceLROnPlateau(patience=3, factor=0.5, min_lr=1e-5)
        checkpoint = callbacks.ModelCheckpoint(str(path), save_best_only=True)
        cbs = [EpochTimer(), stopper, plateau, checkpoint,
               callbacks.CSVLogger(str(log_csv), append=True),
               # resumes from the last finished epoch if the machine restarts mid-training
               callbacks.BackupAndRestore(str(backup)),
               ResumeState(log_csv, stopper, plateau, checkpoint)]
        model.fit(X_tr[..., None], y_tr, validation_data=(X_va[..., None], y_va),
                  epochs=args.epochs, batch_size=args.batch_size,
                  class_weight=cw, callbacks=cbs, verbose=2)
        history = pd.read_csv(log_csv).drop_duplicates("epoch", keep="last")
        epochs_run, train_s = len(history), float(history["epoch_seconds"].sum())

    model = tf.keras.models.load_model(path)      # the best epoch, also after a resumed run

    t0 = time.perf_counter()
    prob = model.predict(X_te[..., None], batch_size=4096, verbose=0)
    inf_s = time.perf_counter() - t0
    one = X_te[:1, :, None]
    model.predict(one, verbose=0)
    t0 = time.perf_counter()
    n_time = 5 if config.QUICK else 200
    for i in range(n_time):
        model(X_te[i:i + 1, :, None], training=False)
    single_us = (time.perf_counter() - t0) / n_time * 1e6

    from sklearn.metrics import f1_score
    val_f1 = f1_score(y_va, model.predict(X_va[..., None], batch_size=4096, verbose=0).argmax(1),
                      average="macro")   # used for model selection; the test set never is
    record(tag, args.task, y_te, prob.argmax(1), names, {
        "variant": args.variant, "imbalance": args.imbalance, "seed": args.seed,
        "cw_power": args.cw_power if args.imbalance == "weights" else None,
        "val_f1_macro": float(val_f1),
        "params": int(model.count_params()),
        "epochs_run": epochs_run,
        "train_seconds": train_s,
        "latency_us_per_record_batch": inf_s / len(X_te) * 1e6,
        "latency_us_single_record": single_us,
        "model_kb": path.stat().st_size / 1024,
    })
    if history is not None:
        hist_out = config.RESULTS_DIR / "runs" / f"{tag}_{args.task}class_history.json"
        hist_out.write_text(json.dumps({k: [float(v) for v in history[k]]
                                        for k in history.columns if k != "epoch"}))


if __name__ == "__main__":
    main()
