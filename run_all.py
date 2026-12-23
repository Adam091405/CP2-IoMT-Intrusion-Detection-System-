"""Run every experiment in the report, in order.

  python run_all.py            the real thing (needs the dataset; about 12 hours on 2 CPU cores)
  python run_all.py --quick    about 15 minutes on made-up data, only to prove that every step runs

New results go to rerun/ (or quick_test/), never into the reported results. If the run is
interrupted, start it again with the same command: finished steps are skipped.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DL = "src/train_dl.py --variant hybrid --task 19"
STEPS = [
    ("Prepare the data", "src/data.py"),
    ("Baselines: LR, RF, XGBoost, MLP", "src/train_baselines.py"),
    ("Baselines with min-max scaling (Section 3.2.1)", "src/train_baselines.py --scaling minmax --tasks 6 --models LR MLP"),
    ("Proposed model, 19 classes", DL),
    ("Proposed model, 6 classes", "src/train_dl.py --variant hybrid --task 6"),
    ("Proposed model, 2 classes", "src/train_dl.py --variant hybrid --task 2"),
    ("Tuning: initial plan (Table 4.3)", f"{DL} --cw-power 1 --epochs 25 --batch-size 512 --patience 4 --suffix=-tune0"),
    ("Tuning: longer training (Table 4.3)", f"{DL} --cw-power 1 --suffix=-tune1"),
    ("Shrink the model (TensorFlow Lite)", "src/quantize.py"),
    ("Ablation: CNN only", "src/train_dl.py --variant cnn_only --task 19"),
    ("Ablation: BiLSTM only", "src/train_dl.py --variant bilstm_only --task 19"),
    ("Ablation: CNN + one-way LSTM", "src/train_dl.py --variant cnn_lstm --task 19"),
    ("Ablation: no class weights", f"{DL} --imbalance none"),
    ("Ablation: SMOTE", f"{DL} --imbalance smote"),
    ("Ablation: min-max scaling", f"{DL} --scaling minmax"),
    ("Repeat with seed 7", f"{DL} --seed 7"),
    ("Repeat with seed 123", f"{DL} --seed 123"),
    ("ROC and precision-recall curves (Figure 4.2)", "src/extra_experiments.py binary"),
    ("Matched speed benchmark (Table 4.9)", "src/extra_experiments.py deploy"),
    ("Result charts", "src/make_figures.py"),
    ("Method diagrams", "src/make_method_figures.py"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fast test on made-up data")
    args = ap.parse_args()

    env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3",
           "PYTHONUTF8": "1"}
    steps, out = STEPS, ROOT / "rerun"
    if args.quick:
        out = ROOT / "quick_test"
        shutil.rmtree(out, ignore_errors=True)
        env.update(IOMT_WORKDIR=str(out), IOMT_QUICK="1", IOMT_EPOCHS="1")
        steps = [("Make synthetic data", "tests/make_smoke_data.py")] + STEPS
    elif not any((ROOT / "data" / "raw" / "train").rglob("*.csv")):
        raise SystemExit("Dataset not found. Put the CICIoMT2024 CSV files in data/raw/train and data/raw/test "
                         "(see README.txt, Part C), or try: python run_all.py --quick")

    out.mkdir(parents=True, exist_ok=True)
    done_file = out / "finished_steps.txt"
    done = done_file.read_text().splitlines() if done_file.exists() else []
    for n, (title, command) in enumerate(steps, 1):
        if command in done:
            print(f"[{n}/{len(steps)}] {title}: already done")
            continue
        print(f"\n[{n}/{len(steps)}] {title}   ({time.strftime('%H:%M')})", flush=True)
        if subprocess.run([sys.executable, *command.split()], cwd=ROOT, env=env).returncode:
            raise SystemExit(f"\nStopped: '{title}' failed. The message above says why. "
                             "After fixing it, run the same command again to continue.")
        with done_file.open("a") as fh:
            fh.write(command + "\n")
    print(f"\nAll {len(steps)} steps finished. Results are in: {out}")
    if args.quick:
        print("These scores come from made-up data and mean nothing. You can delete the quick_test folder.")


if __name__ == "__main__":
    main()
