"""Central configuration for IoMT-IDS (CP2).

Every design decision from the CP1 proposal lives here so it can be traced
and changed in one place: dataset paths, the CICIoMT2024 label taxonomy,
sampling caps, and model hyperparameters.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# The models, results and figures used in the report. The scripts only READ these.
REPORT_MODELS = ROOT / "models"
REPORT_RESULTS = ROOT / "results"

# Everything a script writes goes to rerun/, so a new run can never overwrite the
# reported results. IOMT_WORKDIR moves the data and all outputs somewhere else (used by
# "run_all.py --quick", so synthetic test runs can never mix with real results).
_WORKDIR = os.environ.get("IOMT_WORKDIR")
_DATA = Path(_WORKDIR) if _WORKDIR else ROOT
OUT = Path(_WORKDIR) if _WORKDIR else ROOT / "rerun"
QUICK = bool(os.environ.get("IOMT_QUICK"))  # fewer timing repeats in the quick test
DATA_RAW = _DATA / "data" / "raw"           # contains train/ and test/ CSV folders
DATA_PROCESSED = _DATA / "data" / "processed"
MODELS_DIR = OUT / "models"
RESULTS_DIR = OUT / "results"
FIGURES_DIR = OUT / "figures"


def find_model(filename: str) -> Path:
    """A re-trained model if there is one, otherwise the model used in the report."""
    new = MODELS_DIR / filename
    return new if new.exists() or _WORKDIR else REPORT_MODELS / filename


def results_to_read() -> Path:
    """The rerun results if there are any, otherwise the results used in the report."""
    has_runs = any((RESULTS_DIR / "runs").glob("*_summary.json"))
    return RESULTS_DIR if has_runs or _WORKDIR else REPORT_RESULTS


SEED = 42

# ------------------------------------------------- CICIoMT2024 taxonomy
# 19 fine-grained labels -> 6 categories (5 attack families + Benign).
CLASS_MAP_19_TO_6 = {
    "Benign": "Benign",
    "DDoS-ICMP": "DDoS", "DDoS-SYN": "DDoS", "DDoS-TCP": "DDoS", "DDoS-UDP": "DDoS",
    "DoS-ICMP": "DoS", "DoS-SYN": "DoS", "DoS-TCP": "DoS", "DoS-UDP": "DoS",
    "Recon-Ping_Sweep": "Recon", "Recon-Port_Scan": "Recon",
    "Recon-OS_Scan": "Recon", "Recon-VulScan": "Recon",
    "MQTT-DDoS-Connect_Flood": "MQTT", "MQTT-DDoS-Publish_Flood": "MQTT",
    "MQTT-DoS-Connect_Flood": "MQTT", "MQTT-DoS-Publish_Flood": "MQTT",
    "MQTT-Malformed_Data": "MQTT",
    "ARP_Spoofing": "Spoofing",
}

# Filename substring (lower-case) -> 19-class label. Checked in order, so the
# more specific MQTT and DDoS patterns come before the generic DoS ones.
FILENAME_PATTERNS = [
    ("benign", "Benign"),
    ("arp_spoofing", "ARP_Spoofing"),
    ("mqtt-ddos-connect", "MQTT-DDoS-Connect_Flood"),
    ("mqtt-ddos-publish", "MQTT-DDoS-Publish_Flood"),
    ("mqtt-dos-connect", "MQTT-DoS-Connect_Flood"),
    ("mqtt-dos-publish", "MQTT-DoS-Publish_Flood"),
    ("mqtt-malformed", "MQTT-Malformed_Data"),
    ("recon-ping", "Recon-Ping_Sweep"),
    ("recon-port", "Recon-Port_Scan"),
    ("recon-os", "Recon-OS_Scan"),
    ("recon-vul", "Recon-VulScan"),
    ("ddos-icmp", "DDoS-ICMP"),
    ("ddos-syn", "DDoS-SYN"),
    ("ddos-tcp", "DDoS-TCP"),
    ("ddos-udp", "DDoS-UDP"),
    ("dos-icmp", "DoS-ICMP"),
    ("dos-syn", "DoS-SYN"),
    ("dos-tcp", "DoS-TCP"),
    ("dos-udp", "DoS-UDP"),
]

# ------------------------------------------------------------ sampling
# The official training split has ~7.2M rows, dominated by flood attacks.
# We draw a stratified random sample of at most this many rows per 19-class
# label for training (minority classes are kept whole). The official TEST
# split is always used in full, so results stay comparable with the
# dataset authors' published baselines.
TRAIN_CAP_PER_CLASS = int(os.environ.get("IOMT_CAP", 40_000))
VAL_FRAC = 0.15                       # carved from the sampled training data
DROP_FEATURES: list[str] = []         # e.g. ["IAT"] for the leakage ablation

# --------------------------------------------------------------- models
BASELINES = {
    "LR":  dict(max_iter=300),
    "RF":  dict(n_estimators=200, n_jobs=-1, random_state=SEED),
    "XGB": dict(n_estimators=300, max_depth=8, learning_rate=0.1,
                tree_method="hist", n_jobs=2, random_state=SEED),
    "MLP": dict(hidden_layer_sizes=(128, 64), max_iter=40,
                early_stopping=True, random_state=SEED),
}

DL = dict(
    conv_blocks=[(64, 3), (128, 3)],   # (filters, kernel) per Conv1D block
    lstm_units=64,
    dense_units=128,
    dropout=0.4,
    batch_size=int(os.environ.get("IOMT_BATCH", 1024)),
    epochs=int(os.environ.get("IOMT_EPOCHS", 60)),
    learning_rate=1e-3,
    patience=8,                        # early-stopping patience (epochs)
    cw_power=float(os.environ.get("IOMT_CW_POWER", 0.5)),  # class weight = (inverse frequency) ** cw_power
)
