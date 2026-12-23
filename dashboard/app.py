"""IoMT-IDS: real-time detection dashboard (CP2 prototype).

Replays the held-out CICIoMT2024 test traffic through the trained detector
as if it were live gateway traffic, and raises categorised alerts with a
confidence score.

Run:  streamlit run dashboard/app.py
"""
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config

CAT_COLOR = {"Benign": "#2a78d6", "DDoS": "#eb6834", "DoS": "#1baf7a",
             "Recon": "#eda100", "MQTT": "#e87ba4", "Spoofing": "#6250d6"}
SEVERITY = {"DDoS": "Critical", "DoS": "High", "MQTT": "High",
            "Spoofing": "High", "Recon": "Medium"}

st.set_page_config(page_title="IoMT-IDS", page_icon="🛡️", layout="wide")


@st.cache_resource
def artefacts():
    full = config.DATA_PROCESSED / "dataset.npz"
    if full.exists():   # full processed test split (after running src/data.py)
        d = np.load(full)
        enc = joblib.load(config.DATA_PROCESSED / "encoders.joblib")
        return d["X_test"], d["y19_test"], list(enc["19"].classes_)
    d = np.load(ROOT / "data" / "demo" / "demo_test.npz", allow_pickle=False)  # bundled sample
    return d["X_test"], d["y19_test"], [str(c) for c in d["classes"]]


@st.cache_resource
def detector(name: str):
    path = config.REPORT_MODELS / name
    import tensorflow as tf
    if path.suffix == ".tflite":
        it = tf.lite.Interpreter(model_path=str(path), num_threads=1)
        it.allocate_tensors()
        lock = threading.Lock()
        i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]

        def predict(X):
            out = np.empty((len(X), len(classes)), dtype=np.float32)
            with lock:                      # one interpreter is shared by all browser tabs
                for k, row in enumerate(X):
                    it.set_tensor(i, row[None, :, None])
                    it.invoke()
                    out[k] = it.get_tensor(o)[0]
            return out
        return predict
    m = tf.keras.models.load_model(path)
    return lambda X: m.predict(X[..., None], verbose=0, batch_size=2048)


X_test, y_test, classes = artefacts()
models = sorted(p.name for p in config.REPORT_MODELS.glob("hybrid-weights_19class.*")
                if p.suffix in (".tflite", ".keras"))
if not models:
    st.error("No trained 19-class model found. The models folder is incomplete: unzip the project again.")
    st.stop()

with st.sidebar:
    st.header("Controls")
    model_name = st.selectbox("Detector", models,
                              index=next((k for k, n in enumerate(models) if n.endswith(".tflite")), 0),
                              format_func=lambda n: "TFLite int8 (gateway)" if n.endswith(".tflite") else "Keras (full precision)")
    speed = st.slider("Records per refresh", 20, 400, 100, 20)
    threshold = st.slider("Alert confidence threshold", 0.50, 0.99, 0.80, 0.01,
                          help="An attack is listed as an alert only above this confidence. Applies to new traffic.")
    mix = st.toggle("Shuffle traffic (mixed attacks)", value=True)
    run = st.toggle("▶ Stream traffic", value=False)
    if st.button("Reset"):
        st.session_state.pop("order", None)     # rebuilt from zero below
    st.caption("Traffic source: official CICIoMT2024 test split (never seen in training).")
    if len(X_test) < 1_000_000:
        st.caption("Demo sample: rare attacks are over-represented, so accuracy here is about 98%, "
                   "not the 99.15% measured on the full test split.")

predict = detector(model_name)
ss = st.session_state
# start again when the traffic order or the detector changes, so results are never mixed
if "order" not in ss or ss.get("setup") != (mix, model_name):
    ss.setup = (mix, model_name)
    rng = np.random.default_rng(0)
    ss.order = rng.permutation(len(X_test)) if mix else np.arange(len(X_test))
    ss.cursor, ss.total, ss.attacks, ss.correct = 0, 0, 0, 0
    ss.counts, ss.alerts, ss.timeline = Counter(), deque(maxlen=300), deque(maxlen=90)
    ss.last_ms = 0.0

st.markdown("## 🛡️ IoMT-IDS: Smart Hospital Intrusion Detection")
st.caption("Hybrid 1D-CNN + BiLSTM detector · 19 traffic classes · replaying unseen CICIoMT2024 traffic")

if run and ss.cursor < len(X_test):
    idx = ss.order[ss.cursor:ss.cursor + speed]
    t0 = time.perf_counter()
    prob = predict(X_test[idx])
    ms = (time.perf_counter() - t0) * 1000
    pred, conf = prob.argmax(1), prob.max(1)
    benign = classes.index("Benign")
    attack = pred != benign
    ss.total += len(idx)
    ss.attacks += int(attack.sum())
    ss.correct += int((pred == y_test[idx]).sum())
    ss.timeline.append({"Benign": int((~attack).sum()), "Attack": int(attack.sum())})
    for k in np.flatnonzero(attack & (conf >= threshold)):
        label = classes[pred[k]]
        cat = config.CLASS_MAP_19_TO_6[label]
        ss.counts[cat] += 1
        ss.alerts.appendleft(dict(time=time.strftime("%H:%M:%S"), label=label, cat=cat,
                                  sev=SEVERITY[cat], conf=float(conf[k]),
                                  truth=classes[y_test[idx[k]]]))
    ss.cursor += len(idx)
    ss.last_ms = ms / len(idx)

c = st.columns(5)
c[0].metric("Flows analysed", f"{ss.total:,}")
c[1].metric("Attack flows", f"{ss.attacks:,}")
c[2].metric("Alert rate", f"{(ss.attacks / ss.total * 100) if ss.total else 0:.1f}%")
c[3].metric("Accuracy vs ground truth", f"{(ss.correct / ss.total * 100) if ss.total else 0:.2f}%")
c[4].metric("Inference / flow", f"{ss.get('last_ms', 0):.2f} ms")

st.caption(f"Alert rate = flows classified as attacks. Alerts raised above the confidence threshold: "
           f"{sum(ss.counts.values()):,}")
if ss.cursor >= len(X_test):
    st.success("End of the recorded traffic. Press Reset to replay it.")

left, right = st.columns([3, 2])
with left:
    st.subheader("Traffic stream")
    if ss.timeline:
        st.area_chart(pd.DataFrame(list(ss.timeline)), color=["#2a78d6", "#e34948"], height=230)
    st.subheader("Alerts by attack family")
    if ss.counts:
        df = pd.DataFrame({"family": list(ss.counts), "alerts": list(ss.counts.values())})
        st.bar_chart(df.set_index("family"), height=230, color="#eb6834")
with right:
    st.subheader("🚨 Alert feed")
    if not ss.alerts:
        st.info("No alerts yet. Toggle ▶ Stream traffic in the sidebar.")
    for a in list(ss.alerts)[:10]:
        col = CAT_COLOR[a["cat"]]
        ok = "✓" if a["truth"] == a["label"] else f"✗ actual: {a['truth']}"
        st.markdown(
            f"<div style='border-left:6px solid {col};padding:6px 10px;margin:4px 0;"
            f"background:rgba(128,128,128,.08);border-radius:4px'>"
            f"<b>{a['label']}</b> &nbsp;<span style='font-size:.8em'>[{a['sev']}]</span><br>"
            f"<span style='font-size:.8em'>{a['time']} · confidence {a['conf']:.2f} · {ok}</span></div>",
            unsafe_allow_html=True)

if run and ss.cursor < len(X_test):
    time.sleep(0.5)
    st.rerun()
