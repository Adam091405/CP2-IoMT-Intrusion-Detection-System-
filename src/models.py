"""Keras model builders: the proposed hybrid and its ablation variants.

hybrid      Conv1D blocks -> BiLSTM -> Dense   (proposed, CP1 Section 3.4.1)
cnn_lstm    Conv1D blocks -> LSTM (one direction)   [ablation: bidirectionality]
cnn_only    Conv1D blocks -> Flatten -> Dense      [ablation: recurrent layer]
bilstm_only BiLSTM on raw feature sequence -> Dense [ablation: conv front-end]
"""
import sys
from pathlib import Path

from tensorflow.keras import layers, models, optimizers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

VARIANTS = ("hybrid", "cnn_lstm", "cnn_only", "bilstm_only")


def _conv_front(x):
    for filters, kernel in config.DL["conv_blocks"]:
        x = layers.Conv1D(filters, kernel, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
    return x


def build(variant: str, n_features: int, n_classes: int):
    hp = config.DL
    inp = layers.Input(shape=(n_features, 1), name="flow_features")
    if variant == "hybrid":
        x = layers.Bidirectional(layers.LSTM(hp["lstm_units"], unroll=True))(_conv_front(inp))
    elif variant == "cnn_lstm":
        x = layers.LSTM(hp["lstm_units"], unroll=True)(_conv_front(inp))
    elif variant == "cnn_only":
        x = layers.Flatten()(_conv_front(inp))
    elif variant == "bilstm_only":
        x = layers.Bidirectional(layers.LSTM(hp["lstm_units"], unroll=True))(inp)
    else:
        raise ValueError(variant)
    x = layers.Dense(hp["dense_units"], activation="relu")(x)
    x = layers.Dropout(hp["dropout"])(x)
    out = layers.Dense(n_classes, activation="softmax", name="class_probs")(x)
    model = models.Model(inp, out, name=variant)
    model.compile(optimizer=optimizers.Adam(hp["learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
