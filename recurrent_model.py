"""Load the trained sign model and run recurrent inference with NumPy."""
from pathlib import Path
import numpy as np
from hospital_model import features, LABELS, DISPLAY

MODEL_PATH = Path(__file__).resolve().parent / "models" / "rnn" / "model.npz"


def sequence(frames):
    return features(frames).reshape(32, 174).astype(np.float32)


def forward(p, x):
    states = [np.zeros((len(x), len(p["bh"])), np.float32)]
    projected = x @ p["wx"]
    for t in range(x.shape[1]):
        states.append(np.tanh(projected[:, t] + states[-1] @ p["wh"] + p["bh"]))
    pooled = np.mean(states[1:], axis=0)
    logits = pooled @ p["wy"] + p["by"]
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities, states, pooled


class RecurrentModel:
    def __init__(self, path=MODEL_PATH):
        with np.load(path, allow_pickle=False) as archive:
            self.model = {k: archive[k] for k in archive.files}
        TARGET_LABELS = LABELS
        DISPLAY_BY_LABEL = dict(zip(LABELS, DISPLAY))
        self.labels = list(self.model["labels"])
        if not self.labels or len(set(self.labels)) != len(self.labels) or not set(self.labels).issubset(TARGET_LABELS) or str(self.model["architecture"]) != "tanh-rnn-mean-48-v1":
            raise ValueError("Incompatible recurrent model. Restore models/rnn/model.npz.")
        if self.model["wy"].shape != (48, len(self.labels)) or self.model["by"].shape != (len(self.labels),):
            raise ValueError("Recurrent output dimensions do not match its labels.")
        self.display_labels = [DISPLAY_BY_LABEL[label] for label in self.labels]

    def predict(self, frames):
        x = (sequence(frames) - self.model["mean"]) / self.model["scale"]
        return forward(self.model, x[None])[0][0]
