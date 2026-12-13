"""Baselines that do not use CTC.

1. ``FixedSegmentationMLP`` — the classic pre-CTC approach: chop the strip
   into L equal-width segments (it is even given the *true* length L, an
   oracle the CTC model does not get) and classify each segment with an
   MLP trained by cross-entropy.  It fails whenever glyph advances jitter,
   which in Devanagari they always do (glyph widths vary ~2x).
2. Blank/majority baseline — predict the empty string: CER = 1.0 by
   construction, included as a sanity floor.
"""
from __future__ import annotations

import numpy as np

from .dataset import Sample
from .model import Adam

SEG_ROWS, SEG_COLS = 12, 8
SEG_DIM = SEG_ROWS * SEG_COLS


def segment_features(image: np.ndarray, length: int) -> np.ndarray:
    """Split strip into ``length`` equal segments -> [length, SEG_DIM]."""
    ink = 1.0 - image.astype(np.float32) / 255.0
    h, w = ink.shape
    rows = ink[: SEG_ROWS * (h // SEG_ROWS)].reshape(
        SEG_ROWS, h // SEG_ROWS, w).mean(axis=1)  # [12, W]
    edges = np.linspace(0, w, length + 1)
    feats = np.zeros((length, SEG_ROWS, SEG_COLS), dtype=np.float32)
    for i in range(length):
        x0, x1 = edges[i], edges[i + 1]
        col_edges = np.linspace(x0, x1, SEG_COLS + 1)
        for j in range(SEG_COLS):
            a = int(np.floor(col_edges[j]))
            b = max(a + 1, int(np.ceil(col_edges[j + 1])))
            feats[i, :, j] = rows[:, a:min(b, w)].mean(axis=1)
    return feats.reshape(length, SEG_DIM)


class FixedSegmentationMLP:
    def __init__(self, num_chars: int, hidden: int = 96, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.num_chars = num_chars
        self.params = {
            "W1": (rng.normal(size=(SEG_DIM, hidden)) * np.sqrt(1.0 / SEG_DIM)
                   ).astype(np.float32),
            "b1": np.zeros(hidden, dtype=np.float32),
            "W2": (rng.normal(size=(hidden, num_chars)) * np.sqrt(0.5 / hidden)
                   ).astype(np.float32),
            "b2": np.zeros(num_chars, dtype=np.float32),
        }

    def _forward(self, X):
        p = self.params
        h = np.tanh(X @ p["W1"] + p["b1"])
        return h @ p["W2"] + p["b2"], h

    def fit(self, samples: list[Sample], epochs: int = 12, batch: int = 256,
            lr: float = 3e-3, seed: int = 0) -> list[float]:
        X = np.concatenate([segment_features(s.image, len(s.word))
                            for s in samples])
        y = np.concatenate([np.array(s.word) - 1 for s in samples])
        rng = np.random.default_rng(seed)
        opt = Adam(self.params, lr=lr)
        history = []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            total, seen = 0.0, 0
            for i in range(0, len(X), batch):
                idx = perm[i : i + batch]
                xb, yb = X[idx], y[idx]
                logits, h = self._forward(xb)
                logits = logits - logits.max(axis=1, keepdims=True)
                probs = np.exp(logits)
                probs /= probs.sum(axis=1, keepdims=True)
                total += float(-np.log(probs[np.arange(len(idx)), yb] + 1e-12).sum())
                seen += len(idx)
                grad = probs
                grad[np.arange(len(idx)), yb] -= 1.0
                grad /= len(idx)
                grads = {
                    "W2": h.T @ grad,
                    "b2": grad.sum(axis=0),
                }
                grad_h = (grad @ self.params["W2"].T) * (1 - h ** 2)
                grads["W1"] = xb.T @ grad_h
                grads["b1"] = grad_h.sum(axis=0)
                opt.step(self.params, grads)
            history.append(total / seen)
        return history

    def predict_word(self, image: np.ndarray, length: int) -> tuple[int, ...]:
        """Predict using the oracle length (generous to the baseline)."""
        logits, _ = self._forward(segment_features(image, length))
        return tuple(int(i) + 1 for i in np.argmax(logits, axis=1))
