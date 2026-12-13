"""Dataset generation and frame-feature extraction.

A sample is a rendered pseudo-word strip plus its label sequence.  Splits
are separated by *style* (font file): test styles never appear in training.
Frame features are sliding-window ink patches down the strip — the model
sees a sequence of overlapping column windows, never character boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .alphabet import CHARS, Style
from .render import STRIP_HEIGHT, render_word

WINDOW = 16   # frame window width in pixels
STRIDE = 5    # frame stride in pixels
ROW_POOL = 3  # 36px height -> 12 rows
COL_POOL = 2  # 16px window -> 8 cols
FEATURE_DIM = (STRIP_HEIGHT // ROW_POOL) * (WINDOW // COL_POOL)  # 96


@dataclass
class Sample:
    word: tuple[int, ...]
    image: np.ndarray  # uint8 [H, W], 255=paper
    style: str
    _features: np.ndarray | None = None

    @property
    def features(self) -> np.ndarray:
        if self._features is None:
            self._features = frame_features(self.image)
        return self._features


def generate(
    n: int,
    styles: list[Style],
    len_range: tuple[int, int],
    seed: int,
) -> list[Sample]:
    """Generate ``n`` random pseudo-words rendered in the given styles."""
    rng = np.random.default_rng(seed)
    samples: list[Sample] = []
    for _ in range(n):
        length = int(rng.integers(len_range[0], len_range[1] + 1))
        word = tuple(int(i) for i in rng.integers(1, len(CHARS) + 1, size=length))
        style = styles[int(rng.integers(0, len(styles)))]
        image = render_word(word, style, rng, augment=True)
        samples.append(Sample(word=word, image=image, style=style.name))
    return samples


def frame_features(image: np.ndarray) -> np.ndarray:
    """Convert a strip image to frame features [T, FEATURE_DIM] in [0, 1].

    Ink intensity (1 - gray/255) is average-pooled inside each sliding
    window.  Windows overlap (16px wide, stride 5), so each glyph spans
    roughly 4 frames — enough temporal resolution for CTC alignments.
    """
    ink = 1.0 - image.astype(np.float32) / 255.0
    h, w = ink.shape
    rows = h // ROW_POOL
    ink = ink[: rows * ROW_POOL].reshape(rows, ROW_POOL, w).mean(axis=1)  # [12, W]
    if w < WINDOW:
        ink = np.pad(ink, ((0, 0), (0, WINDOW - w)))
        w = WINDOW
    starts = list(range(0, w - WINDOW + 1, STRIDE))
    if starts[-1] != w - WINDOW:
        starts.append(w - WINDOW)
    frames = np.stack([ink[:, s : s + WINDOW] for s in starts])  # [T,12,16]
    t = frames.shape[0]
    frames = frames.reshape(t, rows, WINDOW // COL_POOL, COL_POOL).mean(axis=3)
    return frames.reshape(t, FEATURE_DIM).astype(np.float32)


def make_batch(samples: list[Sample]) -> tuple[np.ndarray, list[tuple[int, ...]], np.ndarray]:
    """Pad a list of samples into (features [B,T,D], targets, lengths [B])."""
    feats = [s.features for s in samples]
    lengths = np.array([f.shape[0] for f in feats], dtype=int)
    B, T = len(samples), int(lengths.max())
    X = np.zeros((B, T, FEATURE_DIM), dtype=np.float32)
    for b, f in enumerate(feats):
        X[b, : f.shape[0]] = f
    return X, [s.word for s in samples], lengths
