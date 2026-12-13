"""Synthetic Devanagari glyph-strip rendering with Pillow.

Honesty note: every image in this project is *rendered* from a real
Devanagari font (Noto Sans/Serif Devanagari) with augmentation — it is not
handwriting and not scanned print.  Character sequences are random
pseudo-words over the 22-character alphabet.  Real-world OCR needs real
labelled line images; this renderer exists so the CTC machinery can be
built, verified and measured end to end.
"""
from __future__ import annotations

import functools
import glob
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .alphabet import ID_TO_CHAR, Style

STRIP_HEIGHT = 36
_FONT_DIRS = [
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    os.path.expanduser("~/.fonts"),
]


@functools.lru_cache(maxsize=None)
def find_font(font_file: str) -> str:
    """Locate a font file by name under the usual system font directories."""
    env_dir = os.environ.get("DEVANAGARI_FONT_DIR")
    search = ([env_dir] if env_dir else []) + _FONT_DIRS
    for base in search:
        hits = glob.glob(os.path.join(base, "**", font_file), recursive=True)
        if hits:
            return sorted(hits)[0]
    raise FileNotFoundError(
        f"font {font_file!r} not found under {search}; install Noto Devanagari "
        "fonts or set DEVANAGARI_FONT_DIR"
    )


@functools.lru_cache(maxsize=None)
def _font(font_file: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(find_font(font_file), size)


def render_word(
    word: tuple[int, ...],
    style: Style,
    rng: np.random.Generator,
    augment: bool = True,
) -> np.ndarray:
    """Render one pseudo-word as a grayscale strip (255=paper, 0=ink).

    Characters are drawn one by one with jittered advances, so glyph
    positions are *not* on a fixed grid — that is exactly the unsegmented
    setting CTC is designed for, and it handicaps fixed-segmentation
    baselines.  Augmentations: font size, letter spacing, vertical jitter,
    ink darkness, slight rotation, horizontal squeeze/stretch, blur, noise.
    """
    if augment:
        size = int(rng.integers(26, 34))
        spacing = rng.uniform(-1.5, 3.5, size=len(word))
        y_jitter = rng.uniform(-1.5, 1.5, size=len(word))
        ink = int(rng.integers(0, 80))
        angle = float(rng.uniform(-1.4, 1.4))
        h_scale = float(rng.uniform(0.92, 1.08))
        blur = float(rng.choice([0.0, 0.0, 0.6, 0.9]))
        noise = float(rng.uniform(2.0, 9.0))
        y_base = float(rng.uniform(-2.0, 2.0))
    else:
        size, ink, angle, h_scale, blur, noise, y_base = 30, 20, 0.0, 1.0, 0.0, 0.0, 0.0
        spacing = np.zeros(len(word))
        y_jitter = np.zeros(len(word))

    font = _font(style.font_file, size)
    chars = [ID_TO_CHAR[i] for i in word]
    advances = [font.getlength(c) + float(s) for c, s in zip(chars, spacing)]
    pad = 6
    width = int(np.ceil(sum(advances))) + 2 * pad
    img = Image.new("L", (width, STRIP_HEIGHT), 255)
    draw = ImageDraw.Draw(img)
    x = float(pad)
    for c, adv, yj in zip(chars, advances, y_jitter):
        draw.text((x, 2 + y_base + float(yj)), c, font=font, fill=ink)
        x += adv

    if abs(h_scale - 1.0) > 1e-6:
        img = img.resize((max(8, int(round(width * h_scale))), STRIP_HEIGHT),
                         Image.BILINEAR)
    if abs(angle) > 1e-6:
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=255)
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(blur))

    arr = np.asarray(img).astype(np.float64)
    if noise > 0:
        arr = arr + rng.normal(0.0, noise, size=arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)
