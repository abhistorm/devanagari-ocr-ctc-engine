"""Alphabet and rendering-style definitions for the Devanagari CTC OCR engine.

The label set is a 22-character subset of Devanagari (independent vowels and
common consonants, no dependent vowel signs / matras and no conjuncts).
Label 0 is reserved for the CTC blank symbol; characters occupy 1..22.
"""
from __future__ import annotations

from dataclasses import dataclass

BLANK = 0

# अ इ उ | क ख ग | च ज | ट ड | त द न | प ब म | य र ल व | स ह
CHARS: list[str] = list("अइउकखगचजटडतदनपबमयरलवसह")
CHAR_TO_ID: dict[str, int] = {c: i + 1 for i, c in enumerate(CHARS)}
ID_TO_CHAR: dict[int, str] = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1  # + CTC blank


def encode(text: str) -> tuple[int, ...]:
    """Encode a string over CHARS into label ids (blank never included)."""
    try:
        return tuple(CHAR_TO_ID[c] for c in text)
    except KeyError as exc:  # pragma: no cover - exercised via tests message
        raise ValueError(f"character {exc.args[0]!r} not in alphabet") from exc


def decode(ids) -> str:
    """Decode label ids to text, silently dropping blanks."""
    return "".join(ID_TO_CHAR[int(i)] for i in ids if int(i) != BLANK)


@dataclass(frozen=True)
class Style:
    """A rendering 'writer style': one font file used to draw glyph strips."""

    name: str
    font_file: str
    split: str  # "train" or "test" (test styles are never seen in training)


# Train and test styles are disjoint font files: the test split therefore
# measures generalisation to unseen glyph styles, not just unseen strings.
TRAIN_STYLES: list[Style] = [
    Style("sans-regular", "NotoSansDevanagari-Regular.ttf", "train"),
    Style("sans-medium", "NotoSansDevanagari-Medium.ttf", "train"),
    Style("sans-semibold", "NotoSansDevanagari-SemiBold.ttf", "train"),
    Style("serif-regular", "NotoSerifDevanagari-Regular.ttf", "train"),
    Style("serif-medium", "NotoSerifDevanagari-Medium.ttf", "train"),
]

TEST_STYLES: list[Style] = [
    Style("sans-bold", "NotoSansDevanagari-Bold.ttf", "test"),
    Style("serif-bold", "NotoSerifDevanagari-Bold.ttf", "test"),
    Style("sans-condensed", "NotoSansDevanagari-Condensed.ttf", "test"),
    Style("serif-semibold", "NotoSerifDevanagari-SemiBold.ttf", "test"),
]
