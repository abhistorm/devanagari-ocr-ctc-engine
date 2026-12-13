"""Devanagari OCR with CTC implemented from scratch in pure NumPy."""
from .alphabet import CHARS, NUM_CLASSES, decode, encode
from .ctc import brute_force_ctc_loss, collapse, ctc_loss_and_grad
from .decode import beam_search_decode, greedy_decode
from .model import TemporalConvOCR

__all__ = [
    "CHARS", "NUM_CLASSES", "encode", "decode", "collapse",
    "ctc_loss_and_grad", "brute_force_ctc_loss",
    "greedy_decode", "beam_search_decode", "TemporalConvOCR",
]
