"""OCR metrics: character error rate, exact-match accuracy, confusion."""
from __future__ import annotations

from collections import Counter

import numpy as np


def levenshtein(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    """Edit distance between two label sequences."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def character_error_rate(refs: list[tuple[int, ...]],
                         hyps: list[tuple[int, ...]]) -> float:
    """Total edit distance / total reference characters (corpus CER)."""
    edits = sum(levenshtein(r, h) for r, h in zip(refs, hyps))
    chars = sum(len(r) for r in refs)
    return edits / chars if chars else 0.0


def exact_match_accuracy(refs: list[tuple[int, ...]],
                         hyps: list[tuple[int, ...]]) -> float:
    return float(np.mean([r == h for r, h in zip(refs, hyps)])) if refs else 0.0


def cer_by_length(refs, hyps) -> dict[int, float]:
    """Corpus CER grouped by reference length."""
    edits: Counter = Counter()
    chars: Counter = Counter()
    for r, h in zip(refs, hyps):
        edits[len(r)] += levenshtein(r, h)
        chars[len(r)] += len(r)
    return {length: edits[length] / chars[length] for length in sorted(chars)}


def confusion_matrix(refs, hyps, num_chars: int) -> np.ndarray:
    """Character confusion from Levenshtein alignment (substitutions only
    on the diagonal/off-diagonal; insertions/deletions counted separately
    by the caller via CER).  Rows = reference id-1, cols = hypothesis id-1.
    Alignment is recovered by backtracking the DP table; ties prefer
    substitution/match over indel so the matrix stays interpretable.
    """
    mat = np.zeros((num_chars, num_chars), dtype=int)
    for ref, hyp in zip(refs, hyps):
        n, m = len(ref), len(hyp)
        dp = np.zeros((n + 1, m + 1), dtype=int)
        dp[:, 0] = np.arange(n + 1)
        dp[0, :] = np.arange(m + 1)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1,
                               dp[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
        i, j = n, m
        while i > 0 and j > 0:
            if dp[i, j] == dp[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
                mat[ref[i - 1] - 1, hyp[j - 1] - 1] += 1
                i, j = i - 1, j - 1
            elif dp[i, j] == dp[i - 1, j] + 1:
                i -= 1  # deletion
            else:
                j -= 1  # insertion
    return mat
