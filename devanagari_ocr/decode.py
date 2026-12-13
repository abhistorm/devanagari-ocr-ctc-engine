"""CTC decoding: greedy best-path and prefix beam search."""
from __future__ import annotations

import numpy as np

from .alphabet import BLANK
from .ctc import collapse, log_softmax


def greedy_decode(logits: np.ndarray) -> tuple[int, ...]:
    """Argmax per frame, then CTC-collapse. ``logits`` is [T, C]."""
    return collapse(np.argmax(logits, axis=-1))


def beam_search_decode(logits: np.ndarray, beam_width: int = 10) -> tuple[int, ...]:
    """Prefix beam search over CTC alignments (Hannun's formulation).

    Tracks for each prefix the log-probability of alignments ending in
    blank (p_b) and not ending in blank (p_nb) separately, which is what
    makes repeated-character handling correct.
    """
    logp = log_softmax(np.asarray(logits, dtype=np.float64), axis=-1)
    T, C = logp.shape
    neg = -1e30

    def ladd(a: float, b: float) -> float:
        if a <= neg / 2:
            return b
        if b <= neg / 2:
            return a
        m = max(a, b)
        return m + float(np.log(np.exp(a - m) + np.exp(b - m)))

    # prefix -> [log p_blank_ending, log p_nonblank_ending]
    beams: dict[tuple[int, ...], list[float]] = {(): [0.0, neg]}
    for t in range(T):
        nxt: dict[tuple[int, ...], list[float]] = {}

        def add(prefix, slot, value):
            cur = nxt.setdefault(prefix, [neg, neg])
            cur[slot] = ladd(cur[slot], value)

        for prefix, (p_b, p_nb) in beams.items():
            total = ladd(p_b, p_nb)
            # emit blank: prefix unchanged, now blank-ending
            add(prefix, 0, total + logp[t, BLANK])
            for c in range(1, C):
                lp = logp[t, c]
                if prefix and prefix[-1] == c:
                    # repeat of last char: only blank-ending alignments may
                    # extend the prefix; non-blank ones stay on same prefix
                    add(prefix + (c,), 1, p_b + lp)
                    add(prefix, 1, p_nb + lp)
                else:
                    add(prefix + (c,), 1, total + lp)
        # prune to beam_width best prefixes by total probability
        ranked = sorted(nxt.items(), key=lambda kv: ladd(kv[1][0], kv[1][1]),
                        reverse=True)
        beams = dict(ranked[:beam_width])
    best = max(beams.items(), key=lambda kv: ladd(kv[1][0], kv[1][1]))
    return best[0]
