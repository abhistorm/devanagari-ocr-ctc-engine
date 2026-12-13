"""Connectionist Temporal Classification (Graves et al., 2006) from scratch.

Implemented in log space with a batched forward-backward dynamic program.
No autograd framework is involved: the gradient of the loss w.r.t. the
logits is derived by hand as ``softmax(logits) - posterior occupancy``,
where the occupancy of each label at each frame comes from
``alpha + beta - log P(target)`` summed over the extended-label states
carrying that label.  Correctness is verified in the test-suite against
brute-force enumeration of all alignment paths on tiny sequences and by
finite-difference gradient checking.
"""
from __future__ import annotations

import itertools

import numpy as np

from .alphabet import BLANK

NEG_INF = -1e30


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def _logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis)


def extended_labels(target: tuple[int, ...]) -> list[int]:
    """Insert blanks around/between labels: [_, l1, _, l2, _, ...]."""
    ext = [BLANK]
    for lab in target:
        ext += [int(lab), BLANK]
    return ext


def collapse(path) -> tuple[int, ...]:
    """CTC collapse: merge consecutive duplicates, then drop blanks."""
    merged: list[int] = []
    for p in path:
        p = int(p)
        if not merged or merged[-1] != p:
            merged.append(p)
    return tuple(p for p in merged if p != BLANK)


def ctc_loss_and_grad(
    logits: np.ndarray,
    targets: list[tuple[int, ...]],
    input_lengths: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched CTC loss and gradient w.r.t. logits.

    Args:
        logits: float array [B, T, C] (C includes blank at index 0).
        targets: list of B label tuples (no blanks).
        input_lengths: optional [B] valid frame counts (<= T); frames past
            a sample's length are ignored (zero gradient).

    Returns:
        (losses [B], grad_logits [B, T, C]) where losses are -log P(target).
    """
    logits = np.asarray(logits, dtype=np.float64)
    B, T, C = logits.shape
    if input_lengths is None:
        input_lengths = np.full(B, T, dtype=int)
    input_lengths = np.asarray(input_lengths, dtype=int)
    logp = log_softmax(logits, axis=-1)

    exts = [extended_labels(t) for t in targets]
    lengths = np.array([len(t) for t in targets], dtype=int)
    S = max(len(e) for e in exts)
    ext = np.zeros((B, S), dtype=int)  # padded with blank
    for b, e in enumerate(exts):
        ext[b, : len(e)] = e
    state_valid = np.arange(S)[None, :] < (2 * lengths + 1)[:, None]  # [B,S]

    # logp gathered per extended state: emit[b,t,s] = logp[b,t,ext[b,s]]
    emit = np.take_along_axis(logp, np.broadcast_to(ext[:, None, :], (B, T, S)), axis=2)

    # ---- forward (alpha) ----
    alpha = np.full((B, T, S), NEG_INF)
    alpha[:, 0, 0] = emit[:, 0, 0]
    if S > 1:
        has_char = lengths > 0
        alpha[has_char, 0, 1] = emit[has_char, 0, 1]
    # skip-transition allowed where ext[s] is a label != ext[s-2]
    skip_ok = np.zeros((B, S), dtype=bool)
    if S > 2:
        skip_ok[:, 2:] = (ext[:, 2:] != BLANK) & (ext[:, 2:] != ext[:, :-2])

    for t in range(1, T):
        prev = alpha[:, t - 1, :]
        cand = [prev]  # stay
        from_prev = np.full((B, S), NEG_INF)
        from_prev[:, 1:] = prev[:, :-1]
        cand.append(from_prev)  # advance by one
        from_skip = np.full((B, S), NEG_INF)
        if S > 2:
            from_skip[:, 2:] = prev[:, :-2]
        from_skip = np.where(skip_ok, from_skip, NEG_INF)
        cand.append(from_skip)  # skip a blank (only between distinct labels)
        stacked = np.stack(cand, axis=-1)  # [B,S,3]
        new = emit[:, t, :] + _logsumexp(stacked, axis=-1)
        new = np.where(state_valid, new, NEG_INF)
        active = (t < input_lengths)[:, None]
        alpha[:, t, :] = np.where(active, new, prev)

    # log P(target) from the last two states at each sample's final frame
    last_blank = 2 * lengths
    last_char = np.maximum(2 * lengths - 1, 0)
    rows = np.arange(B)
    final_alpha = alpha[rows, T - 1, :]
    a_blank = final_alpha[rows, last_blank]
    a_char = np.where(lengths > 0, final_alpha[rows, last_char], NEG_INF)
    loglik = _logsumexp(np.stack([a_blank, a_char], axis=-1), axis=-1)
    losses = -loglik

    # ---- backward (beta) ----
    beta = np.full((B, T, S), NEG_INF)
    beta[rows, T - 1, last_blank] = 0.0
    nz = lengths > 0
    beta[rows[nz], T - 1, last_char[nz]] = 0.0
    for t in range(T - 2, -1, -1):
        nxt = beta[:, t + 1, :] + emit[:, t + 1, :]  # [B,S]
        cand = [nxt]  # stay
        to_next = np.full((B, S), NEG_INF)
        to_next[:, :-1] = nxt[:, 1:]
        cand.append(to_next)  # advance by one
        to_skip = np.full((B, S), NEG_INF)
        if S > 2:
            to_skip[:, :-2] = nxt[:, 2:]
        # skip into s+2 allowed iff ext[s+2] label != ext[s]
        skip_from = np.zeros((B, S), dtype=bool)
        if S > 2:
            skip_from[:, :-2] = skip_ok[:, 2:]
        to_skip = np.where(skip_from, to_skip, NEG_INF)
        cand.append(to_skip)
        new = _logsumexp(np.stack(cand, axis=-1), axis=-1)
        new = np.where(state_valid, new, NEG_INF)
        active = (t < input_lengths - 1)[:, None]
        beta[:, t, :] = np.where(active, new, beta[:, t + 1, :])

    # ---- posterior occupancy -> gradient ----
    log_post_state = alpha + beta - loglik[:, None, None]  # [B,T,S]
    post_state = np.exp(np.where(state_valid[:, None, :], log_post_state, NEG_INF))
    onehot = (ext[:, :, None] == np.arange(C)[None, None, :]).astype(np.float64)
    occupancy = np.einsum("bts,bsc->btc", post_state, onehot)
    grad = np.exp(logp) - occupancy
    frame_valid = np.arange(T)[None, :] < input_lengths[:, None]
    grad = grad * frame_valid[:, :, None]
    return losses, grad


def brute_force_ctc_loss(logits: np.ndarray, target: tuple[int, ...]) -> float:
    """Exact CTC loss by enumerating all C**T paths (tiny inputs only).

    Used as the ground-truth oracle in the test-suite.
    """
    logits = np.asarray(logits, dtype=np.float64)
    T, C = logits.shape
    if C ** T > 2_000_000:
        raise ValueError("brute force only for tiny sequences")
    logp = log_softmax(logits, axis=-1)
    total = 0.0
    for path in itertools.product(range(C), repeat=T):
        if collapse(path) == tuple(target):
            total += float(np.exp(np.sum(logp[np.arange(T), path])))
    if total <= 0.0:
        return float("inf")
    return -float(np.log(total))
