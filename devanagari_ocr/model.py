"""Temporal-convolution OCR model in pure NumPy, trained with CTC.

Architecture (all gradients hand-derived, finite-difference checked):

    frame features [B,T,96]
      -> linear + leaky-ReLU                 (per-frame glyph encoder)
      -> 2 x residual depthwise-separable temporal conv blocks
         (kernel 5, dilations 1 and 2; depthwise conv mixes time,
          pointwise linear mixes channels)
      -> linear to 23 classes (22 characters + CTC blank)

The temporal receptive field is 1 + 4*1 + 4*2 = 13 frames (~65 px, about
three glyphs), enough context to disambiguate similar glyphs using their
neighbours while remaining fully convolutional over word length — which is
what lets the same weights read longer words than seen in training.
"""
from __future__ import annotations

import numpy as np

from .ctc import ctc_loss_and_grad


def _lrelu(x):
    return np.where(x > 0, x, 0.1 * x)


def _lrelu_grad(x):
    return np.where(x > 0, 1.0, 0.1)


def _dw_conv(x: np.ndarray, kernel: np.ndarray, dilation: int) -> np.ndarray:
    """Depthwise 1-D convolution over time. x [B,T,H], kernel [K,H]."""
    B, T, H = x.shape
    K = kernel.shape[0]
    pad = dilation * (K - 1) // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
    out = np.zeros_like(x)
    for k in range(K):
        start = k * dilation
        out += xp[:, start : start + T, :] * kernel[k]
    return out


def _lrelu(x):
    return np.where(x > 0, x, 0.1 * x)


def _lrelu_grad(x):
    return np.where(x > 0, 1.0, 0.1)


def _dw_conv_backward(x: np.ndarray, kernel: np.ndarray, dilation: int,
                      grad_out: np.ndarray):
    B, T, H = x.shape
    K = kernel.shape[0]
    pad = dilation * (K - 1) // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
    grad_kernel = np.zeros_like(kernel)
    grad_xp = np.zeros_like(xp)
    for k in range(K):
        start = k * dilation
        grad_kernel[k] = np.sum(grad_out * xp[:, start : start + T, :], axis=(0, 1))
        grad_xp[:, start : start + T, :] += grad_out * kernel[k]
    grad_x = grad_xp[:, pad : pad + T, :] if pad else grad_xp
    return grad_x, grad_kernel


class TemporalConvOCR:
    def __init__(self, input_dim: int, num_classes: int, hidden: int = 96,
                 kernel: int = 5, dilations=(1, 2), seed: int = 0,
                 dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.dtype = dtype
        self.hidden = hidden
        self.kernel = kernel
        self.dilations = tuple(dilations)

        def init(fan_in, shape, scale=1.0):
            return (rng.normal(size=shape) * np.sqrt(scale / fan_in)).astype(dtype)

        self.params: dict[str, np.ndarray] = {
            "W1": init(input_dim, (input_dim, hidden), scale=2.0),
            "b1": np.zeros(hidden, dtype=dtype),
            "Wo": init(hidden, (hidden, num_classes), scale=0.5),
            "bo": np.zeros(num_classes, dtype=dtype),
        }
        for i in range(len(self.dilations)):
            self.params[f"dw{i}"] = init(kernel, (kernel, hidden), scale=0.5)
            self.params[f"pw{i}"] = init(hidden, (hidden, hidden), scale=1.0)
            self.params[f"pb{i}"] = np.zeros(hidden, dtype=dtype)

    # -- forward ---------------------------------------------------------
    def _forward(self, X: np.ndarray):
        p = self.params
        X = (X - 0.12) * 2.5  # centre/scale ink features
        cache: dict = {"X": X}
        pre0 = X @ p["W1"] + p["b1"]
        cache["pre0"] = pre0
        h = _lrelu(pre0)
        cache["h0"] = h
        for i, dil in enumerate(self.dilations):
            dw_out = _dw_conv(h, p[f"dw{i}"], dil)
            u = _lrelu(dw_out)
            v = u @ p[f"pw{i}"] + p[f"pb{i}"]
            cache[f"h_in{i}"] = h
            cache[f"dw_out{i}"] = dw_out
            cache[f"u{i}"] = u
            h = h + v
            cache[f"h_out{i}"] = h
        logits = h @ p["Wo"] + p["bo"]
        cache["h_final"] = h
        return logits, cache

    def logits(self, X: np.ndarray) -> np.ndarray:
        return self._forward(X.astype(self.dtype))[0]

    # -- loss + hand-derived gradients -----------------------------------
    def loss_and_grads(self, X, targets, lengths, weight_decay: float = 1e-5):
        p = self.params
        logits, cache = self._forward(X.astype(self.dtype))
        losses, grad_logits = ctc_loss_and_grad(
            logits.astype(np.float64), targets, lengths)
        B = X.shape[0]
        grad = (grad_logits / B).astype(self.dtype)
        grads: dict[str, np.ndarray] = {}

        h = cache["h_final"]
        grads["Wo"] = h.reshape(-1, h.shape[-1]).T @ grad.reshape(-1, grad.shape[-1]) + weight_decay * p["Wo"]
        grads["bo"] = grad.sum(axis=(0, 1))
        grad_h = grad @ p["Wo"].T

        for i in reversed(range(len(self.dilations))):
            dil = self.dilations[i]
            grad_v = grad_h
            grad_residual = grad_h
            u = cache[f"u{i}"]
            grads[f"pw{i}"] = u.reshape(-1, u.shape[-1]).T @ grad_v.reshape(-1, grad_v.shape[-1]) \
                + weight_decay * p[f"pw{i}"]
            grads[f"pb{i}"] = grad_v.sum(axis=(0, 1))
            grad_u = (grad_v @ p[f"pw{i}"].T) * _lrelu_grad(cache[f"dw_out{i}"])
            grad_dw_in, grad_kernel = _dw_conv_backward(
                cache[f"h_in{i}"], p[f"dw{i}"], dil, grad_u)
            grads[f"dw{i}"] = grad_kernel + weight_decay * p[f"dw{i}"]
            grad_h = grad_residual + grad_dw_in

        grad_pre0 = grad_h * _lrelu_grad(cache["pre0"])
        grads["W1"] = cache["X"].reshape(-1, cache["X"].shape[-1]).T @ grad_pre0.reshape(-1, grad_pre0.shape[-1]) \
            + weight_decay * p["W1"]
        grads["b1"] = grad_pre0.sum(axis=(0, 1))
        return float(np.mean(losses)), grads

    def num_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def save(self, path: str) -> None:
        np.savez(path, **self.params)

    def load(self, path: str) -> None:
        with np.load(path) as data:
            for k in self.params:
                self.params[k] = data[k].astype(self.dtype)


class Adam:
    """Adam optimiser over a dict of parameter arrays."""

    def __init__(self, params: dict, lr: float = 3e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8):
        self.lr, self.betas, self.eps = lr, betas, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict) -> None:
        self.t += 1
        b1, b2 = self.betas
        for k, g in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g ** 2
            m_hat = self.m[k] / (1 - b1 ** self.t)
            v_hat = self.v[k] / (1 - b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
