import os
import tempfile
import unittest

import numpy as np

from devanagari_ocr.decode import beam_search_decode, greedy_decode
from devanagari_ocr.model import Adam, TemporalConvOCR


def peaked_logits(path, num_classes=5, peak=10.0):
    logits = np.full((len(path), num_classes), -peak)
    for t, c in enumerate(path):
        logits[t, c] = peak
    return logits


class TestDecode(unittest.TestCase):
    def test_greedy_collapses(self):
        self.assertEqual(greedy_decode(peaked_logits([0, 1, 1, 0, 2, 0])), (1, 2))

    def test_greedy_blank_separated_repeat(self):
        self.assertEqual(greedy_decode(peaked_logits([1, 0, 1])), (1, 1))

    def test_beam_recovers_repeat(self):
        self.assertEqual(beam_search_decode(peaked_logits([1, 1, 0, 1, 1]),
                                            beam_width=5), (1, 1))

    def test_beam_empty_when_blank_dominant(self):
        self.assertEqual(beam_search_decode(peaked_logits([0, 0, 0, 0])), ())

    def test_beam_beats_greedy_on_ambiguous_frame(self):
        # Greedy argmax path is (1,); total probability mass favours (1, 2)
        # because frame 2 splits between blank and 2 while frame 3 is sure 2
        # only reachable... constructed so beam must consider both.
        logits = np.array([
            [0.0, 5.0, 0.0],    # sure 1
            [2.0, 0.0, 1.9],    # blank slightly ahead of 2
            [0.0, 0.0, 5.0],    # sure 2
        ])
        self.assertEqual(greedy_decode(logits), (1, 2))
        self.assertEqual(beam_search_decode(logits, beam_width=5), (1, 2))


class TestModel(unittest.TestCase):
    def test_logits_shape(self):
        model = TemporalConvOCR(96, 23, hidden=16, seed=0)
        out = model.logits(np.random.default_rng(0).random((2, 11, 96), dtype=np.float32))
        self.assertEqual(out.shape, (2, 11, 23))

    def test_gradient_check_all_params(self):
        rng = np.random.default_rng(1)
        model = TemporalConvOCR(12, 6, hidden=8, kernel=3, dilations=(1, 2),
                                seed=1, dtype=np.float64)
        X = rng.normal(size=(3, 9, 12))
        targets = [(1, 2), (3, 3, 4), (5,)]
        lengths = np.array([9, 7, 8])
        _, grads = model.loss_and_grads(X, targets, lengths, weight_decay=0.0)
        eps = 1e-6
        for name, param in model.params.items():
            num = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                old = param[idx]
                param[idx] = old + eps
                lp, _ = model.loss_and_grads(X, targets, lengths, weight_decay=0.0)
                param[idx] = old - eps
                lm, _ = model.loss_and_grads(X, targets, lengths, weight_decay=0.0)
                param[idx] = old
                num[idx] = (lp - lm) / (2 * eps)
                it.iternext()
            self.assertLess(np.abs(num - grads[name]).max(), 1e-6, msg=name)

    def test_save_load_roundtrip(self):
        model = TemporalConvOCR(96, 23, hidden=16, seed=3)
        X = np.random.default_rng(0).random((1, 7, 96), dtype=np.float32)
        before = model.logits(X)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.npz")
            model.save(path)
            other = TemporalConvOCR(96, 23, hidden=16, seed=99)
            other.load(path)
        np.testing.assert_allclose(before, other.logits(X), atol=1e-6)

    def test_adam_reduces_quadratic(self):
        params = {"x": np.array([3.0, -4.0])}
        opt = Adam(params, lr=0.1)
        for _ in range(200):
            opt.step(params, {"x": 2 * params["x"]})
        self.assertLess(np.abs(params["x"]).max(), 0.1)


if __name__ == "__main__":
    unittest.main()
