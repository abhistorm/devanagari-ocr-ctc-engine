import unittest

import numpy as np

from devanagari_ocr.ctc import (brute_force_ctc_loss, collapse,
                                ctc_loss_and_grad, extended_labels, log_softmax)


class TestCollapse(unittest.TestCase):
    def test_merges_repeats_and_drops_blanks(self):
        self.assertEqual(collapse([0, 1, 1, 0, 2, 2, 2, 0]), (1, 2))

    def test_blank_separated_repeat_is_kept(self):
        self.assertEqual(collapse([1, 1, 0, 1, 1]), (1, 1))

    def test_all_blank_is_empty(self):
        self.assertEqual(collapse([0, 0, 0]), ())

    def test_extended_labels(self):
        self.assertEqual(extended_labels((3, 5)), [0, 3, 0, 5, 0])
        self.assertEqual(extended_labels(()), [0])


class TestCTCLoss(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_matches_brute_force(self):
        for target in [(1, 2), (1, 1), (2,), (1, 2, 1), (), (3, 1, 3)]:
            logits = self.rng.normal(size=(6, 4))
            loss, _ = ctc_loss_and_grad(logits[None], [target])
            self.assertAlmostEqual(loss[0], brute_force_ctc_loss(logits, target),
                                   places=8, msg=f"target={target}")

    def test_gradient_finite_difference(self):
        logits = self.rng.normal(size=(5, 4))
        target = (2, 2, 1)
        _, grad = ctc_loss_and_grad(logits[None], [target])
        eps = 1e-6
        num = np.zeros_like(logits)
        for i in range(5):
            for j in range(4):
                lp = logits.copy(); lp[i, j] += eps
                lm = logits.copy(); lm[i, j] -= eps
                num[i, j] = (ctc_loss_and_grad(lp[None], [target])[0][0]
                             - ctc_loss_and_grad(lm[None], [target])[0][0]) / (2 * eps)
        self.assertLess(np.abs(num - grad[0]).max(), 1e-6)

    def test_batched_with_lengths_matches_single(self):
        logits = self.rng.normal(size=(3, 8, 5))
        targets = [(1, 2, 3), (4, 4), (2,)]
        lengths = np.array([8, 5, 6])
        losses, grads = ctc_loss_and_grad(logits, targets, lengths)
        for b in range(3):
            single_loss, single_grad = ctc_loss_and_grad(
                logits[b:b + 1, :lengths[b]], [targets[b]])
            self.assertAlmostEqual(losses[b], single_loss[0], places=10)
            self.assertLess(np.abs(grads[b, :lengths[b]] - single_grad[0]).max(), 1e-10)
            self.assertTrue(np.all(grads[b, lengths[b]:] == 0))

    def test_confident_correct_alignment_has_low_loss(self):
        logits = np.full((5, 4), -8.0)
        for t, c in enumerate([0, 1, 1, 0, 2]):
            logits[t, c] = 8.0
        loss, _ = ctc_loss_and_grad(logits[None], [(1, 2)])
        self.assertLess(loss[0], 0.01)

    def test_blank_only_logits_cannot_explain_target(self):
        logits = np.full((6, 4), -8.0)
        logits[:, 0] = 8.0
        loss, _ = ctc_loss_and_grad(logits[None], [(1, 2)])
        self.assertGreater(loss[0], 10.0)

    def test_log_softmax_normalises(self):
        lp = log_softmax(self.rng.normal(size=(4, 9)), axis=-1)
        np.testing.assert_allclose(np.exp(lp).sum(axis=-1), 1.0, atol=1e-12)

    def test_gradient_rows_sum_to_zero(self):
        # softmax - occupancy: both sum to 1 per valid frame
        logits = self.rng.normal(size=(2, 7, 5))
        _, grad = ctc_loss_and_grad(logits, [(1, 2), (3,)], np.array([7, 5]))
        np.testing.assert_allclose(grad[0].sum(axis=-1), 0.0, atol=1e-10)
        np.testing.assert_allclose(grad[1, :5].sum(axis=-1), 0.0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
