import unittest

import numpy as np

from devanagari_ocr.alphabet import (CHARS, TEST_STYLES, TRAIN_STYLES, decode,
                                    encode)
from devanagari_ocr.baseline import SEG_DIM, segment_features
from devanagari_ocr.dataset import FEATURE_DIM, frame_features, generate, make_batch
from devanagari_ocr.metrics import (cer_by_length, character_error_rate,
                                    confusion_matrix, exact_match_accuracy,
                                    levenshtein)
from devanagari_ocr.render import STRIP_HEIGHT, render_word


class TestAlphabet(unittest.TestCase):
    def test_roundtrip(self):
        text = "".join(CHARS)
        self.assertEqual(decode(encode(text)), text)

    def test_ids_start_at_one(self):
        self.assertEqual(min(encode("".join(CHARS))), 1)  # 0 is CTC blank

    def test_unknown_character_raises(self):
        with self.assertRaises(ValueError):
            encode("A")

    def test_train_test_styles_disjoint(self):
        train = {s.font_file for s in TRAIN_STYLES}
        test = {s.font_file for s in TEST_STYLES}
        self.assertTrue(train.isdisjoint(test))


class TestRenderAndFeatures(unittest.TestCase):
    def test_render_shape_and_ink(self):
        rng = np.random.default_rng(0)
        img = render_word(encode("कखग"), TRAIN_STYLES[0], rng)
        self.assertEqual(img.shape[0], STRIP_HEIGHT)
        self.assertGreater(img.shape[1], 30)
        self.assertLess(img.min(), 128)  # there is ink

    def test_render_deterministic_given_seed(self):
        a = render_word(encode("नमस"), TRAIN_STYLES[1], np.random.default_rng(5))
        b = render_word(encode("नमस"), TRAIN_STYLES[1], np.random.default_rng(5))
        np.testing.assert_array_equal(a, b)

    def test_frame_features_shape_and_range(self):
        rng = np.random.default_rng(0)
        img = render_word(encode("यरलव"), TRAIN_STYLES[0], rng)
        feats = frame_features(img)
        self.assertEqual(feats.shape[1], FEATURE_DIM)
        self.assertGreaterEqual(feats.min(), 0.0)
        self.assertLessEqual(feats.max(), 1.0)

    def test_longer_word_more_frames(self):
        rng = np.random.default_rng(0)
        short = frame_features(render_word(encode("कख"), TRAIN_STYLES[0], rng,
                                           augment=False))
        long = frame_features(render_word(encode("कखगचजट"), TRAIN_STYLES[0], rng,
                                          augment=False))
        self.assertGreater(long.shape[0], short.shape[0])

    def test_make_batch_padding(self):
        samples = generate(6, TRAIN_STYLES, (3, 6), seed=3)
        X, targets, lengths = make_batch(samples)
        self.assertEqual(X.shape[0], 6)
        self.assertEqual(X.shape[1], lengths.max())
        self.assertEqual(len(targets), 6)
        for s, t in zip(samples, targets):
            self.assertEqual(s.word, t)

    def test_segment_features_shape(self):
        rng = np.random.default_rng(0)
        img = render_word(encode("तदनप"), TRAIN_STYLES[0], rng)
        feats = segment_features(img, 4)
        self.assertEqual(feats.shape, (4, SEG_DIM))


class TestMetrics(unittest.TestCase):
    def test_levenshtein(self):
        self.assertEqual(levenshtein((1, 2, 3), (1, 2, 3)), 0)
        self.assertEqual(levenshtein((1, 2, 3), (1, 3)), 1)       # deletion
        self.assertEqual(levenshtein((1, 3), (1, 2, 3)), 1)       # insertion
        self.assertEqual(levenshtein((1, 2, 3), (1, 9, 3)), 1)    # substitution
        self.assertEqual(levenshtein((), (1, 2)), 2)

    def test_cer_and_exact(self):
        refs = [(1, 2, 3, 4), (5, 6)]
        hyps = [(1, 2, 9, 4), (5, 6)]
        self.assertAlmostEqual(character_error_rate(refs, hyps), 1 / 6)
        self.assertAlmostEqual(exact_match_accuracy(refs, hyps), 0.5)

    def test_blank_prediction_cer_is_one(self):
        refs = [(1, 2, 3), (4, 5)]
        self.assertEqual(character_error_rate(refs, [(), ()]), 1.0)

    def test_cer_by_length(self):
        out = cer_by_length([(1, 2), (1, 2, 3, 4)], [(1, 9), (1, 2, 3, 4)])
        self.assertAlmostEqual(out[2], 0.5)
        self.assertAlmostEqual(out[4], 0.0)

    def test_confusion_matrix_diagonal_for_perfect(self):
        refs = [(1, 2, 3), (2, 2)]
        mat = confusion_matrix(refs, refs, num_chars=5)
        self.assertEqual(mat.sum(), 5)
        self.assertEqual(np.trace(mat), 5)


if __name__ == "__main__":
    unittest.main()
