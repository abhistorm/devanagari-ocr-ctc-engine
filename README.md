# Devanagari OCR CTC Engine

Character-level OCR for Devanagari script with **Connectionist Temporal
Classification (CTC) implemented from scratch in pure NumPy** — no PyTorch,
no TensorFlow, no autograd. The forward–backward dynamic program, its
hand-derived gradient, the temporal-convolution model, greedy decoding and
prefix beam search are all written and verified in this repo.

## Results (actual run, `results/results.json`)

Test data uses **font styles never seen in training** (bold / condensed /
serif-semibold), so these numbers measure style generalisation, not
memorisation. Data is synthetic rendered pseudo-words (see *Honesty* below).

| System | Test CER ↓ | Test exact-match ↑ | Long words (7–9 chars, unseen lengths) CER |
|---|---|---|---|
| **CTC model, greedy decode** | **7.51%** | **75.6%** | **7.71%** (63.3% exact) |
| CTC model, beam search (width 10) | 7.47% | 75.8% | 7.65% (63.6% exact) |
| Fixed-segmentation MLP baseline (given the *true* length) | 34.06% | 23.8% | 43.51% |
| Blank baseline (predict empty) | 100% | 0% | — |

- Alphabet: 22 Devanagari characters (अ इ उ क ख ग च ज ट ड त द न प ब म य र ल व स ह) + CTC blank.
- Model: 23,383 parameters. Training: 5,000 rendered strips, lengths 3–6,
  24 epochs, Adam. Full experiment runtime ≈ 6.3 min on CPU.
- CER is almost flat across lengths 3–9 (7.0–8.1%), including lengths 7–9
  that never appear in training — the fully-convolutional model + CTC
  alignment generalises over word length.
- Hardest unseen style: sans-condensed (CER 15.3%); easiest:
  serif-semibold (3.3%). Per-style numbers are in `results/results.json`.

![Sample test strips with predictions](docs/images/sample_strips.png)
![Training curves](docs/images/training_curves.png)
![CER by length and per-character confusion](docs/images/cer_and_confusion.png)

## How it works

```
glyph strip image (36 x W)
  -> sliding-window frame features (16px window, stride 5, pooled to 12x8 = 96-d)
  -> per-frame linear + leaky-ReLU          (glyph encoder)
  -> 2 residual depthwise-separable temporal conv blocks (kernel 5, dilations 1, 2)
  -> linear to 23 classes (22 chars + blank) at every frame
  -> CTC loss (training) / greedy or beam-search collapse (inference)
```

**CTC from scratch** (`devanagari_ocr/ctc.py`): batched forward–backward in
log space over the blank-interleaved label sequence, with the standard
skip-transition rule (a blank may be skipped only between two *different*
labels). The gradient w.r.t. logits is derived by hand as
`softmax − posterior occupancy`. Correctness is not asserted, it is tested:

- loss matches **brute-force enumeration of all alignment paths** on tiny
  sequences (including repeated labels and the empty target);
- gradient matches **finite differences** (max error < 1e-6);
- the full model's hand-derived backprop also passes finite-difference
  checking on every parameter tensor.

**Decoding** (`devanagari_ocr/decode.py`): greedy best-path collapse and
prefix beam search tracking blank-ending vs non-blank-ending prefix
probabilities separately (required for correct repeated-character handling).

**Baseline** (`devanagari_ocr/baseline.py`): the classic pre-CTC approach —
chop the strip into L equal segments and classify each with an MLP. It is
even given the oracle length L, which the CTC model does not get, and still
loses by ~4.5× on CER because Devanagari glyph advances vary ~2× and jitter,
so equal segmentation slices through glyphs.

## Data and honesty

All images are **synthetic**: random pseudo-words over the 22-character
alphabet, rendered glyph-by-glyph from real Noto Sans/Serif Devanagari fonts
with augmentation (font size, letter-spacing jitter, vertical jitter, ink
darkness, rotation, horizontal squeeze, blur, Gaussian noise). Train styles
(sans regular/medium/semibold, serif regular/medium) and test styles (sans
bold, serif bold, sans condensed, serif semibold) are disjoint font files.

This is **not** handwriting and not scanned print, there are no dependent
vowel signs (matras) or conjuncts, and the "words" are random character
sequences, not Hindi vocabulary. Real-world Devanagari OCR needs real
labelled line images and a much larger label set. What this project does
prove end-to-end is the CTC machinery: unsegmented sequence learning,
verified gradients, decoding, and length/style generalisation behaviour.

## Project structure

```
devanagari_ocr/
  alphabet.py    22-char alphabet, blank id, train/test style definitions
  render.py      Pillow glyph-strip renderer + augmentation
  dataset.py     split generation, sliding-window frame features, batching
  ctc.py         CTC loss + hand-derived gradient, brute-force oracle
  model.py       temporal-conv OCR model (manual backprop) + Adam
  decode.py      greedy decoding, prefix beam search
  metrics.py     Levenshtein, CER, exact-match, CER-by-length, confusion
  baseline.py    fixed-segmentation MLP baseline
  experiment.py  full train/evaluate/figures pipeline
scripts/reproduce.py   one-command reproduction
tests/                 35 unittest tests
results/results.json   metrics + training history from the reported run
results/model.npz      trained weights from the reported run
docs/images/           figures generated from the reported run
```

## Reproduce

```bash
pip install -r requirements.txt   # numpy, matplotlib, Pillow
# also needs a Noto Devanagari font (fonts-noto-core) or DEVANAGARI_FONT_DIR
python3 scripts/reproduce.py      # regenerates data, trains, writes results + figures
python3 -m unittest discover -s tests -v
```

## Licence

MIT — see [LICENSE](LICENSE).
