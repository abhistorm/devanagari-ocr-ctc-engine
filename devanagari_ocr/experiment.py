"""End-to-end experiment: generate data, train CTC model + baselines,
evaluate (unseen styles, longer words), and write results + figures.

Everything reported comes from the actual run that produced
``results/results.json``.  Data is synthetic rendered pseudo-words (see
render.py) — metrics measure the CTC engine on rendered glyph strips,
not real-world handwriting/print OCR accuracy.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np

from .alphabet import CHARS, NUM_CLASSES, TEST_STYLES, TRAIN_STYLES, decode
from .baseline import FixedSegmentationMLP
from .dataset import FEATURE_DIM, Sample, generate, make_batch
from .decode import beam_search_decode, greedy_decode
from .metrics import (cer_by_length, character_error_rate, confusion_matrix,
                      exact_match_accuracy)
from .model import Adam, TemporalConvOCR


@dataclass
class Config:
    seed: int = 42
    n_train: int = 5000
    n_val: int = 600
    n_test: int = 1000
    n_long: int = 800
    train_len: tuple = (3, 6)
    long_len: tuple = (7, 9)
    hidden: int = 80
    epochs: int = 24
    batch: int = 128
    lr: float = 5e-3
    beam_width: int = 10


def predict_all(model: TemporalConvOCR, samples: list[Sample],
                beam_width: int = 0) -> list[tuple[int, ...]]:
    preds: list[tuple[int, ...]] = []
    for i in range(0, len(samples), 128):
        chunk = samples[i : i + 128]
        X, _, lengths = make_batch(chunk)
        logits = model.logits(X)
        for b in range(len(chunk)):
            lg = logits[b, : lengths[b]]
            preds.append(beam_search_decode(lg, beam_width) if beam_width
                         else greedy_decode(lg))
    return preds


def evaluate(model, samples, beam_width=0) -> dict:
    refs = [s.word for s in samples]
    hyps = predict_all(model, samples, beam_width)
    return {
        "cer": character_error_rate(refs, hyps),
        "exact_match": exact_match_accuracy(refs, hyps),
        "n": len(samples),
        "hyps": hyps,
    }


def train_ctc(model, train, val, cfg: Config, log=print):
    rng = np.random.default_rng(cfg.seed)
    opt = Adam(model.params, lr=cfg.lr)
    history = {"epoch": [], "train_loss": [], "val_cer": [], "val_exact": []}
    for epoch in range(1, cfg.epochs + 1):
        if epoch in (int(0.62 * cfg.epochs), int(0.85 * cfg.epochs)):
            opt.lr *= 0.4
        order = rng.permutation(len(train))
        total, seen = 0.0, 0
        for i in range(0, len(train), cfg.batch):
            chunk = [train[j] for j in order[i : i + cfg.batch]]
            X, targets, lengths = make_batch(chunk)
            loss, grads = model.loss_and_grads(X, targets, lengths)
            opt.step(model.params, grads)
            total += loss * len(chunk)
            seen += len(chunk)
        val_res = evaluate(model, val)
        history["epoch"].append(epoch)
        history["train_loss"].append(total / seen)
        history["val_cer"].append(val_res["cer"])
        history["val_exact"].append(val_res["exact_match"])
        log(f"epoch {epoch:2d}  loss {total / seen:.4f}  "
            f"val CER {val_res['cer']:.4f}  val exact {val_res['exact_match']:.3f}")
    return history


def _figures(out_dir, history, test_samples, test_hyps, refs, hyps_by_len):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    from .render import find_font

    deva = font_manager.FontProperties(
        fname=find_font("NotoSansDevanagari-Regular.ttf"))
    os.makedirs(out_dir, exist_ok=True)
    paths = []

    # 1. sample strips with predictions (mix of correct + errors first)
    order = sorted(range(len(test_samples)),
                   key=lambda i: test_hyps[i] == test_samples[i].word)
    picks = order[:4] + order[-4:]  # errors first, then correct
    fig, axes = plt.subplots(len(picks), 1, figsize=(9, 1.15 * len(picks)))
    fig.suptitle("Sample test strips (unseen styles) - title: true | predicted",
                 fontsize=12)
    for ax, i in zip(axes, picks):
        s = test_samples[i]
        ax.imshow(s.image, cmap="gray", vmin=0, vmax=255)
        correct = test_hyps[i] == s.word
        ax.set_title(f"{decode(s.word)}  |  {decode(test_hyps[i])}",
                     fontproperties=deva, fontsize=13)
        ax.text(-0.01, 0.5, f"{'OK' if correct else 'ERR'}\n{s.style}",
                transform=ax.transAxes, ha="right", va="center", fontsize=9,
                color="#2ca02c" if correct else "#d62728")
        ax.axis("off")
    fig.tight_layout()
    p = os.path.join(out_dir, "sample_strips.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)

    # 2. training curves
    fig, ax1 = plt.subplots(figsize=(8, 4.2))
    ax1.plot(history["epoch"], history["train_loss"], marker="o", ms=3,
             color="#1f77b4", label="train CTC loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train CTC loss", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(history["epoch"], history["val_cer"], marker="s", ms=3,
             color="#d62728", label="val CER (unseen styles)")
    ax2.plot(history["epoch"], history["val_exact"], marker="^", ms=3,
             color="#2ca02c", label="val exact-match")
    ax2.set_ylabel("val CER / exact-match")
    ax1.set_title("CTC training: loss, validation CER and exact-match")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="center right")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(out_dir, "training_curves.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)

    # 3. CER by length + confusion matrix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6),
                                   gridspec_kw={"width_ratios": [1, 1.35]})
    lengths = sorted(hyps_by_len)
    ax1.bar([str(l) for l in lengths], [hyps_by_len[l] for l in lengths],
            color="#1f77b4")
    ax1.set_xlabel("reference length (characters)")
    ax1.set_ylabel("CER")
    ax1.set_title("CER by word length\n(train lengths 3-6, longer = unseen)")
    ax1.grid(axis="y", alpha=0.3)

    mat = confusion_matrix(refs, test_hyps, len(CHARS)).astype(float)
    row = mat.sum(axis=1, keepdims=True)
    norm = np.divide(mat, row, out=np.zeros_like(mat), where=row > 0)
    im = ax2.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax2.set_xticks(range(len(CHARS)))
    ax2.set_yticks(range(len(CHARS)))
    ax2.set_xticklabels(CHARS, fontproperties=deva, fontsize=9)
    ax2.set_yticklabels(CHARS, fontproperties=deva, fontsize=9)
    ax2.set_xlabel("predicted")
    ax2.set_ylabel("reference")
    ax2.set_title("Per-character confusion (row-normalised, test)")
    fig.colorbar(im, ax=ax2, shrink=0.85)
    fig.tight_layout()
    p = os.path.join(out_dir, "cer_and_confusion.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)
    return paths


def run_experiment(cfg: Config | None = None, root: str = ".", log=print) -> dict:
    cfg = cfg or Config()
    t0 = time.time()
    log("generating synthetic rendered data (train/val/test/long)...")
    train = generate(cfg.n_train, TRAIN_STYLES, cfg.train_len, seed=cfg.seed)
    val = generate(cfg.n_val, TEST_STYLES, cfg.train_len, seed=cfg.seed + 1)
    test = generate(cfg.n_test, TEST_STYLES, cfg.train_len, seed=cfg.seed + 2)
    long_test = generate(cfg.n_long, TEST_STYLES, cfg.long_len, seed=cfg.seed + 3)
    log(f"train styles {[s.name for s in TRAIN_STYLES]}")
    log(f"test  styles {[s.name for s in TEST_STYLES]} (unseen in training)")

    model = TemporalConvOCR(FEATURE_DIM, NUM_CLASSES, hidden=cfg.hidden,
                            seed=cfg.seed)
    log(f"model parameters: {model.num_params():,}")
    history = train_ctc(model, train, val, cfg, log=log)

    test_greedy = evaluate(model, test)
    test_beam = evaluate(model, test, beam_width=cfg.beam_width)
    long_greedy = evaluate(model, long_test)
    long_beam = evaluate(model, long_test, beam_width=cfg.beam_width)

    log("training fixed-segmentation baseline (oracle length)...")
    baseline = FixedSegmentationMLP(len(CHARS), seed=cfg.seed)
    baseline.fit(train)
    base_hyps = [baseline.predict_word(s.image, len(s.word)) for s in test]
    base_refs = [s.word for s in test]
    long_base_hyps = [baseline.predict_word(s.image, len(s.word))
                      for s in long_test]

    refs = [s.word for s in test]
    all_refs = refs + [s.word for s in long_test]
    all_hyps = test_greedy["hyps"] + long_greedy["hyps"]
    per_style = {}
    for style in TEST_STYLES:
        idx = [i for i, s in enumerate(test) if s.style == style.name]
        if idx:
            per_style[style.name] = {
                "cer": character_error_rate([refs[i] for i in idx],
                                            [test_greedy["hyps"][i] for i in idx]),
                "n": len(idx),
            }

    results = {
        "config": {**asdict(cfg), "train_len": list(cfg.train_len),
                    "long_len": list(cfg.long_len)},
        "data": {
            "kind": "synthetic rendered pseudo-words (real Noto Devanagari "
                    "glyphs + augmentation); not handwriting or scanned print",
            "alphabet_size": len(CHARS),
            "alphabet": "".join(CHARS),
            "train_styles": [s.name for s in TRAIN_STYLES],
            "test_styles_unseen": [s.name for s in TEST_STYLES],
        },
        "model_params": model.num_params(),
        "history": history,
        "test_greedy": {k: test_greedy[k] for k in ("cer", "exact_match", "n")},
        "test_beam": {k: test_beam[k] for k in ("cer", "exact_match", "n")},
        "long_test_greedy": {k: long_greedy[k] for k in ("cer", "exact_match", "n")},
        "long_test_beam": {k: long_beam[k] for k in ("cer", "exact_match", "n")},
        "baseline_fixed_segmentation_oracle_length": {
            "test_cer": character_error_rate(base_refs, base_hyps),
            "test_exact_match": exact_match_accuracy(base_refs, base_hyps),
            "long_test_cer": character_error_rate(
                [s.word for s in long_test], long_base_hyps),
        },
        "baseline_blank": {"test_cer": 1.0, "test_exact_match": 0.0},
        "cer_by_length_greedy": {str(k): v for k, v in
                                 cer_by_length(all_refs, all_hyps).items()},
        "per_style_test_cer": per_style,
        "runtime_seconds": round(time.time() - t0, 1),
    }

    os.makedirs(os.path.join(root, "results"), exist_ok=True)
    with open(os.path.join(root, "results", "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    model.save(os.path.join(root, "results", "model.npz"))
    figs = _figures(os.path.join(root, "docs", "images"), history, test,
                    test_greedy["hyps"], refs,
                    cer_by_length(all_refs, all_hyps))
    log(f"figures: {figs}")
    log(json.dumps({k: results[k] for k in
                    ("test_greedy", "test_beam", "long_test_greedy",
                     "baseline_fixed_segmentation_oracle_length")}, indent=2))
    return results


if __name__ == "__main__":
    run_experiment()
