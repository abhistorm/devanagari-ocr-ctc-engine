#!/usr/bin/env python3
"""Reproduce the full experiment: data -> train -> evaluate -> figures.

Usage:  python3 scripts/reproduce.py
Requires a Noto Devanagari font on the system (or DEVANAGARI_FONT_DIR set).
Writes results/results.json, results/model.npz and docs/images/*.png.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from devanagari_ocr.experiment import run_experiment

if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run_experiment(root=root)
