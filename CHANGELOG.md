# Changelog

## 1.0.0 (2026-11-24)

First public release, accompanying the paper under review.

- Notebook `CODE_VERSION = "2026-11-24-final"`, estimator code hash `97550a627971c013`.
- Published results of run `e89f6761511f` (Google Colab, L4 GPU, 23 November 2026) in `results/`.
- Scripts to verify the published numbers, answer the competency questions, rebuild all paper
  figures and run the pipeline outside Colab. Tests and continuous integration.

### Difference from the code of the published run

- `05_theory.py`, Result 2: the NumPy fallback used when PyTorch is not installed drew identical
  errors for every meter (a new generator with the same seed per call). It now uses one generator
  for all error sources. The published run used PyTorch and is not affected; the estimator code and
  its hash are unchanged.
