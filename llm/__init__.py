"""LLM-stage pipeline (SFT data, GRPO feedback weighting, response-bank evaluation).

This package sits beside the finite simulation in ``src/`` and only imports from it;
it never modifies it. Modules here are plain Python so they can be unit-tested on a
machine without PyTorch; training and sampling entry points live in ``scripts/``.
"""
