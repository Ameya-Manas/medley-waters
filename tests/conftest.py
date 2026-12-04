"""Shared test setup.

The neural tabular models (SPEC M) join auto mode by default. They are slow on a CPU,
so the other test modules run auto mode without them; tests/test_neural.py turns them
back on where it checks them.
"""
import os

os.environ.setdefault("MW_NEURAL", "off")
