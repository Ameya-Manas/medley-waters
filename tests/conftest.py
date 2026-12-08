"""Shared test setup.

The neural tabular models (SPEC M) join auto mode by default. They are slow on a CPU,
so the other test modules run auto mode without them; tests/test_neural.py turns them
back on where it checks them.
"""
import os

os.environ.setdefault("MW_NEURAL", "off")


import pytest  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _fresh_ray_per_module():
    """Shut Ray down after each test module (SPEC CI-5). Otherwise Serve replicas, jobs or
    actors a module leaves behind keep holding CPUs, and a later module's Ray Data job
    waits for them forever (seen with test_rag's parallel indexing in a full run)."""
    yield
    import ray

    if ray.is_initialized():
        ray.shutdown()
