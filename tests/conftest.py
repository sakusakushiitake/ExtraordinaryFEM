"""Shared pytest configuration. Keep this module light: it is imported on every run.

Test tiers (see ``[tool.pytest.ini_options]`` in ``pyproject.toml``):

* default run: fast tier, ``-m 'not slow and not perf'``
* ``pytest -m slow``: heavy chamber solves, fine meshes, multi-stage integration
* ``pytest -m perf``: thread-team bitwise checks, scaling and GPU benchmarks
* ``pytest -m ""``: every test

A module-scoped fixture runs in the fast tier if any unmarked test uses it, so
mark every consumer of an expensive fixture ``slow``.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# ``validation`` and ``tests.support`` are imported from the repository root,
# also when pytest is started through the ``pytest`` executable.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def repo_root():
    """Repository root directory."""
    return ROOT
