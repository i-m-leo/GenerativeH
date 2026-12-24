"""Pytest configuration auto-marking `tests/dft/` and `tests/hamiltonian/` suites.

Run only DFT tests (when modifying `src/generative_h/dft/`):
    pytest tests/dft
    # or: pytest -m dft

Run only Hamiltonian / equivariance / physics tests:
    pytest tests/hamiltonian
    # or: pytest -m hamiltonian
"""

from __future__ import annotations

from pathlib import Path

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    del config
    for item in items:
        parts = Path(str(item.fspath)).parts
        if "dft" in parts:
            item.add_marker(pytest.mark.dft)
        elif "hamiltonian" in parts:
            item.add_marker(pytest.mark.hamiltonian)
