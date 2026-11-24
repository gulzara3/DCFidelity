"""The published results reproduce every headline number of the paper."""
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("verify_results", REPO / "scripts" / "verify_results.py")
vr = importlib.util.module_from_spec(spec); spec.loader.exec_module(vr)

CHECKS = list(vr.checks(REPO / "results"))


@pytest.mark.parametrize("item,what,value,paper,tol", CHECKS, ids=[c[1] for c in CHECKS])
def test_headline_number(item, what, value, paper, tol):
    assert abs(float(value) - paper) <= tol + 1e-12, f"{what} ({item}): {value} vs paper {paper}"
