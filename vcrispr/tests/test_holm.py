"""Holm step-down adjustment used for the paired Wilcoxon tests of ROUND5_DIAGNOSTICS.md."""

from __future__ import annotations

import numpy as np
import pytest

from vcrispr.reporting.diagnostics_r5 import holm_adjust


def test_holm_known_example():
    # Sorted p = 0.005, 0.01, 0.03, 0.04 with multipliers 4, 3, 2, 1 gives 0.02, 0.03, 0.06, 0.04;
    # the running maximum raises the last value to 0.06.
    assert holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_monotone_and_capped():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.0, 1.0, size=200)
    adj = np.asarray(holm_adjust(p))
    order = np.argsort(p, kind="stable")
    assert np.all(np.diff(adj[order]) >= 0.0)
    assert np.all(adj >= p)
    assert np.all(adj <= 1.0)
    assert holm_adjust([0.5, 0.6, 0.7]) == pytest.approx([1.0, 1.0, 1.0])
