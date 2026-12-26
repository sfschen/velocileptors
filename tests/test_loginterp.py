"""Tests for logarithmic interpolation and extrapolation."""

from pathlib import Path

import numpy as np
import pytest

from velocileptors.Utils.loginterp import loginterp
from velocileptors.Utils.pnw_dst import pnw_dst


@pytest.mark.parametrize("side", ["left", "right", "both"])
@pytest.mark.parametrize("sign", [1, -1])
def test_zero_boundaries(side, sign):
    """Exclude zero-valued extrapolation boundaries."""
    x = np.geomspace(1e-4, 10, 100)
    y = sign * x**-1.5

    if side in ("left", "both"):
        y[:2] = 0.0
    if side in ("right", "both"):
        y[-2:] = 0.0

    keep = y != 0
    expected = loginterp(x[keep], y[keep])(x)

    with np.errstate(divide="raise", invalid="raise"):
        actual = loginterp(x, y)(x)

    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("sign", [1, -1])
def test_nonzero_input(sign):
    """Preserve interpolation of nonzero samples."""
    x = np.geomspace(1e-4, 10, 100)
    y = sign * x**-1.5

    np.testing.assert_allclose(loginterp(x, y)(x), y)


def test_all_zero_input():
    """Reject entirely zero-valued inputs."""
    x = np.geomspace(1e-4, 10, 100)

    with pytest.raises(ValueError):
        loginterp(x, np.zeros_like(x))


def test_no_stable_boundaries():
    """Reject inputs without consecutive same-sign samples."""
    x = np.geomspace(1e-4, 10, 100)
    y = (-1.0)**np.arange(x.size)

    with pytest.raises(ValueError):
        loginterp(x, y)


def test_no_wiggle_spectrum():
    """Extrapolate a zero-padded no-wiggle spectrum."""
    path = Path(__file__).resolve().parents[1] / "notebooks/pk.dat"
    k, p = np.loadtxt(path, unpack=True)

    knw, pnw = pnw_dst(k, p)
    assert np.any(pnw == 0)

    with np.errstate(divide="raise", invalid="raise"):
        result = loginterp(knw, pnw)(knw)

    assert np.all(np.isfinite(result))
    assert np.all(result > 0)

    valid = pnw > 0
    np.testing.assert_allclose(result[valid], pnw[valid])
