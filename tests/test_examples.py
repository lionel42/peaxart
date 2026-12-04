"""End-to-end checks on the example domains of ``data/examples`` (slow: ``pytest -m slow``)."""

from pathlib import Path

import pytest

import peaxart as px
from peaxart.io import load_domain

EXAMPLES = Path(__file__).parents[1] / "data" / "examples"

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def methylhexanes_mz043():
    d = load_domain(EXAMPLES / "methylhexanes_mz043.npz")
    return px.extract_domain(d["intensity"], d["rt"], d["mz"], d["sigma"], d["alpha"], x=d["x"], dt=d["dt"])


def near(peaks, mz, tol=0.004):
    return peaks[(peaks["mz"] - mz).abs() < tol]


def test_methylhexanes_coelution_split(methylhexanes_mz043):
    # 2- and 3-methylhexane, 2.9 s apart: one peak for the rt peak detection
    main = near(methylhexanes_mz043, 43.054)
    assert sorted(main["rt"]) == pytest.approx([1823.3, 1826.2], abs=0.15)


@pytest.mark.parametrize("mz", [43.107, 43.123])
def test_methylhexanes_ringing_peaks_found(methylhexanes_mz043, mz):
    # ringing of the C3H7+ peak (+0.053 and +0.070 m/z, ~5e-4 of it): weak, and their
    # per-scan areas have one outlier at the apex scan of C3H7+ (rt_outlier_k)
    peaks = near(methylhexanes_mz043, mz)
    assert len(peaks) >= 1
    assert peaks["rt"].between(1822.5, 1827.0).all()
    assert (peaks["sn"] > 5).all()


# HCFC-141b just before CFC-11 (260914.1023.air.1): CCl2F+ 100.936 of HCFC-141b (~600 per scan,
# 1671.0 s) and the same ion of CFC-11 (~50 000, 1677.1 s), valley ~90 at 1673 s
CCL2F = 100.9355


@pytest.fixture(scope="module")
def hcfc141b_mz101():
    return load_domain(EXAMPLES / "hcfc141b_mz101.npz")


def extract_window(d, rt_start, rt_stop):
    s = (d["rt"] >= rt_start) & (d["rt"] <= rt_stop)
    return px.extract_domain(d["intensity"][s], d["rt"][s], d["mz"][s], d["sigma"], d["alpha"], x=d["x"], dt=d["dt"])


def test_hcfc141b_ccl2f_alone(hcfc141b_mz101):
    # a window with HCFC-141b only (1671 +- 2.5 s)
    peaks = near(extract_window(hcfc141b_mz101, 1668.5, 1673.5), CCL2F)
    assert peaks["rt"].tolist() == pytest.approx([1671.0], abs=0.15)


def test_hcfc141b_cfc11_found(hcfc141b_mz101):
    peaks = near(extract_window(hcfc141b_mz101, 1665.0, 1685.0), CCL2F)
    assert (peaks["rt"] - 1677.1).abs().min() < 0.15


@pytest.mark.xfail(
    strict=True,
    reason="the small peak is lost next to the big one: (1666.5, 1675.5): the front of CFC-11 (apex outside "
    "the window) is fitted, not significant and dropped; the refit with HCFC-141b alone lifts the constant "
    "baseline, is worse than a straight line and the whole window is rejected. (1665, 1685): the peak shape "
    "misses the long CFC-11 tail, the baseline goes up (967 +- 610) and HCFC-141b, fitted broad and low, is "
    "not significant. Same with linear / exponential backgrounds.",
)
@pytest.mark.parametrize("window", [(1666.5, 1675.5), (1665.0, 1685.0)], ids=["front-in-window", "all-of-cfc11"])
def test_hcfc141b_ccl2f_next_to_cfc11(hcfc141b_mz101, window):
    peaks = near(extract_window(hcfc141b_mz101, *window), CCL2F)
    alone = near(extract_window(hcfc141b_mz101, 1668.5, 1673.5), CCL2F)
    found = peaks[(peaks["rt"] - 1671.0).abs() < 0.3]
    assert len(found) == 1
    assert found["area"].iloc[0] == pytest.approx(alone["area"].iloc[0], rel=0.2)
