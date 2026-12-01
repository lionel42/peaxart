"""The chromatogram fit (:func:`peaxart.fit_chromatogram`) on real chromatograms.

What the fit should return on each chromatogram of ``data/chromatograms`` is the table ``cases.toml`` (see it, and
``python tests/chromatogram_cases.py --report / --plot DIR``): :func:`test_expectation` checks each row. Below, the
checks that are not "these peaks": the cases themselves (why the old fit failed), the added seeds, the background
slope, the tail bound, the reproducibility under rounding.
"""

from __future__ import annotations

import numpy as np
import pytest
from chromatogram_cases import OLD, evaluate, expectations, fit, fit_file, in_window, load

import peaxart as px


@pytest.mark.parametrize("expectation", [
    pytest.param(e, id=e.id, marks=[pytest.mark.xfail(strict=True, reason=e.reason)] if e.status == "xfail" else [])
    for e in expectations()])
def test_expectation(expectation):
    result = evaluate(expectation)
    assert not result.failures, "\n".join(result.failures)


def window(case):
    return case["source"]["group_window"]


# --- missed narrow peak: the largest peak of the group is not detected; found by the added seeds --------------------


def test_missed_narrow_peak_seeded():
    case = load("missed_narrow_peak_mz055")
    assert np.abs(case["rt"] - 1664.91).min() > 3  # not detected
    seeds, _, _ = px.added_seeds(case["t"], case["y"], case["rt"], case["start"], case["stop"])
    assert np.abs(seeds - 1664.91).min() < 0.1
    assert in_window(fit_file(case["name"]), window(case))["added"].sum() == 1  # the peak at 1664.9 s


# --- small peaks on a sloping background -----------------------------------------------------------------------


def test_sloped_background():
    case = load("sloped_background_mz028")
    lo, hi = window(case)
    y = case["y"][(case["t"] >= lo) & (case["t"] <= hi)]
    assert y[:20].mean() > 3 * y[-20:].mean()  # the background falls across the window
    for background in ("linear", "exponential", None):
        fitted = in_window(fit_file(case["name"], **({} if background is None else {"background": background})),
                           window(case))
        assert (fitted["baseline_slope"] < 0).all(), background


# --- broad hump: wider than the old sigma bounds -----------------------------------------------------------------


def test_broad_hump_sigma():
    case = load("broad_hump_mz040")
    expected = px.config.ExtractionConfig().rt_sigma_at(1250.0)  # ~0.6 s
    # broader than the old upper bound
    assert in_window(fit_file(case["name"]), window(case))["rt_sigma"].max() > 2 * expected


# --- unstable fit: m/z 39, 1641-1664 s -------------------------------------------------------------------------
#
# Without the seeds, the rise of the flank of the undetected 1664.9 s peak at the window end is explained by the
# tailing of the last two peaks, which trades with the position / height of the third: two nearby solutions
# (tailing ~0 / ~0 and ~0.37 / ~0.92), and the fit stops at the iteration limit (100) between them, so the last
# bits of the data (or of a sum: memory alignment, after other fits in the same process) decided the result: up to
# 20 % on a height or area, ~8 % on their sum. Stopping at the limit gives no warning.

UNSTABLE = "unstable_fit_mz039"
UNSTABLE_RT = [1646.24, 1657.37, 1661.83]


def _unstable_group(fitted, case):
    return fitted[np.isin(fitted["peak"], np.flatnonzero((case["rt"] > 1640) & (case["rt"] < 1660)))]


def _perturbed(case, eps):
    return case["y"] * (1 + eps * np.sin(np.arange(len(case["y"]))))


def test_unstable_fit_without_seeds():
    """The case: without the seeds, three peaks at the same rts and about the same total area, whatever the
    last bits, but their heights / areas depend on them (more than 1 %)."""
    case = load(UNSTABLE)
    assert case["source"]["mass"] == 39
    groups = [_unstable_group(fit(case, _perturbed(case, eps), **OLD), case) for eps in (0.0, 1e-15, 1e-13)]
    for group in groups:
        assert len(group) == 3
        np.testing.assert_allclose(group["rt"], UNSTABLE_RT, atol=0.1)
    areas = [g["area"].sum() for g in groups]
    assert max(areas) / min(areas) < 1.1
    spread = max(np.abs(g["area"].to_numpy() / groups[0]["area"].to_numpy() - 1).max() for g in groups)
    assert spread > 0.01


def test_unstable_fit_reproducible():
    case = load(UNSTABLE)
    reference = _unstable_group(fit(case), case)
    for eps in (1e-15, 1e-13):
        group = _unstable_group(fit(case, _perturbed(case, eps)), case)
        # the fit before the seeds moved them by up to 20 %; the EMG fit by 0.15 % (a sigma, at 1e-13)
        np.testing.assert_allclose(group[["height", "area", "rt_sigma"]], reference[["height", "area", "rt_sigma"]],
                                   rtol=5e-3)
    assert len(reference) == 3
    np.testing.assert_allclose(reference["rt"], UNSTABLE_RT, atol=0.1)


# --- truncated window: the group window ends on the flank of the next (undetected) peak ---------------------------

TRUNCATED_RT = [1646.25, 1657.41]


def _truncated_peaks(case):
    return [int(np.argmin(np.abs(case["rt"] - rt))) for rt in TRUNCATED_RT]


def test_truncated_window_without_seeds():
    """The case, without the seeds: the window of the group ends on the flank of the next peak; its peaks
    are not fitted, the others are."""
    case = load("truncated_window_mz040")
    assert case["source"]["mass"] == 40
    peaks = _truncated_peaks(case)
    [(members, lo, hi)] = [g for g in px.overlapping_groups(case["rt"], case["start"], case["stop"])
                           if set(g[0]) & set(peaks)]
    assert sorted(members.tolist()) == peaks
    y = case["y"][(case["t"] >= lo) & (case["t"] <= hi)]
    assert y[-1] > 0.3 * y.max()  # cut on the flank of the next peak
    assert case["prominence"][peaks].min() > 1000  # clear peaks
    fitted = fit(case, **OLD)
    assert not np.isin(peaks, fitted["peak"]).any()
    assert np.isin([peaks[0] - 1, peaks[-1] + 1], fitted["peak"]).all()  # the neighbouring groups are fitted


def test_truncated_window_detected_peaks_fitted():
    """With the seeds, the fitted peaks at the detected rts are those of the detected peaks (not added ones)."""
    case = load("truncated_window_mz040")
    fitted = fit_file(case["name"])
    for peak, rt in zip(_truncated_peaks(case), TRUNCATED_RT, strict=True):
        mine = fitted[fitted["peak"] == peak]
        assert len(mine) >= 1 and np.abs(mine["rt"] - rt).min() < 0.3


# --- strongly tailing peaks: the EMG at its tail bound ---------------------------------------------------------


@pytest.mark.parametrize("name", ["tailing_water_mz019", "tailing_water_mz020", "tailing_acetone_mz043",
                                  "tailing_acetone_mz058"])
def test_tailing_at_bound(name):
    case = load(name)
    fitted = in_window(fit_file(name, sigma_from_detection=True), window(case))
    assert fitted.loc[fitted["height"].idxmax(), "rt_tailing"] > 2.99  # at ExpModGaussian.tail_bounds
