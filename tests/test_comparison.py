"""Validation statistics of o2gpu-analyze (Welch's t-test via scipy, verdicts, report)."""
import math
from dataclasses import asdict

import numpy as np
import pytest

from O2GPU_autotuner import analyze

# ---------------------------------------------------------------- Welch wiring

def test_welch_matches_textbook_formula():
    from scipy.stats import t
    rng = np.random.default_rng(0)
    a = rng.normal(100, 2, 6)
    b = rng.normal(97, 5, 9)
    diff, lo, hi, p, df = analyze.welch(a, b, 0.95)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    se = math.sqrt(va + vb)
    expected_df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    assert diff == pytest.approx(a.mean() - b.mean())
    assert df == pytest.approx(expected_df)
    assert (lo, hi) == pytest.approx((diff - t.ppf(0.975, expected_df) * se, diff + t.ppf(0.975, expected_df) * se))
    assert p == pytest.approx(2 * t.sf(abs(diff / se), expected_df))


def test_welch_sign_convention():
    # gain = default - optimized: positive when the optimized run is faster
    diff, lo, hi, _, _ = analyze.welch([10.0, 11.0, 10.5], [5.0, 5.5, 6.0])
    assert diff > 0 and lo > 0 and hi > lo


# ---------------------------------------------------------------- compare / verdicts

def test_clear_improvement():
    c = analyze.compare([100.0, 101.0, 99.5, 100.5, 100.2], [90.0, 90.5, 89.8, 90.2, 90.1])
    assert c.verdict == analyze.IMPROVEMENT
    assert c.gain_ci_low > 0 and c.gain == pytest.approx(c.mean_default - c.mean_optimized)
    assert c.speedup == pytest.approx(c.mean_default / c.mean_optimized)
    assert c.improvement_ci_low_pct < c.improvement_pct < c.improvement_ci_high_pct
    assert c.p_value < 1e-6


def test_clear_slowdown():
    c = analyze.compare([90.0, 90.5, 89.8, 90.2], [100.0, 101.0, 99.5, 100.5])
    assert c.verdict == analyze.SLOWDOWN and c.gain_ci_high < 0


def test_noise_is_not_an_improvement():
    # Single-run comparisons used to report these as "SUCCESS".
    c = analyze.compare([100.0, 104.0, 98.0, 103.0], [99.0, 103.5, 97.0, 101.0])
    assert c.verdict == analyze.NO_DIFFERENCE
    assert c.gain_ci_low < 0 < c.gain_ci_high


def test_insufficient_samples():
    c = analyze.compare([100.0], [90.0])
    assert c.verdict == analyze.INSUFFICIENT
    assert c.gain == 10.0 and math.isnan(c.gain_ci_low) and math.isnan(c.p_value)
    assert "--repeats" in analyze.format_report(c)


def test_constant_samples():
    same = analyze.compare([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    assert same.verdict == analyze.NO_DIFFERENCE and same.p_value == 1.0
    better = analyze.compare([5.0, 5.0], [4.0, 4.0])
    assert better.verdict == analyze.IMPROVEMENT and (better.gain_ci_low, better.gain_ci_high) == (1.0, 1.0)


def test_empty_samples_rejected():
    with pytest.raises(ValueError):
        analyze.compare([], [1.0])


def test_confidence_level_widens_interval():
    d, o = [100.0, 102.0, 99.0, 101.0], [98.0, 99.5, 97.0, 99.0]
    c90 = analyze.compare(d, o, confidence=0.90)
    c99 = analyze.compare(d, o, confidence=0.99)
    assert c99.gain_ci_low < c90.gain_ci_low and c99.gain_ci_high > c90.gain_ci_high


def test_interval_coverage():
    """The 95% interval must contain the true difference ~95% of the time (n=5, unequal variances)."""
    rng = np.random.default_rng(42)
    n_sim, hits = 1000, 0
    for _ in range(n_sim):
        c = analyze.compare(rng.normal(100, 1, 5), rng.normal(95, 3, 5), confidence=0.95)
        hits += c.gain_ci_low <= 5.0 <= c.gain_ci_high
    assert 0.93 <= hits / n_sim <= 0.97


def test_report_and_dict():
    c = analyze.compare([100.0, 101.0, 99.0], [90.0, 91.0, 89.0])
    report = analyze.format_report(c)
    assert "IMPROVEMENT" in report and "95% CI" in report and "Welch" in report
    d = asdict(c)
    assert d["verdict"] == analyze.IMPROVEMENT and d["n_default"] == 3
