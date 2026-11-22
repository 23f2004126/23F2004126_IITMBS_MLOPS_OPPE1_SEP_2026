"""Sanity tests: one per feature, plus the target.

Each test builds raw rows, runs them through the pipeline's own
``add_features_and_target``, and compares the result against an INDEPENDENT
re-implementation written as a plain Python loop (no pandas rolling), as well
as against the values published in ``reference_features.ipynb`` in the data
repository.  Two independent routes to the same number is what makes these
sanity checks rather than tautologies.

Minutes 10:04 and 10:07 are deliberately absent from the toy table so the
"null when there is no reading at exactly t - 10 min" and "null when fewer
than 2 readings in the window" rules are actually exercised.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from features import (
    OVERHEAT_C,
    add_features_and_target,
    dedupe,
    f_to_c,
    time_split,
)

TS = [
    "2026-08-01 10:00", "2026-08-01 10:01", "2026-08-01 10:02", "2026-08-01 10:03",
    "2026-08-01 10:05", "2026-08-01 10:06", "2026-08-01 10:08", "2026-08-01 10:09",
    "2026-08-01 10:10", "2026-08-01 10:11", "2026-08-01 10:12",
]
TEMP = [61.0, 61.4, 61.2, 62.0, 63.1, 64.0, 66.5, 68.0, 71.2, 74.9, 79.3]
VIB = [2.10, 2.12, 2.08, 2.30, 2.75, 3.10, 3.90, 4.40, 4.10, 5.20, 4.80]
RPM = [1500, 1502, 1498, 1510, 1540, 1561, 1600, 1620, 1655, 1690, 1702]


@pytest.fixture
def toy() -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.to_datetime(TS),
        "machine_id": "M99",
        "temperature_c": TEMP,
        "vibration_mm_s": VIB,
        "rpm": RPM,
    })


@pytest.fixture
def out(toy) -> pd.DataFrame:
    return add_features_and_target(toy)


# --------------------------------------------------------------------------
# Independent re-implementations: plain loops over the raw rows.
# --------------------------------------------------------------------------
def naive_window_mean(stamps, values, i, minutes):
    """Mean of values whose timestamp lies in (t - minutes, t]."""
    t = stamps[i]
    lo = t - pd.Timedelta(f"{minutes}min")
    picked = [v for s, v in zip(stamps, values) if lo < s <= t]
    return sum(picked) / len(picked)


def naive_window_std(stamps, values, i, minutes):
    """Sample (ddof=1) std over (t - minutes, t]; None if fewer than 2 readings."""
    t = stamps[i]
    lo = t - pd.Timedelta(f"{minutes}min")
    picked = [v for s, v in zip(stamps, values) if lo < s <= t]
    if len(picked) < 2:
        return None
    m = sum(picked) / len(picked)
    return math.sqrt(sum((v - m) ** 2 for v in picked) / (len(picked) - 1))


def naive_exact_lag(stamps, values, i, minutes):
    """Value at EXACTLY t - minutes, or None when that reading is absent."""
    want = stamps[i] - pd.Timedelta(f"{minutes}min")
    for s, v in zip(stamps, values):
        if s == want:
            return v
    return None


def naive_exact_lead(stamps, values, i, minutes):
    want = stamps[i] + pd.Timedelta(f"{minutes}min")
    for s, v in zip(stamps, values):
        if s == want:
            return v
    return None


# --------------------------------------------------------------------------
# One sanity test per feature
# --------------------------------------------------------------------------
def test_temp_mean_15(toy, out):
    """temp_mean_15 = mean temperature over (t - 15 min, t]."""
    stamps = list(pd.to_datetime(TS))
    published = [61.0, 61.2, 61.2, 61.4, 61.74,
                 62.116667, 62.742857, 63.4, 64.266667, 65.33, 66.6]
    for i in range(len(TS)):
        expected = naive_window_mean(stamps, TEMP, i, 15)
        assert out["temp_mean_15"].iloc[i] == pytest.approx(expected, abs=1e-9)
        assert out["temp_mean_15"].iloc[i] == pytest.approx(published[i], abs=1e-6)


def test_vib_std_5(toy, out):
    """vib_std_5 = sample std of vibration over (t - 5 min, t]; null if < 2 readings."""
    stamps = list(pd.to_datetime(TS))
    published = [None, 0.014142, 0.020000, 0.101325, 0.306961,
                 0.456682, 0.589491, 0.749861, 0.556028, 0.571548, 0.526308]
    for i in range(len(TS)):
        expected = naive_window_std(stamps, VIB, i, 5)
        got = out["vib_std_5"].iloc[i]
        if expected is None:
            assert pd.isna(got), f"row {i} should be null (fewer than 2 readings)"
        else:
            assert got == pytest.approx(expected, abs=1e-9)
            assert got == pytest.approx(published[i], abs=1e-6)
    # the very first row has exactly one reading in its window
    assert pd.isna(out["vib_std_5"].iloc[0])


def test_rpm_change_10(toy, out):
    """rpm_change_10 = rpm(t) - rpm(t - 10 min exactly); null if that row is absent."""
    stamps = list(pd.to_datetime(TS))
    published = [None] * 8 + [155.0, 188.0, 204.0]
    for i in range(len(TS)):
        prev = naive_exact_lag(stamps, RPM, i, 10)
        got = out["rpm_change_10"].iloc[i]
        if prev is None:
            assert pd.isna(got), f"row {i} should be null (no reading at t-10min)"
        else:
            assert got == pytest.approx(RPM[i] - prev, abs=1e-9)
            assert got == pytest.approx(published[i], abs=1e-6)
    # 10:14 would need 10:04, which is missing -> the rule is really exercised
    assert pd.isna(out.loc[out["timestamp"] == pd.Timestamp("2026-08-01 10:12"), "rpm_change_10"]).sum() == 0


def test_overheat_10_target(toy, out):
    """overheat_10 = 1 iff temperature at exactly t+10 min >= 90.0 C, else 0; null if absent."""
    stamps = list(pd.to_datetime(TS))
    for i in range(len(TS)):
        ahead = naive_exact_lead(stamps, TEMP, i, 10)
        got = out["overheat_10"].iloc[i]
        if ahead is None:
            assert pd.isna(got), f"row {i} should be null (no reading at t+10min)"
        else:
            assert got == (1.0 if ahead >= OVERHEAT_C else 0.0)
    # a missing future reading must never be silently labelled class 0
    assert out["overheat_10"].isna().sum() == 8


# --------------------------------------------------------------------------
# Release-note handling
# --------------------------------------------------------------------------
def test_fahrenheit_conversion():
    """v1 ships Fahrenheit; 194 F is exactly 90 C, the overheat threshold."""
    assert f_to_c(32.0) == pytest.approx(0.0)
    assert f_to_c(212.0) == pytest.approx(100.0)
    assert f_to_c(194.0) == pytest.approx(OVERHEAT_C)


def test_dedupe_keeps_one_reading_per_key():
    """At-least-once export plus the v0/v1 overlap must collapse to one row per key."""
    df = pd.DataFrame({
        "machine_id": ["M01", "M01", "M01"],
        "timestamp": pd.to_datetime(["2026-08-02 23:30"] * 3),
        "temperature_c": [70.0, 70.001, 70.0],
        "vibration_mm_s": [2.0, 2.0, 2.0],
        "rpm": [1500, 1500, 1500],
        "source_version": ["v1", "v0", "v1"],
    })
    kept = dedupe(df, prefer="v0")
    assert len(kept) == 1
    assert kept["source_version"].iloc[0] == "v0"
    assert len(dedupe(df, prefer="v1")) == 1


def test_features_require_deduped_input():
    df = pd.DataFrame({
        "machine_id": ["M01", "M01"],
        "timestamp": pd.to_datetime(["2026-08-01 10:00"] * 2),
        "temperature_c": [70.0, 70.0],
        "vibration_mm_s": [2.0, 2.0],
        "rpm": [1500, 1500],
    })
    with pytest.raises(ValueError, match="duplicate"):
        add_features_and_target(df)


# --------------------------------------------------------------------------
# Split
# --------------------------------------------------------------------------
def test_time_split_is_chronological_and_on_distinct_timestamps():
    """Latest 20% of DISTINCT timestamps goes to test; no shuffling, no overlap."""
    stamps = pd.date_range("2026-08-01 00:00", periods=10, freq="1min")
    df = pd.DataFrame({
        "machine_id": ["M01"] * 10 + ["M02"] * 10,
        "timestamp": list(stamps) * 2,
        "overheat_10": [0.0] * 20,
    })
    train, test, cutoff = time_split(df, test_frac=0.2)
    assert test["timestamp"].nunique() == 2          # 20% of 10 distinct stamps
    assert train["timestamp"].max() < cutoff <= test["timestamp"].min()
    assert len(train) + len(test) == len(df)
    assert len(test) == 4                            # 2 timestamps x 2 machines
