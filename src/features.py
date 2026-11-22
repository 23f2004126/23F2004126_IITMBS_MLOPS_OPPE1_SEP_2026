"""Feature engineering for the OPPE-1 machine-overheating predictor.

Definitions are taken verbatim from the problem statement and the worked
example in ``reference_features.ipynb`` of the data repository:

  temp_mean_15   mean of ``temperature_c`` over readings in (t - 15 min, t]
  vib_std_5      sample std of ``vibration_mm_s`` over (t - 5 min, t];
                 null when fewer than 2 readings fall in the window
  rpm_change_10  ``rpm`` at t minus ``rpm`` at EXACTLY t - 10 min;
                 null when there is no reading at t - 10 min
  overheat_10    1 when ``temperature_c`` at EXACTLY t + 10 min >= 90.0, else 0;
                 null (and therefore dropped) when there is no reading at t + 10 min

All windows are per machine, time-based, and look backward only.  The data is
not sorted and minutes are missing, so every computation is done on a
per-machine DatetimeIndex rather than on row offsets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["machine_id", "timestamp"]
FEATURES = ["temp_mean_15", "vib_std_5", "rpm_change_10"]
TARGET = "overheat_10"

TEMP_WINDOW = "15min"
VIB_WINDOW = "5min"
RPM_LAG = pd.Timedelta(minutes=10)
HORIZON = pd.Timedelta(minutes=10)
OVERHEAT_C = 90.0


def f_to_c(f: pd.Series | float) -> pd.Series | float:
    """Fahrenheit -> Celsius."""
    return (f - 32.0) * 5.0 / 9.0


def load_v0(path: str) -> pd.DataFrame:
    """v0 export: temperature already in degrees Celsius."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["source_version"] = "v0"
    return df[KEY + ["temperature_c", "vibration_mm_s", "rpm", "source_version"]]


def load_v1(path: str) -> pd.DataFrame:
    """v1 export: firmware reports Fahrenheit in ``temperature_f``; convert to C."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["temperature_c"] = f_to_c(df["temperature_f"])
    df["source_version"] = "v1"
    return df[KEY + ["temperature_c", "vibration_mm_s", "rpm", "source_version"]]


def dedupe(df: pd.DataFrame, prefer: str = "v0") -> pd.DataFrame:
    """Collapse to exactly one reading per (machine_id, timestamp).

    The v1 release notes warn about an at-least-once export (the same reading
    written more than once) and about a 30-minute overlap with v0.  ``prefer``
    decides which export wins in the overlap.  Default ``v0``: those rows are
    native Celsius, so they carry no F->C rounding.  The two agree to within
    0.0022 C anyway, and vibration/rpm are identical.
    """
    if "source_version" in df.columns:
        order = {prefer: 0}
        df = df.assign(_pref=df["source_version"].map(lambda v: order.get(v, 1)))
        df = df.sort_values(KEY + ["_pref"]).drop(columns="_pref")
    else:
        df = df.sort_values(KEY)
    return df.drop_duplicates(subset=KEY, keep="first").reset_index(drop=True)


def _features_one_machine(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("timestamp").set_index("timestamp")

    g["temp_mean_15"] = g["temperature_c"].rolling(TEMP_WINDOW).mean()
    g["vib_std_5"] = g["vibration_mm_s"].rolling(VIB_WINDOW, min_periods=2).std()

    rpm_lagged = g["rpm"].reindex(g.index - RPM_LAG).to_numpy(dtype="float64")
    g["rpm_change_10"] = g["rpm"].to_numpy(dtype="float64") - rpm_lagged

    temp_ahead = g["temperature_c"].reindex(g.index + HORIZON).to_numpy(dtype="float64")
    g["temp_t_plus_10"] = temp_ahead
    # np.nan >= 90 is False, so mask the missing-future rows explicitly instead
    # of silently labelling them class 0.
    g[TARGET] = np.where(np.isnan(temp_ahead), np.nan, (temp_ahead >= OVERHEAT_C) * 1.0)

    return g.reset_index()


def add_features_and_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add the three features and the target, per machine.

    Requires a unique (machine_id, timestamp) index -- run ``dedupe`` first.
    """
    if df.duplicated(subset=KEY).any():
        raise ValueError("duplicate (machine_id, timestamp) rows; call dedupe() first")
    parts = [_features_one_machine(g) for _, g in df.groupby("machine_id", sort=True)]
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(KEY).reset_index(drop=True)


def drop_incomplete(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with any null feature or a missing target, per the statement."""
    return df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)


def time_split(df: pd.DataFrame, test_frac: float = 0.2):
    """Chronological split: the latest ``test_frac`` of DISTINCT timestamps is test.

    The statement splits on timestamps, not on rows, so the cut is computed on
    the sorted unique timestamp values and never shuffles.
    """
    stamps = np.sort(df["timestamp"].unique())
    n_test = int(round(len(stamps) * test_frac))
    if n_test < 1:
        raise ValueError("test_frac too small for the number of distinct timestamps")
    cutoff = stamps[len(stamps) - n_test]
    train = df[df["timestamp"] < cutoff].reset_index(drop=True)
    test = df[df["timestamp"] >= cutoff].reset_index(drop=True)
    return train, test, pd.Timestamp(cutoff)
