"""Stage 1 - build the feature table and labels for one data iteration.

Iteration 1: v0 only.
Iteration 2: v0 + v1, with v1 converted F->C and exactly one reading kept per
             (machine_id, timestamp).

Features are recomputed from scratch for each iteration.  This matters: a
rolling window evaluated on the merged data would pull v1 readings into
windows that end inside the v0 period, so iteration-1 features are NOT just
iteration-2 features filtered down to the v0 date range.

Outputs (paths relative to the repo root):
  feature_repo/data/machine_sensor_features.parquet   <- Feast FileSource
  feature_repo/data/entity_labels_iter<N>.parquet     <- entity df + label
  data/test.csv                                       <- iteration 2 only, DVC-tracked
  reports/prepare_iter<N>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from features import (  # noqa: E402
    FEATURES,
    TARGET,
    add_features_and_target,
    dedupe,
    drop_incomplete,
    load_v0,
    load_v1,
    time_split,
)

ROOT = Path(__file__).resolve().parents[1]


def build(iteration: int, raw_dir: Path, test_frac: float, prefer: str) -> dict:
    v0 = load_v0(str(raw_dir / "machines_v0.csv"))
    raw_counts = {"v0_rows": len(v0)}

    if iteration == 1:
        raw = v0
    elif iteration == 2:
        v1 = load_v1(str(raw_dir / "machines_v1.csv"))
        raw_counts["v1_rows"] = len(v1)
        raw = pd.concat([v0, v1], ignore_index=True)
    else:
        raise ValueError("iteration must be 1 or 2")

    before = len(raw)
    raw = dedupe(raw, prefer=prefer)
    raw_counts["rows_before_dedupe"] = before
    raw_counts["rows_after_dedupe"] = len(raw)
    raw_counts["duplicates_removed"] = before - len(raw)

    full = add_features_and_target(raw)
    complete = drop_incomplete(full)
    raw_counts["rows_with_features_and_target"] = len(complete)
    raw_counts["rows_dropped_incomplete"] = len(full) - len(complete)

    train, test, cutoff = time_split(complete, test_frac=test_frac)

    # ---- Feast FileSource: the feature table, keyed by entity + event time ----
    feats = complete.rename(columns={"timestamp": "event_timestamp"})[
        ["machine_id", "event_timestamp", *FEATURES]
    ].copy()
    feats["created"] = pd.Timestamp("2026-01-01")
    fr_data = ROOT / "feature_repo" / "data"
    fr_data.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(fr_data / "machine_sensor_features.parquet", index=False)

    # ---- entity df + label: what we feed to get_historical_features ----
    labels = complete.rename(columns={"timestamp": "event_timestamp"})[
        ["machine_id", "event_timestamp", TARGET]
    ].copy()
    labels["split"] = (labels["event_timestamp"] >= cutoff).map({True: "test", False: "train"})
    labels.to_parquet(fr_data / f"entity_labels_iter{iteration}.parquet", index=False)

    # ---- iteration-2 test set is the artifact CI evaluates against ----
    if iteration == 2:
        (ROOT / "data").mkdir(parents=True, exist_ok=True)
        test[["machine_id", "timestamp", *FEATURES, TARGET]].to_csv(
            ROOT / "data" / "test.csv", index=False
        )

    summary = {
        "iteration": iteration,
        "overlap_preference": prefer,
        **raw_counts,
        "machines": sorted(complete["machine_id"].unique().tolist()),
        "timestamp_min": str(complete["timestamp"].min()),
        "timestamp_max": str(complete["timestamp"].max()),
        "distinct_timestamps": int(complete["timestamp"].nunique()),
        "split_cutoff": str(cutoff),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_positive_rate": round(float(train[TARGET].mean()), 6),
        "test_positive_rate": round(float(test[TARGET].mean()), 6),
    }
    rep = ROOT / "reports"
    rep.mkdir(exist_ok=True)
    (rep / f"prepare_iter{iteration}.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iteration", type=int, required=True, choices=[1, 2])
    p.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--prefer", default="v0", choices=["v0", "v1"],
                   help="which export wins in the 30-minute v0/v1 overlap")
    a = p.parse_args()
    s = build(a.iteration, Path(a.raw_dir), a.test_frac, a.prefer)
    print(json.dumps(s, indent=2))
