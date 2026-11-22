"""Stage 2 - build training data out of the Feast feature store.

The label travels in the entity dataframe; the three features come back from
the store through the ``overheat_model_v1`` feature service.  Feast's as-of
join only ever looks backward from each entity row's ``event_timestamp``, so
the retrieval is point-in-time correct and cannot leak the future.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from feast import FeatureStore

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["temp_mean_15", "vib_std_5", "rpm_change_10"]
TARGET = "overheat_10"
SERVICE = "overheat_model_v1"


def build(iteration: int, batch_size: int = 10000) -> dict:
    repo = ROOT / "feature_repo"
    entity_df = pd.read_parquet(repo / "data" / f"entity_labels_iter{iteration}.parquet")
    entity_df = entity_df[["machine_id", "event_timestamp", TARGET, "split"]]

    store = FeatureStore(repo_path=str(repo))
    service = store.get_feature_service(SERVICE)

    # The point-in-time join is the memory bottleneck of this pipeline: the
    # file offline store materialises the entity x feature comparison in RAM,
    # which OOMs on ~90k entity rows even with several GB free.  Retrieving in
    # batches keeps peak memory flat and the result is identical, because each
    # entity row's as-of lookup is independent of the others.
    frames = []
    n = len(entity_df)
    for start in range(0, n, batch_size):
        chunk = entity_df.iloc[start : start + batch_size].reset_index(drop=True)
        frames.append(
            store.get_historical_features(entity_df=chunk, features=service).to_df()
        )
        print(f"  retrieved {min(start + batch_size, n)}/{n} entity rows", flush=True)
    training = pd.concat(frames, ignore_index=True)

    before = len(training)
    training = training.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)

    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    train = training[training["split"] == "train"].reset_index(drop=True)
    test = training[training["split"] == "test"].reset_index(drop=True)
    train.to_parquet(out / f"train_iter{iteration}.parquet", index=False)
    test.to_parquet(out / f"test_iter{iteration}.parquet", index=False)

    summary = {
        "iteration": iteration,
        "feature_service": SERVICE,
        "retrieved_rows": before,
        "rows_after_null_drop": len(training),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_positive_rate": round(float(train[TARGET].mean()), 6),
        "test_positive_rate": round(float(test[TARGET].mean()), 6),
        "columns": list(training.columns),
        "batch_size": batch_size,
    }
    (ROOT / "reports" / f"feast_iter{iteration}.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iteration", type=int, required=True, choices=[1, 2])
    p.add_argument("--batch-size", type=int, default=10000,
                   help="entity rows per point-in-time retrieval batch")
    a = p.parse_args()
    print(json.dumps(build(a.iteration, a.batch_size), indent=2))
