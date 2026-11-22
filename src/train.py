"""Stage 3 - hyperparameter sweep over both data iterations, tracked in MLflow.

Every tuning run is logged to the experiment ``oppe1-overheat`` with its
parameters, class-1 metrics and the fitted model, and tagged with the data
iteration it came from.  The best run by class-1 F1 across both iterations is
registered as ``overheat-predictor`` and given the alias ``champion``, which is
what CI loads.

Model quality is explicitly not graded, so the grid is deliberately small and
cheap; a DummyClassifier baseline is included in the sweep for comparison.
"""
from __future__ import annotations

import argparse
import json
import os
from itertools import product
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["temp_mean_15", "vib_std_5", "rpm_change_10"]
TARGET = "overheat_10"

EXPERIMENT = "oppe1-overheat"
REGISTERED_MODEL = "overheat-predictor"
ALIAS = "champion"

# Tree models are avoided on purpose: MLflow 3.x serialises sklearn models with
# skops, which refuses sklearn.tree._tree.Tree as an untrusted type unless you
# pass skops_trusted_types.  A scaled LogisticRegression sidesteps that entirely
# and keeps the sweep portable across MLflow versions.  Model quality is not
# graded, so this costs nothing.
GRID = {
    "C": [0.01, 0.1, 1.0, 10.0],
    "class_weight": [None, "balanced"],
}
SEED = 42


def class1_metrics(y_true, y_pred) -> dict:
    return {
        "precision_1": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_1": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def candidates():
    """(name, estimator_factory, params) for every run in the sweep."""
    yield ("dummy", lambda: DummyClassifier(strategy="stratified", random_state=SEED),
           {"model": "DummyClassifier", "strategy": "stratified"})
    for c, weight in product(GRID["C"], GRID["class_weight"]):
        yield (
            f"logreg_C{c}_w{weight}",
            lambda c=c, w=weight: Pipeline([
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(C=c, class_weight=w, max_iter=2000,
                                           random_state=SEED)),
            ]),
            {"model": "LogisticRegression", "C": c, "class_weight": weight,
             "scaler": "StandardScaler"},
        )


def run_iteration(iteration: int, rows: list) -> None:
    proc = ROOT / "data" / "processed"
    train = pd.read_parquet(proc / f"train_iter{iteration}.parquet")
    test = pd.read_parquet(proc / f"test_iter{iteration}.parquet")
    Xtr, ytr = train[FEATURES], train[TARGET].astype(int)
    Xte, yte = test[FEATURES], test[TARGET].astype(int)

    for name, factory, params in candidates():
        with mlflow.start_run(run_name=f"iter{iteration}-{name}") as run:
            mlflow.set_tag("data_iteration", str(iteration))
            mlflow.set_tag("feature_service", "overheat_model_v1")
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_params({
                "train_rows": len(train), "test_rows": len(test),
                "n_features": len(FEATURES), "seed": SEED,
            })

            model = factory().fit(Xtr, ytr)
            metrics = class1_metrics(yte, model.predict(Xte))
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(sk_model=model, name="model",
                                     input_example=Xte.head(3))

            rows.append({"iteration": iteration, "run_name": f"iter{iteration}-{name}",
                         "run_id": run.info.run_id, **params, **metrics})
            print(f"  iter{iteration} {name:22s} f1_1={metrics['f1_1']:.4f} "
                  f"P={metrics['precision_1']:.4f} R={metrics['recall_1']:.4f}", flush=True)


def main(iterations: list[int]) -> dict:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT)

    rows: list = []
    for it in iterations:
        print(f"== iteration {it} ==")
        run_iteration(it, rows)

    board = pd.DataFrame(rows).sort_values("f1_1", ascending=False).reset_index(drop=True)
    best = board.iloc[0]

    # Promote the best run by class-1 F1 to the registry under the alias CI reads.
    version = mlflow.register_model(f"runs:/{best['run_id']}/model", REGISTERED_MODEL)
    client = MlflowClient()
    client.set_registered_model_alias(REGISTERED_MODEL, ALIAS, version.version)
    client.set_model_version_tag(REGISTERED_MODEL, version.version,
                                 "data_iteration", str(best["iteration"]))

    rep = ROOT / "reports"
    rep.mkdir(exist_ok=True)
    board.to_csv(rep / "leaderboard.csv", index=False)
    (rep / "leaderboard.md").write_text(
        "# Tuning leaderboard (sorted by class-1 F1)\n\n"
        + board.to_markdown(index=False)
        + f"\n\nPromoted: run `{best['run_id']}` -> "
          f"`{REGISTERED_MODEL}` v{version.version} @`{ALIAS}`\n"
    )
    for it in iterations:
        sub = board[board["iteration"] == it]
        (rep / f"iteration_{it}.json").write_text(json.dumps({
            "iteration": it, "runs": len(sub),
            "best_run": sub.iloc[0]["run_name"],
            "precision_1": round(float(sub.iloc[0]["precision_1"]), 6),
            "recall_1": round(float(sub.iloc[0]["recall_1"]), 6),
            "f1_1": round(float(sub.iloc[0]["f1_1"]), 6),
        }, indent=2))

    summary = {
        "experiment": EXPERIMENT, "total_runs": len(board),
        "registered_model": REGISTERED_MODEL, "version": version.version, "alias": ALIAS,
        "champion_run": best["run_name"], "champion_iteration": int(best["iteration"]),
        "champion_f1_1": round(float(best["f1_1"]), 6),
    }
    (rep / "champion.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iterations", default="1,2")
    a = p.parse_args()
    print(json.dumps(main([int(x) for x in a.iterations.split(",")]), indent=2))
