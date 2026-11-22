"""Stage 4 - what CI runs: load the champion, score the DVC-tracked test set.

Loads ``models:/overheat-predictor@champion`` from the MLflow registry, scores
``data/test.csv`` (fetched with ``dvc pull``), writes class-1 precision /
recall / F1 plus a confusion-matrix plot, and renders the markdown report that
``cml comment create`` posts on the pull request.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["temp_mean_15", "vib_std_5", "rpm_change_10"]
TARGET = "overheat_10"
MODEL_URI = "models:/overheat-predictor@champion"


def main(test_csv: Path, out_dir: Path) -> dict:
    tracking = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(tracking)
    print(f"tracking uri : {tracking}")
    print(f"model uri    : {MODEL_URI}")

    model = mlflow.sklearn.load_model(MODEL_URI)

    df = pd.read_csv(test_csv)
    X, y = df[FEATURES], df[TARGET].astype(int)
    pred = model.predict(X)

    metrics = {
        "precision_1": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall_1": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "f1_1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "test_rows": int(len(df)),
        "positives_in_test": int(y.sum()),
        "positive_rate": round(float(y.mean()), 6),
        "model_uri": MODEL_URI,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ci_metrics.json").write_text(json.dumps(metrics, indent=2))

    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay(cm, display_labels=["normal", "overheat"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title("overheat-predictor@champion")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=130)

    tn, fp, fn, tp = cm.ravel()
    report = f"""## Champion evaluation on the DVC-tracked test set

Model: `{MODEL_URI}`

| Class-1 metric | Value |
|---|---|
| Precision | {metrics['precision_1']:.4f} |
| Recall | {metrics['recall_1']:.4f} |
| F1 | {metrics['f1_1']:.4f} |

Test rows: **{metrics['test_rows']}** · positives: **{metrics['positives_in_test']}** \
(**{metrics['positive_rate']:.2%}** of rows)

Confusion matrix: TN={tn} · FP={fp} · FN={fn} · TP={tp}

Accuracy is not reported on its own: overheating is rare, so a
predict-everything-normal model would score ~{1 - metrics['positive_rate']:.1%}
while never warning the maintenance team once.

![confusion matrix](reports/confusion_matrix.png)
"""
    (out_dir / "report.md").write_text(report)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-csv", default=str(ROOT / "data" / "test.csv"))
    p.add_argument("--out-dir", default=str(ROOT / "reports"))
    a = p.parse_args()
    print(json.dumps(main(Path(a.test_csv), Path(a.out_dir)), indent=2))
