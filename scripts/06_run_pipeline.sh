#!/usr/bin/env bash
# End-to-end pipeline: both data iterations through Feast into MLflow.
#   MLFLOW_TRACKING_URI=http://127.0.0.1:5000 ./scripts/06_run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"

for IT in 1 2; do
  echo "########## iteration ${IT} ##########"
  python src/prepare.py --iteration "$IT"
  ( cd feature_repo && feast apply )
  python src/feast_build.py --iteration "$IT"
done

# The online store only needs materializing once the final feature table exists.
( cd feature_repo && feast materialize 2026-07-31T00:00:00 2026-08-05T00:00:00 )

echo "########## tuning sweep + registry promotion ##########"
python src/train.py --iterations 1,2

echo "########## version the test set CI evaluates against ##########"
dvc add data/test.csv
dvc push -r gcsremote

echo "########## local check of the CI evaluation path ##########"
python src/evaluate.py

echo "DONE. Reports:"; ls -la reports/
