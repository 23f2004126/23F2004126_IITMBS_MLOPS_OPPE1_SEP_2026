#!/usr/bin/env bash
# Pin CI's scikit-learn to the version that trained the model.
# MLflow rebuilds the estimator on load; a version skew between the VM and the
# GitHub runner is a classic "works on my machine" CI failure.
set -euo pipefail
cd "$(dirname "$0")/.."
SKLEARN=$(python -c "import sklearn; print(sklearn.__version__)")
sed -i "s/^scikit-learn==.*/scikit-learn==${SKLEARN}/" requirements-ci.txt
echo "pinned scikit-learn==${SKLEARN}"
grep scikit-learn requirements-ci.txt
