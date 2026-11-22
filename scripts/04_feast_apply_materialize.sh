#!/usr/bin/env bash
# Deliverable 3: register the feature view / service and materialize online.
set -euo pipefail
cd "$(dirname "$0")/../feature_repo"

feast apply
echo "== registered objects =="
feast entities list
feast feature-views list
feast feature-services list

# The dataset covers 2026-08-01 .. 2026-08-04; bracket it generously.
feast materialize 2026-07-31T00:00:00 2026-08-05T00:00:00
