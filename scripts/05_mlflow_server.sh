#!/usr/bin/env bash
# Start the MLflow tracking + registry server.
#
# --serve-artifacts proxies model artifacts through the same HTTP port, so CI
# needs exactly one thing reachable (this port) rather than HTTP plus GCS
# credentials.  The backend store and artifacts live OUTSIDE the repo on
# purpose: binary execution artifacts must not be committed.
set -euo pipefail
MLFLOW_HOME="${MLFLOW_HOME:-$HOME/mlflow}"
mkdir -p "$MLFLOW_HOME/artifacts"

IP=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip)
nohup mlflow server \
  --backend-store-uri "sqlite:///${MLFLOW_HOME}/mlflow.db" \
  --artifacts-destination "${MLFLOW_HOME}/artifacts" \
  --serve-artifacts --host 0.0.0.0 --port 5000 --allowed-hosts "${IP}:5000,${IP},localhost:5000" \
  > "$HOME/mlflow.log" 2>&1 &

sleep 20
curl -s -o /dev/null -w "MLflow health: HTTP %{http_code}\n" http://127.0.0.1:5000/health
IP=$(curl -s -H "Metadata-Flavor: Google" \
  http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip || true)
echo "MLflow UI:   http://${IP}:5000"
echo "Set this as the GitHub repo variable MLFLOW_TRACKING_URI: http://${IP}:5000"
