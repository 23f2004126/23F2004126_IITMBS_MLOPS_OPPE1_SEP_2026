#!/usr/bin/env bash
# Deliverable 2: track both data versions in DVC with GCS as the remote.
#   BUCKET=... ./scripts/02_dvc_init_push.sh
set -euo pipefail
BUCKET="${BUCKET:-mlops-oppe1-23f2004126}"
cd "$(dirname "$0")/.."

[ -d .dvc ] || dvc init

# Default remote: gs:// via the instance service account (read-write).
dvc remote add -d -f gcsremote "gs://${BUCKET}/dvcstore"
# Second remote: the same objects over public HTTPS, so CI needs no key.
dvc remote add -f gcshttp "https://storage.googleapis.com/${BUCKET}/dvcstore"

# Two distinct snapshots, each restorable from its own committed pointer file.
dvc add data/raw/machines_v0.csv
dvc add data/raw/machines_v1.csv

dvc push -r gcsremote
dvc remote list
echo
echo "Pointer files to commit:"
ls -la data/raw/*.dvc .dvc/config
