#!/usr/bin/env bash
# Deliverable 2, second half: prove either version is restorable from its
# Git-committed pointer file alone.  Deletes the local payloads, then rebuilds
# them from the GCS remote and checks the checksums are unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== checksums before =="
md5sum data/raw/machines_v0.csv data/raw/machines_v1.csv | tee /tmp/dvc_before.txt

echo "== the pointer files are what Git stores =="
cat data/raw/machines_v0.csv.dvc

echo "== deleting the local payloads and clearing the DVC cache =="
rm -f data/raw/machines_v0.csv data/raw/machines_v1.csv
rm -rf .dvc/cache
ls -la data/raw/ || true

echo "== restoring from the remote with dvc pull =="
dvc pull

echo "== checksums after =="
md5sum data/raw/machines_v0.csv data/raw/machines_v1.csv | tee /tmp/dvc_after.txt

diff /tmp/dvc_before.txt /tmp/dvc_after.txt \
  && echo "RESTORE VERIFIED: checksums identical" \
  || { echo "MISMATCH"; exit 1; }

echo "== pointer history =="
git log --oneline -- data/raw/machines_v0.csv.dvc data/raw/machines_v1.csv.dvc || true
dvc status
