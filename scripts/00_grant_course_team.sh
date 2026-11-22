#!/usr/bin/env bash
# Deliverable 1: give the MLOps course team read access to the GCP project.
#   ./scripts/00_grant_course_team.sh <PROJECT_ID>
set -euo pipefail
PROJECT_ID="${1:?usage: $0 <PROJECT_ID>}"

for ROLE in roles/viewer roles/container.viewer roles/storage.objectViewer; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="user:da5014_1@study.iitm.ac.in" \
    --role="$ROLE"
done

echo "Granted viewer / container.viewer / storage.objectViewer to the course team."
