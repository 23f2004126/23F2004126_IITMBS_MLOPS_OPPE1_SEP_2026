#!/usr/bin/env bash
# The cloud compute setup, as code rather than as console clicks.
#   BUCKET=... ./scripts/01_gcp_infra.sh <PROJECT_ID>
#
# e2-standard-4 = 4 vCPU / 16 GB. 16 GB is not arbitrary: the Feast
# point-in-time join peaks around 5.3 GB, and an 8 GB machine gets its
# python process OOM-killed part-way through the retrieval.
set -euo pipefail
PROJECT_ID="${1:?usage: $0 <PROJECT_ID>}"
BUCKET="${BUCKET:-mlops-oppe1-23f2004126}"
ZONE="${ZONE:-asia-south1-a}"
REGION="${REGION:-asia-south1}"
VM="${VM:-mlops-oppe1}"
MACHINE="${MACHINE:-e2-standard-4}"

gcloud config set project "$PROJECT_ID"
gcloud services enable compute.googleapis.com storage.googleapis.com

# DVC remote backend.
gcloud storage buckets create "gs://${BUCKET}" \
  --location="$REGION" --uniform-bucket-level-access || echo "bucket already exists"

# Lets GitHub Actions read DVC objects over HTTPS without a service-account key.
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" \
  --member=allUsers --role=roles/storage.objectViewer

# Compute instance. --scopes=cloud-platform is what lets `dvc push` reach the
# bucket using the instance service account, with no key file on disk.
gcloud compute instances create "$VM" \
  --zone="$ZONE" --machine-type="$MACHINE" \
  --image-family=debian-12 --image-project=debian-cloud \
  --boot-disk-size=30GB --boot-disk-type=pd-balanced \
  --scopes=cloud-platform --tags=mlflow \
  || echo "instance already exists -- resize it instead"

# GitHub Actions reaches the MLflow registry on this port.
gcloud compute firewall-rules create allow-mlflow-5000 \
  --allow=tcp:5000 --target-tags=mlflow --source-ranges=0.0.0.0/0 \
  || echo "firewall rule already exists"

gcloud compute instances describe "$VM" --zone="$ZONE" \
  --format='value(networkInterfaces[0].accessConfigs[0].natIP)'
