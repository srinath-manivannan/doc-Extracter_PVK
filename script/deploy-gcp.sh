#!/usr/bin/env bash
set -euo pipefail

: "${GCP_PROJECT_ID:?Missing GCP_PROJECT_ID}"

SERVICE_NAME="${NAME:-${SERVICE_NAME:-docextract-api}}"
REGION="${GCP_REGION:-${REGION:-asia-south1}}"
IMAGE_NAME="${IMAGE_NAME:-${SERVICE_NAME}}"
COMMIT_SHA="${CI_COMMIT_SHORT_SHA:-latest}"
IMAGE_URI="gcr.io/${GCP_PROJECT_ID}/${IMAGE_NAME}:${COMMIT_SHA}"

echo "Deploying ${SERVICE_NAME} to project ${GCP_PROJECT_ID} in ${REGION}"
echo "Image: ${IMAGE_URI}"

gcloud builds submit --tag "${IMAGE_URI}" --suppress-logs .

gcloud run deploy "${SERVICE_NAME}" \
  --image "${IMAGE_URI}" \
  --region "${REGION}" \
  --platform managed \
  --port 8080 \
  --allow-unauthenticated \
  --quiet
