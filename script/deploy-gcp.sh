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

BUILD_ID="$(gcloud builds submit --tag "${IMAGE_URI}" --async --format='value(id)' .)"

if [[ -z "${BUILD_ID}" ]]; then
  echo "Cloud Build was not created"
  exit 1
fi

echo "Cloud Build ID: ${BUILD_ID}"
while true; do
  BUILD_STATUS="$(gcloud builds describe "${BUILD_ID}" --format='value(status)')"
  echo "Cloud Build status: ${BUILD_STATUS}"

  case "${BUILD_STATUS}" in
    SUCCESS)
      break
      ;;
    FAILURE|INTERNAL_ERROR|TIMEOUT|CANCELLED|EXPIRED)
      echo "Cloud Build failed with status: ${BUILD_STATUS}"
      exit 1
      ;;
  esac

  sleep 15
done

gcloud run deploy "${SERVICE_NAME}" \
  --image "${IMAGE_URI}" \
  --region "${REGION}" \
  --platform managed \
  --port 8080 \
  --allow-unauthenticated \
  --quiet
