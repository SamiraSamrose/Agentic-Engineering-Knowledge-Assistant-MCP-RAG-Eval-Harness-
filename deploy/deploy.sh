#!/usr/bin/env bash
# Build + deploy to Cloud Run. Usage: PROJECT=my-proj REGION=us-central1 ./deploy/deploy.sh [--public]
set -euo pipefail
: "${PROJECT:?set PROJECT}"; REGION="${REGION:-us-central1}"; SERVICE="${SERVICE:-kassist-mcp}"
REPO="${REPO:-kassist}"; TAG="${TAG:-$(git rev-parse --short HEAD)}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/${SERVICE}:${TAG}"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com \
  aiplatform.googleapis.com firestore.googleapis.com --project "$PROJECT"
gcloud artifacts repositories describe "$REPO" --location "$REGION" --project "$PROJECT" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location "$REGION" --project "$PROJECT"
gcloud builds submit --tag "$IMAGE" --project "$PROJECT" .
AUTH="--no-allow-unauthenticated"; [[ "${1:-}" == "--public" ]] && AUTH="--allow-unauthenticated"
# Service account needs roles/aiplatform.user and roles/datastore.user (create it once; see docs/runbook.md)
gcloud run deploy "$SERVICE" --image "$IMAGE" --project "$PROJECT" --region "$REGION" $AUTH \
  --service-account "kassist-sa@${PROJECT}.iam.gserviceaccount.com" \
  --cpu 2 --memory 2Gi --concurrency 16 --min-instances 1 --max-instances 20 --timeout 60 --cpu-boost \
  --set-env-vars "KA_BACKEND=gemini,GOOGLE_CLOUD_PROJECT=${PROJECT},GOOGLE_CLOUD_LOCATION=${REGION},KA_SINK=firestore,KA_TAU_ANSWER=${KA_TAU_ANSWER:-0.40},KA_TAU_EARLY_EXIT=${KA_TAU_EARLY_EXIT:-0.9}" \
  ${MCP_AUTH_TOKEN:+--set-env-vars "MCP_AUTH_TOKEN=${MCP_AUTH_TOKEN}"}
URL=$(gcloud run services describe "$SERVICE" --region "$REGION" --project "$PROJECT" --format 'value(status.url)')
echo "Deployed: $URL"
python scripts/smoke_test.py "$URL" ${MCP_AUTH_TOKEN:+--token "$MCP_AUTH_TOKEN"} $([[ "$AUTH" == "--no-allow-unauthenticated" ]] && echo --id-token)
