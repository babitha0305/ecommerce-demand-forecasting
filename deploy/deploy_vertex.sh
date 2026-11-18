#!/usr/bin/env bash
# Build the serving image, register it in Vertex AI Model Registry and deploy to an endpoint.
# Needs: gcloud auth, a GCP project with Vertex AI + Artifact Registry enabled, and artifacts/model.joblib (run `python -m edf.run` first).
set -euo pipefail
PROJECT=${PROJECT:?set PROJECT}; REGION=${REGION:-europe-west2}; REPO=${REPO:-ml}
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$REPO/demand-forecast:$(date +%Y%m%d-%H%M)"

gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location "$REGION"
gcloud builds submit --tag "$IMAGE" --config <(printf 'steps:\n- name: gcr.io/cloud-builders/docker\n  args: [build, -f, deploy/Dockerfile, -t, %s, .]\nimages: [%s]\n' "$IMAGE" "$IMAGE") .

MODEL_ID=$(gcloud ai models upload --region "$REGION" --display-name demand-forecast \
  --container-image-uri "$IMAGE" --container-health-route /health --container-predict-route /predict \
  --container-ports 8080 --format 'value(model)')
ENDPOINT=$(gcloud ai endpoints create --region "$REGION" --display-name demand-forecast --format 'value(name)')
gcloud ai endpoints deploy-model "$ENDPOINT" --region "$REGION" --model "$MODEL_ID" \
  --display-name demand-forecast --machine-type n1-standard-2 --min-replica-count 1 --max-replica-count 1
echo "Deployed. Test with:"
echo "gcloud ai endpoints predict $ENDPOINT --region $REGION --json-request <(echo '{\"instances\":[{\"stock_code\":\"85123A\"}]}')"
echo "Undeploy when done to stop billing: gcloud ai endpoints undeploy-model $ENDPOINT --region $REGION --deployed-model-id <id>"
