PROJECT_ID    = "project-72c2eaa7-8301-475a-9ac"
REGION        = "us-central1"
BUCKET_NAME   = "bucket-compufest-1"
# ────────────────────────────────────────────────────────────────

BUCKET_URI = f"gs://{BUCKET_NAME}"
PIPELINE_ROOT = f"{BUCKET_URI}/pipeline_root"
PIPELINE_FILE = "pipeline/wine_pipeline.yaml"
BASE_IMAGE = "python:3.10-slim"

MODEL_DISPLAY_NAME = "wine-classifier"
ACCURACY_THRESHOLD = 0.85
N_ESTIMATORS = 100
MAX_DEPTH = 5
TEST_SIZE = 0.2
RANDOM_STATE = 42