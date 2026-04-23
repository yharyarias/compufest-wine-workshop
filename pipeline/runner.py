import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from kfp import compiler
import google.cloud.aiplatform as aip
from src.config import (
    PROJECT_ID, REGION, BUCKET_NAME,
    PIPELINE_FILE, PIPELINE_ROOT,
    MODEL_DISPLAY_NAME, ACCURACY_THRESHOLD,
    N_ESTIMATORS, MAX_DEPTH, TEST_SIZE
)
from pipeline.pipeline import wine_ml_pipeline

def compile_pipeline():
    compiler.Compiler().compile(
        pipeline_func=wine_ml_pipeline,
        package_path=PIPELINE_FILE
    )
    print(f"Pipeline compilada → {PIPELINE_FILE}")

def run_pipeline():
    aip.init(project=PROJECT_ID, location=REGION)

    job = aip.PipelineJob(
        display_name="wine-classifier-taller",
        template_path=PIPELINE_FILE,
        pipeline_root=PIPELINE_ROOT,
        parameter_values={
            "project_id":          PROJECT_ID,
            "region":              REGION,
            "bucket_name":         BUCKET_NAME,
            "n_estimators":        N_ESTIMATORS,
            "max_depth":           MAX_DEPTH,
            "accuracy_threshold":  ACCURACY_THRESHOLD,
            "model_display_name":  MODEL_DISPLAY_NAME,
        },
        enable_caching=True,
        labels={"taller": "vertex-ai-kubeflow"}
    )

    job.submit()
    print(f"Pipeline lanzada")
    print(f"Vertex AI -> Pipelines -> Pipeline runs -> wine-classifier-taller")

if __name__ == "__main__":
    compile_pipeline()
    run_pipeline()