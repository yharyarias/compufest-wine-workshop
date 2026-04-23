import sys
sys.path.append("..")

from kfp import dsl
from src.config import PIPELINE_ROOT
from src.components.ingest import ingest_data
from src.components.preprocess import preprocess_data
from src.components.train import train_model
from src.components.evaluate import evaluate_model
from src.components.register import register_model

@dsl.pipeline(
    name="wine-classifier-pipeline",
    description="Pipeline: ingestión → preprocesamiento → entrenamiento → evaluación → registro",
    pipeline_root=PIPELINE_ROOT
)
def wine_ml_pipeline(
    project_id: str,
    region: str,
    bucket_name: str,
    test_size: float = 0.2,
    n_estimators: int = 100,
    max_depth: int = 5,
    accuracy_threshold: float = 0.85,
    model_display_name: str = "wine-classifier"
):
    ingest_task = ingest_data(
        project_id=project_id,
        bucket_name=bucket_name
    ).set_display_name("Ingestión de Datos")

    preprocess_task = preprocess_data(
        project_id=project_id,
        bucket_name=bucket_name,
        dataset=ingest_task.outputs["dataset"],
        test_size=test_size
    ).set_display_name("Preprocesamiento")

    train_task = train_model(
        project_id=project_id,
        bucket_name=bucket_name,
        train_data=preprocess_task.outputs["train_data"],
        n_estimators=n_estimators,
        max_depth=max_depth
    ).set_display_name("Entrenamiento").set_cpu_limit("4").set_memory_limit("8G")

    eval_task = evaluate_model(
        project_id=project_id,
        bucket_name=bucket_name,
        test_data=preprocess_task.outputs["test_data"],
        model_artifact=train_task.outputs["model_artifact"],
        accuracy_threshold=accuracy_threshold
    ).set_display_name("Evaluación")

    register_model(
        project_id=project_id,
        region=region,
        bucket_name=bucket_name,
        model_display_name=model_display_name,
        approved=eval_task.outputs["Output"]
    ).set_display_name("Model Registry")