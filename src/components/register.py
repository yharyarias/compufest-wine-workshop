from kfp.dsl import component
from src.config import BASE_IMAGE

@component(
    base_image=BASE_IMAGE,
    packages_to_install=["google-cloud-aiplatform==1.51.0"]
)
def register_model(
    project_id: str,
    region: str,
    bucket_name: str,
    model_display_name: str = "wine-classifier",
    approved: bool = True
):
    """Registra el modelo en Vertex AI Model Registry si fue aprobado."""
    from google.cloud import aiplatform

    if not approved:
        print("Modelo NO aprobado — omitiendo registro.")
        return

    aiplatform.init(project=project_id, location=region)
    print(f"Registrando '{model_display_name}'...")

    model = aiplatform.Model.upload(
        display_name=model_display_name,
        artifact_uri=f"gs://{bucket_name}/artifacts/",
        serving_container_image_uri=(
            "us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-4:latest"
        ),
        labels={
            "framework": "sklearn",
            "algorithm": "random-forest",
            "dataset": "wine",
            "taller": "vertex-ai-pipelines"
        }
    )

    print(f"Modelo registrado!")
    print(f"Nombre: {model.display_name}")
    print(f"ID: {model.name}")
    print(f"Versión: {model.version_id}")