# Wine ML Pipeline — Vertex AI + KFP

Pipeline de clasificación end-to-end desplegada en Vertex AI Pipelines usando Kubeflow Pipelines SDK v2.

## Estructura
wine-ml-pipeline/
├── notebooks/   -> Ejecución paso a paso (para el taller)
├── src/         -> Código fuente de componentes
├── pipeline/    -> Definición y runner de la pipeline
└── requirements.txt

## Setup rápido
1. Edita `src/config.py` con tu PROJECT_ID y BUCKET_NAME
2. Instala dependencias: `pip install -r requirements.txt`
3. Crea el bucket: `gsutil mb -l us-central1 gs://TU-BUCKET`
4. Ejecuta: `python pipeline/runner.py`

## Pasos de la Pipeline
| Paso | Componente       | Qué hace                          |
|------|------------------|-----------------------------------|
| 1    | ingest_data      | Carga Wine dataset → GCS          |
| 2    | preprocess_data  | Scaling + train/test split        |
| 3    | train_model      | RandomForest → guarda modelo      |
| 4    | evaluate_model   | Métricas + Confusion Matrix       |
| 5    | register_model   | Sube a Vertex AI Model Registry   |