from kfp.dsl import component, Input, Output, Dataset, Model, Metrics, ClassificationMetrics
from src.config import BASE_IMAGE

@component(
    base_image=BASE_IMAGE,
    packages_to_install=[
        "scikit-learn==1.4.0",
        "pandas==2.2.0",
        "google-cloud-storage==2.14.0"
    ]
)
def evaluate_model(
    project_id: str,
    bucket_name: str,
    test_data: Input[Dataset],
    model_artifact: Input[Model],
    metrics: Output[ClassificationMetrics],
    kpi: Output[Metrics],
    accuracy_threshold: float = 0.85
) -> bool:
    
    import pandas as pd
    from sklearn.metrics import (accuracy_score, classification_report,
                                  confusion_matrix, f1_score)
    from google.cloud import storage
    import pickle

    client = storage.Client(project=project_id)
    bucket_obj = client.bucket(bucket_name)

    bucket_obj.blob("data/test.csv").download_to_filename("/tmp/test.csv")
    bucket_obj.blob("artifacts/model.pkl").download_to_filename("/tmp/model.pkl")

    df = pd.read_csv("/tmp/test.csv")
    X_test = df.drop("target", axis=1)
    y_test = df["target"]

    with open("/tmp/model.pkl", "rb") as f:
        clf = pickle.load(f)

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*40}")
    print(f"RESULTADOS DE EVALUACIÓN")
    print(f"{'='*40}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Clase 0','Clase 1','Clase 2'])}")
    print(f"Umbral: {accuracy_threshold}")
    print(f"Aprobado: {'SÍ' if accuracy >= accuracy_threshold else 'NO'}")

    metrics.log_confusion_matrix(
        ["Clase 0", "Clase 1", "Clase 2"],
        cm.tolist()
    )
    kpi.log_metric("accuracy", round(accuracy, 4))
    kpi.log_metric("f1_score", round(f1, 4))
    kpi.log_metric("threshold", accuracy_threshold)
    kpi.log_metric("approved", int(accuracy >= accuracy_threshold))

    return accuracy >= accuracy_threshold