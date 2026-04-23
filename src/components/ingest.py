from kfp.dsl import component, Output, Dataset
from src.config import BASE_IMAGE

@component(
    base_image=BASE_IMAGE,
    packages_to_install=[
        "scikit-learn==1.4.0",
        "pandas==2.2.0",
        "google-cloud-storage==2.14.0"
    ]
)
def ingest_data(
    project_id: str,
    bucket_name: str,
    dataset: Output[Dataset]
):
    from sklearn.datasets import load_wine
    import pandas as pd
    from google.cloud import storage

    wine = load_wine()
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df["target"] = wine.target
    df["target_name"] = [wine.target_names[t] for t in wine.target]

    print(f"Dataset shape: {df.shape}")
    print(f"Clases: {wine.target_names.tolist()}")
    print(df.head())

    local_path = "/tmp/wine_data.csv"
    df.to_csv(local_path, index=False)

    client = storage.Client(project=project_id)
    bucket = client.bucket(bucket_name)
    bucket.blob("data/wine_data.csv").upload_from_filename(local_path)

    with open(dataset.path, "w") as f:
        f.write(f"gs://{bucket_name}/data/wine_data.csv")

    print(f"Datos guardados en gs://{bucket_name}/data/wine_data.csv")