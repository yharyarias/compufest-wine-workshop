from kfp.dsl import component, Input, Output, Dataset
from src.config import BASE_IMAGE

@component(
    base_image=BASE_IMAGE,
    packages_to_install=[
        "scikit-learn==1.4.0",
        "pandas==2.2.0",
        "google-cloud-storage==2.14.0"
    ]
)
def preprocess_data(
    project_id: str,
    bucket_name: str,
    dataset: Input[Dataset],
    train_data: Output[Dataset],
    test_data: Output[Dataset],
    test_size: float = 0.2,
    random_state: int = 42
):
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from google.cloud import storage
    import pickle

    client = storage.Client(project=project_id)
    bucket_obj = client.bucket(bucket_name)

    local_csv = "/tmp/wine_data.csv"
    bucket_obj.blob("data/wine_data.csv").download_to_filename(local_csv)
    df = pd.read_csv(local_csv)

    feature_cols = [c for c in df.columns if c not in ["target", "target_name"]]
    X = df[feature_cols]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print(f"Train: {X_train_scaled.shape} | Test: {X_test_scaled.shape}")

    # Guardar scaler
    scaler_path = "/tmp/scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    bucket_obj.blob("artifacts/scaler.pkl").upload_from_filename(scaler_path)

    # Guardamos los splits
    train_df = pd.DataFrame(X_train_scaled, columns=feature_cols)
    train_df["target"] = y_train.values
    test_df  = pd.DataFrame(X_test_scaled, columns=feature_cols)
    test_df["target"]  = y_test.values

    train_local, test_local = "/tmp/train.csv", "/tmp/test.csv"
    train_df.to_csv(train_local, index=False)
    test_df.to_csv(test_local,   index=False)

    bucket_obj.blob("data/train.csv").upload_from_filename(train_local)
    bucket_obj.blob("data/test.csv").upload_from_filename(test_local)

    with open(train_data.path, "w") as f: f.write(f"gs://{bucket_name}/data/train.csv")
    with open(test_data.path,  "w") as f: f.write(f"gs://{bucket_name}/data/test.csv")

    print("Preprocesamiento completo")