from kfp.dsl import component, Input, Output, Dataset, Model
from src.config import BASE_IMAGE

@component(
    base_image=BASE_IMAGE,
    packages_to_install=[
        "scikit-learn==1.4.0",
        "pandas==2.2.0",
        "google-cloud-storage==2.14.0"
    ]
)
def train_model(
    project_id: str,
    bucket_name: str,
    train_data: Input[Dataset],
    model_artifact: Output[Model],
    n_estimators: int = 100,
    max_depth: int = 5,
    random_state: int = 42
):
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from google.cloud import storage
    import pickle, json

    client = storage.Client(project=project_id)
    bucket_obj = client.bucket(bucket_name)

    local_train = "/tmp/train.csv"
    bucket_obj.blob("data/train.csv").download_to_filename(local_train)

    df = pd.read_csv(local_train)
    X_train = df.drop("target", axis=1)
    y_train = df["target"]

    print(f"Entrenando RandomForest: {n_estimators} árboles, max_depth={max_depth}")
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)
    print(f"Train accuracy: {clf.score(X_train, y_train):.4f}")

    model_path = "/tmp/model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(clf, f)

    metadata = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "n_features": X_train.shape[1],
        "classes": clf.classes_.tolist(),
        "feature_importances": dict(zip(
            X_train.columns.tolist(),
            clf.feature_importances_.tolist()
        ))
    }
    meta_path = "/tmp/model_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    bucket_obj.blob("artifacts/model.pkl").upload_from_filename(model_path)
    bucket_obj.blob("artifacts/model_metadata.json").upload_from_filename(meta_path)

    with open(model_artifact.path, "w") as f:
        f.write(f"gs://{bucket_name}/artifacts/model.pkl")

    print(f"Modelo guardado en gs://{bucket_name}/artifacts/")
    sorted_fi = sorted(metadata["feature_importances"].items(), key=lambda x: x[1], reverse=True)
    print("Top 3 features:")
    for feat, imp in sorted_fi[:3]:
        print(f"   {feat}: {imp:.4f}")