
import pandas as pd
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    GroupShuffleSplit
)
from sklearn.preprocessing import LabelEncoder, StandardScaler


def prepare_data(csv_path):

    # Load extracted feature dataset
    df = pd.read_csv(csv_path)

    # Check required emotion column
    if "emotion" not in df.columns:
        raise ValueError("Emotion column not found!")

    # Select extracted audio features
    feature_columns = [
        col for col in df.columns
        if col.startswith("feature_")
    ]

    if not feature_columns:
        raise ValueError("No feature columns found!")

    # Handle missing and infinite values
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(
        subset=feature_columns + ["emotion"]
    )

    # Separate input and output
    X = df[feature_columns].values
    y = df["emotion"].astype(str).values

    # Encode emotion labels
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    # Split dataset
    if "actor_id" in df.columns and df["actor_id"].notna().all():

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.20,
            random_state=42
        )

        train_idx, test_idx = next(
            splitter.split(
                X, y, groups=df["actor_id"].astype(str)
            )
        )

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

    # Feature scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Dataset preprocessing completed!")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Number of features:", X_train.shape[1])
    print("Emotion classes:", encoder.classes_)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        encoder,
        scaler
    )
