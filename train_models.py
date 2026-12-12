"""
Speech Emotion Recognition: SVM, Random Forest, 1D-CNN and CNN-LSTM
Input: Aswani's output/feature_dataset.csv
Expected columns: feature_1 ... feature_N, emotion, actor_id, filename (last two optional except emotion)
Run: python train_models.py --csv output/feature_dataset.csv
"""
import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


def split_data(df, feature_cols):
    """Prefer actor-independent splits to reduce speaker leakage."""
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y_text = df["emotion"].astype(str).to_numpy()
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_text)

    if "actor_id" in df.columns and df["actor_id"].notna().all():
        groups = df["actor_id"].astype(str).to_numpy()
        first = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
        train_val_idx, test_idx = next(first.split(X, y, groups))
        second = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
        train_rel, val_rel = next(
            second.split(X[train_val_idx], y[train_val_idx], groups[train_val_idx])
        )
        train_idx = train_val_idx[train_rel]
        val_idx = train_val_idx[val_rel]
        print("Split method: actor-independent (no actor overlap intended).")
    else:
        print("WARNING: actor_id unavailable; using stratified random splits.")
        all_idx = np.arange(len(y))
        train_val_idx, test_idx = train_test_split(
            all_idx, test_size=0.20, random_state=SEED, stratify=y
        )
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=0.20, random_state=SEED,
            stratify=y[train_val_idx]
        )

    return (X[train_idx], y[train_idx], X[val_idx], y[val_idx],
            X[test_idx], y[test_idx], encoder)


def save_evaluation(name, y_true, y_pred, class_names, out_dir):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    report = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )
    (out_dir / f"{name}_classification_report.txt").write_text(report, encoding="utf-8")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted emotion")
    plt.ylabel("Actual emotion")
    plt.tight_layout()
    plt.savefig(out_dir / f"{name}_confusion_matrix.png", dpi=160)
    plt.close()
    print(f"{name}: accuracy={acc:.4f}, precision={p:.4f}, recall={r:.4f}, F1={f1:.4f}")
    return {"model": name, "accuracy": acc, "precision_weighted": p,
            "recall_weighted": r, "f1_weighted": f1}


def train_classical(X_train, y_train, X_test, y_test, class_names, out_dir):
    results = []
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced"))
    ])
    svm.fit(X_train, y_train)
    pred = svm.predict(X_test)
    joblib.dump(svm, out_dir / "svm_model.joblib")
    results.append(save_evaluation("SVM", y_test, pred, class_names, out_dir))

    rf = RandomForestClassifier(
        n_estimators=400, random_state=SEED, class_weight="balanced",
        min_samples_leaf=1, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    joblib.dump(rf, out_dir / "random_forest_model.joblib")
    results.append(save_evaluation("Random_Forest", y_test, pred, class_names, out_dir))
    return results


def train_deep_models(X_train, y_train, X_val, y_val, X_test, y_test,
                      class_names, out_dir, epochs=60):
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models, callbacks
    except ImportError as exc:
        raise SystemExit(
            "TensorFlow is not installed. Install it with: pip install tensorflow"
        ) from exc

    tf.keras.utils.set_random_seed(SEED)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # Each engineered feature is treated as one position in a 1-D feature sequence.
    X_train_seq = X_train_s[..., np.newaxis]
    X_val_seq = X_val_s[..., np.newaxis]
    X_test_seq = X_test_s[..., np.newaxis]
    n_features = X_train_seq.shape[1]
    n_classes = len(class_names)

    common_callbacks = [
        callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=5, min_lr=1e-6)
    ]

    cnn = models.Sequential([
        layers.Input(shape=(n_features, 1)),
        layers.Conv1D(64, 5, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.40),
        layers.Dense(n_classes, activation="softmax")
    ], name="1D_CNN")
    cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                metrics=["accuracy"])
    cnn.fit(X_train_seq, y_train, validation_data=(X_val_seq, y_val),
            epochs=epochs, batch_size=32, callbacks=common_callbacks, verbose=1)
    cnn.save(out_dir / "1d_cnn_model.keras")
    pred = np.argmax(cnn.predict(X_test_seq, verbose=0), axis=1)
    cnn_result = save_evaluation("1D_CNN", y_test, pred, class_names, out_dir)

    cnn_lstm = models.Sequential([
        layers.Input(shape=(n_features, 1)),
        layers.Conv1D(64, 5, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Conv1D(96, 3, padding="same", activation="relu"),
        layers.Dropout(0.25),
        layers.LSTM(64),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.40),
        layers.Dense(n_classes, activation="softmax")
    ], name="CNN_LSTM")
    cnn_lstm.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                     metrics=["accuracy"])
    cnn_lstm.fit(X_train_seq, y_train, validation_data=(X_val_seq, y_val),
                 epochs=epochs, batch_size=32, callbacks=common_callbacks, verbose=1)
    cnn_lstm.save(out_dir / "cnn_lstm_model.keras")
    pred = np.argmax(cnn_lstm.predict(X_test_seq, verbose=0), axis=1)
    lstm_result = save_evaluation("CNN_LSTM", y_test, pred, class_names, out_dir)

    joblib.dump(scaler, out_dir / "deep_learning_feature_scaler.joblib")
    return [cnn_result, lstm_result]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="output/feature_dataset.csv",
                        help="Path to Aswani's feature_dataset.csv")
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cannot find {csv_path}. Copy feature_dataset.csv into output/ "
            "or pass its location with --csv."
        )

    df = pd.read_csv(csv_path)
    if "emotion" not in df.columns:
        raise ValueError("CSV must contain an 'emotion' column.")
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("No feature columns found. Expected feature_1, feature_2, ...")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_cols + ["emotion"]).reset_index(drop=True)
    if len(df) < 20:
        raise ValueError("Dataset has too few valid rows to train and evaluate.")
    print(f"Rows: {len(df)} | Features: {len(feature_cols)}")
    print("Emotion counts:\n", df["emotion"].value_counts())

    X_train, y_train, X_val, y_val, X_test, y_test, encoder = split_data(df, feature_cols)
    class_names = list(encoder.classes_)
    joblib.dump(encoder, out_dir / "label_encoder.joblib")
    (out_dir / "feature_columns.json").write_text(
        json.dumps(feature_cols, indent=2), encoding="utf-8"
    )

    results = train_classical(X_train, y_train, X_test, y_test, class_names, out_dir)
    try:
        results.extend(train_deep_models(
            X_train, y_train, X_val, y_val, X_test, y_test,
            class_names, out_dir, epochs=args.epochs
        ))
    except SystemExit as exc:
        print(f"\nDeep-learning models skipped: {exc}")

    results_df = pd.DataFrame(results).sort_values("f1_weighted", ascending=False)
    results_df.to_csv(out_dir / "model_comparison.csv", index=False)
    print("\nMODEL COMPARISON\n", results_df.to_string(index=False))
    print(f"\nCompleted. Reports and saved models are in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
