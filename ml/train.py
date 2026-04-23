# =========================
# FILE: ml/train.py
# =========================
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from ml.dataset import create_dataset
from ml.model_utils import save_model


def train_model():
    print("Generating dataset...")

    X, y = create_dataset(samples_per_class=300)

    print("Dataset shape:", X.shape)
    print("Class distribution:", np.bincount(y))

    # -----------------------------
    # Train/Test Split (Stratified)
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        stratify=y,
        shuffle=True,
        random_state=42
    )

    # -----------------------------
    # Model Pipeline
    # -----------------------------
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=200))
    ])

    print("Training model...")
    model.fit(X_train, y_train)

    print("Evaluating model...")

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("Accuracy:", acc)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # -----------------------------
    # Cross Validation
    # -----------------------------
    scores = cross_val_score(model, X, y, cv=5)
    print("\nCV Accuracy:", scores.mean(), "+/-", scores.std())

    save_model(model)

    return model


if __name__ == "__main__":
    train_model()