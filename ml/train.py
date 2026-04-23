# =========================
# ml/train.py  — v2
# =========================
"""
Training script for the AI Radio Telescope signal classifier.

Usage
-----
    python -m ml.train          # train and save model
    python -m ml.train --quick  # 100 samples/class, for fast iteration
"""

import argparse
import logging
import sys
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from ml.dataset import create_dataset
from ml.model_utils import save_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

LABELS = ["Noise", "Solar", "RFI", "Solar+RFI"]


def train_model(samples_per_class: int = 300) -> Pipeline:
    log.info("Generating dataset  (%d samples × 4 classes)…", samples_per_class)
    X, y = create_dataset(samples_per_class=samples_per_class)
    log.info("Dataset shape: %s  |  class counts: %s", X.shape, np.bincount(y).tolist())

    # ── train / test split (stratified) ──────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        stratify=y,
        shuffle=True,
        random_state=42,
    )

    # ── model pipeline ────────────────────────────────────────────────────────
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        )),
    ])

    log.info("Training…")
    model.fit(X_train, y_train)

    # ── evaluation ────────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    log.info("Hold-out accuracy: %.4f", acc)
    log.info("\nConfusion matrix:\n%s", confusion_matrix(y_test, y_pred))
    log.info("\nClassification report:\n%s",
             classification_report(y_test, y_pred, target_names=LABELS))

    # ── cross-validation ──────────────────────────────────────────────────────
    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    log.info("5-fold CV: %.4f ± %.4f", scores.mean(), scores.std())

    if acc < 0.80:
        log.warning(
            "Accuracy %.2f%% is below 80%%. Consider increasing samples_per_class.",
            acc * 100,
        )

    save_model(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Use 100 samples/class for a fast test run.")
    args = parser.parse_args()

    n = 100 if args.quick else 300
    train_model(samples_per_class=n)