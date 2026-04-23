# =========================
# FILE: ml/model_utils.py
# =========================
import joblib

MODEL_PATH = "ml/radio_model.pkl"


def save_model(model):
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved at {MODEL_PATH}")


def load_model():
    return joblib.load(MODEL_PATH)