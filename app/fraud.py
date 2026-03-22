from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path("models/fraud_pipeline.joblib")


class FraudService:
    def __init__(self, model_path: Path = MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Fraud model not found at {model_path}. Run `python -m src.train_all` first."
            )
        self.pipeline = joblib.load(model_path)

    def predict(self, payload: dict) -> dict:
        frame = pd.DataFrame([payload])
        probability = float(self.pipeline.predict_proba(frame)[0][1])
        prediction = int(probability >= 0.5)
        return {
            "prediction": prediction,
            "prediction_label": "Fraud" if prediction == 1 else "Legit",
            "probability": round(probability, 4),
        }
