from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

MODEL_PATH = Path("models/recommender_bundle.joblib")


class RecommenderService:
    def __init__(self, model_path: Path = MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Recommender bundle not found at {model_path}. Run `python -m src.train_all` first."
            )
        bundle = joblib.load(model_path)
        self.preprocessor = bundle["preprocessor"]
        self.catalog = bundle["catalog"]
        self.product_matrix = bundle["product_matrix"]

    def recommend(self, payload: dict, top_k: int = 3) -> list[dict]:
        frame = pd.DataFrame([payload])
        user_vector = self.preprocessor.transform(frame)
        similarities = cosine_similarity(user_vector, self.product_matrix)[0]
        top_idx = similarities.argsort()[::-1][:top_k]

        rows = self.catalog.iloc[top_idx].copy()
        rows["score"] = similarities[top_idx]
        rows["score"] = rows["score"].round(4)
        return rows[["product_id", "product_name", "category", "price", "score"]].to_dict(orient="records")
