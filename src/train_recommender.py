from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = Path("models/recommender_bundle.joblib")
CATALOG_PATH = Path("data/product_catalog.csv")
RNG = np.random.default_rng(123)


def build_catalog() -> pd.DataFrame:
    products = [
        ("P100", "Wireless Headphones", "electronics", 149.0, "mid", "audio"),
        ("P101", "Gaming Mouse", "electronics", 59.0, "entry", "gaming"),
        ("P102", "Mechanical Keyboard", "electronics", 129.0, "mid", "gaming"),
        ("P103", "Smart Watch", "electronics", 199.0, "premium", "wearables"),
        ("P104", "Yoga Mat", "sports", 35.0, "entry", "fitness"),
        ("P105", "Running Shoes", "sports", 120.0, "mid", "fitness"),
        ("P106", "Office Chair", "home", 230.0, "premium", "furniture"),
        ("P107", "Desk Lamp", "home", 45.0, "entry", "lighting"),
        ("P108", "Coffee Machine", "home", 175.0, "premium", "kitchen"),
        ("P109", "Blender", "home", 80.0, "mid", "kitchen"),
        ("P110", "Skin Care Set", "beauty", 68.0, "mid", "personal_care"),
        ("P111", "Hair Dryer", "beauty", 89.0, "mid", "personal_care"),
        ("P112", "Winter Jacket", "fashion", 160.0, "premium", "apparel"),
        ("P113", "Sneakers", "fashion", 95.0, "mid", "apparel"),
        ("P114", "Backpack", "fashion", 70.0, "mid", "accessories"),
        ("P115", "Cookbook", "books", 28.0, "entry", "reading"),
        ("P116", "Sci-Fi Novel", "books", 18.0, "entry", "reading"),
        ("P117", "Tablet", "electronics", 320.0, "premium", "mobile"),
    ]
    return pd.DataFrame(products, columns=["product_id", "product_name", "category", "price", "price_band", "interest_tag"])


def build_preprocessor() -> ColumnTransformer:
    categorical_cols = ["preferred_category", "device_type", "country", "price_sensitivity", "favorite_tag"]
    numeric_cols = ["age", "avg_order_value", "orders_last_90d", "days_since_last_purchase"]
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )


def fit_and_save_bundle(catalog: pd.DataFrame) -> None:
    preprocessor = build_preprocessor()

    product_feature_rows = pd.DataFrame(
        {
            "age": RNG.integers(20, 50, size=len(catalog)),
            "avg_order_value": catalog["price"].values,
            "orders_last_90d": RNG.integers(1, 6, size=len(catalog)),
            "days_since_last_purchase": RNG.integers(7, 45, size=len(catalog)),
            "preferred_category": catalog["category"].values,
            "device_type": RNG.choice(["mobile", "desktop"], size=len(catalog), p=[0.65, 0.35]),
            "country": RNG.choice(["DE", "FR", "NL", "US", "GB"], size=len(catalog)),
            "price_sensitivity": catalog["price_band"].map({"entry": "high", "mid": "medium", "premium": "low"}).values,
            "favorite_tag": catalog["interest_tag"].values,
        }
    )

    product_matrix = preprocessor.fit_transform(product_feature_rows)

    bundle = {
        "preprocessor": preprocessor,
        "catalog": catalog,
        "product_matrix": product_matrix,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    catalog.to_csv(CATALOG_PATH, index=False)
    print(f"Saved recommender bundle to {MODEL_PATH}")
    print(f"Saved catalog to {CATALOG_PATH}")


if __name__ == "__main__":
    catalog = build_catalog()
    fit_and_save_bundle(catalog)
