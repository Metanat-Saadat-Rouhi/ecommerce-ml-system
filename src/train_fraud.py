from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = Path("models/fraud_pipeline.joblib")
DATA_PATH = Path("data/fraud_transactions.csv")
RNG = np.random.default_rng(42)


def generate_synthetic_fraud_data(n_samples: int = 8000) -> pd.DataFrame:
    countries = np.array(["DE", "FR", "NL", "US", "GB", "TR", "BR"])
    devices = np.array(["mobile", "desktop", "tablet"])
    channels = np.array(["web", "app", "partner"])
    card_types = np.array(["debit", "credit", "prepaid"])

    amount = np.clip(RNG.gamma(shape=2.5, scale=80.0, size=n_samples), 1, 5000)
    account_age_days = RNG.integers(1, 3650, size=n_samples)
    transactions_last_24h = RNG.poisson(lam=2.0, size=n_samples)
    chargebacks_last_12m = RNG.poisson(lam=0.2, size=n_samples)
    distance_from_home_km = np.clip(RNG.gamma(shape=2.0, scale=15.0, size=n_samples), 0, 3000)
    hour_of_day = RNG.integers(0, 24, size=n_samples)
    is_international = RNG.integers(0, 2, size=n_samples)
    country = RNG.choice(countries, size=n_samples, p=[0.22, 0.16, 0.12, 0.18, 0.12, 0.10, 0.10])
    device = RNG.choice(devices, size=n_samples, p=[0.58, 0.30, 0.12])
    channel = RNG.choice(channels, size=n_samples, p=[0.55, 0.35, 0.10])
    card_type = RNG.choice(card_types, size=n_samples, p=[0.52, 0.42, 0.06])
    email_age_days = np.clip(account_age_days + RNG.integers(-300, 100, size=n_samples), 0, None)
    has_vpn = RNG.integers(0, 2, size=n_samples)
    failed_logins_last_7d = RNG.poisson(lam=1.0, size=n_samples)

    risk = (
        0.0012 * amount
        + 0.55 * is_international
        + 0.18 * transactions_last_24h
        + 0.65 * chargebacks_last_12m
        + 0.00045 * distance_from_home_km
        + 0.45 * has_vpn
        + 0.22 * failed_logins_last_7d
        + 0.35 * (channel == "partner").astype(float)
        + 0.25 * (card_type == "prepaid").astype(float)
        + 0.20 * ((hour_of_day <= 5) | (hour_of_day >= 23)).astype(float)
        - 0.0004 * account_age_days
        - 0.0005 * email_age_days
    )

    logits = risk - 2.3
    fraud_prob = 1 / (1 + np.exp(-logits))
    is_fraud = RNG.binomial(1, np.clip(fraud_prob, 0.001, 0.98))

    df = pd.DataFrame(
        {
            "amount": amount.round(2),
            "account_age_days": account_age_days,
            "transactions_last_24h": transactions_last_24h,
            "chargebacks_last_12m": chargebacks_last_12m,
            "distance_from_home_km": distance_from_home_km.round(2),
            "hour_of_day": hour_of_day,
            "is_international": is_international,
            "country": country,
            "device": device,
            "channel": channel,
            "card_type": card_type,
            "email_age_days": email_age_days,
            "has_vpn": has_vpn,
            "failed_logins_last_7d": failed_logins_last_7d,
            "is_fraud": is_fraud,
        }
    )
    return df


def train_and_save(df: pd.DataFrame) -> None:
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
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

    model = RandomForestClassifier(
        n_estimators=220,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]

    print("=== Fraud Model Metrics ===")
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, probs):.4f}")
    print(classification_report(y_test, preds))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved fraud model to {MODEL_PATH}")
    print(f"Saved synthetic fraud data to {DATA_PATH}")


if __name__ == "__main__":
    data = generate_synthetic_fraud_data()
    train_and_save(data)
