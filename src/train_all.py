from src.train_fraud import generate_synthetic_fraud_data, train_and_save as train_fraud
from src.train_recommender import build_catalog, fit_and_save_bundle


if __name__ == "__main__":
    fraud_df = generate_synthetic_fraud_data()
    train_fraud(fraud_df)

    catalog = build_catalog()
    fit_and_save_bundle(catalog)

    print("\nAll models trained successfully.")
