from fastapi import FastAPI, HTTPException

from app.fraud import FraudService
from app.recommender import RecommenderService
from app.schemas import (
    FraudRequest,
    FraudResponse,
    HealthResponse,
    RecommendRequest,
    RecommendResponse,
)

app = FastAPI(
    title="E-commerce ML System",
    version="1.0.0",
    description="Fraud detection + product recommendation with benchmark-ready API.",
)

fraud_service = None
recommender_service = None


@app.on_event("startup")
def startup_event() -> None:
    global fraud_service, recommender_service
    fraud_service = FraudService()
    recommender_service = RecommenderService()


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "message": "E-commerce ML System API",
        "routes": ["/health", "/fraud/predict", "/recommend"],
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/fraud/predict", response_model=FraudResponse, tags=["fraud"])
def predict_fraud(request: FraudRequest) -> FraudResponse:
    try:
        result = fraud_service.predict(request.model_dump())
        return FraudResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Fraud inference failed: {exc}")


@app.post("/recommend", response_model=RecommendResponse, tags=["recommendation"])
def recommend_products(request: RecommendRequest) -> RecommendResponse:
    try:
        recs = recommender_service.recommend(request.model_dump(), top_k=3)
        return RecommendResponse(recommendations=recs)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {exc}")
