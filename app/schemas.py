from pydantic import BaseModel, Field


class FraudRequest(BaseModel):
    amount: float = Field(..., gt=0)
    account_age_days: int = Field(..., ge=0)
    transactions_last_24h: int = Field(..., ge=0)
    chargebacks_last_12m: int = Field(..., ge=0)
    distance_from_home_km: float = Field(..., ge=0)
    hour_of_day: int = Field(..., ge=0, le=23)
    is_international: int = Field(..., ge=0, le=1)
    country: str
    device: str
    channel: str
    card_type: str
    email_age_days: int = Field(..., ge=0)
    has_vpn: int = Field(..., ge=0, le=1)
    failed_logins_last_7d: int = Field(..., ge=0)


class FraudResponse(BaseModel):
    prediction: int
    prediction_label: str
    probability: float


class RecommendRequest(BaseModel):
    age: int = Field(..., ge=16, le=100)
    avg_order_value: float = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    days_since_last_purchase: int = Field(..., ge=0)
    preferred_category: str
    device_type: str
    country: str
    price_sensitivity: str
    favorite_tag: str


class RecommendationItem(BaseModel):
    product_id: str
    product_name: str
    category: str
    price: float
    score: float


class RecommendResponse(BaseModel):
    recommendations: list[RecommendationItem]


class HealthResponse(BaseModel):
    status: str
