
from fastapi import FastAPI
import joblib
from pathlib import Path

app = FastAPI(
    title="ShopSense API",
    description="Backend API for the ShopSense e-commerce platform",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to ShopSense API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "Healthy"
    }

# Project model directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models"

# Load saved models
churn_model = joblib.load(
    MODEL_PATH / "customer_churn_logistic.pkl"
)

sentiment_model = joblib.load(
    MODEL_PATH / "sentiment_model.pkl"
)

sentiment_vectorizer = joblib.load(
    MODEL_PATH / "sentiment_vectorizer.pkl"
)
from pydantic import BaseModel

# Customer input structure
class CustomerData(BaseModel):
    Recency: float
    Frequency: float
    Monetary: float


# Churn prediction endpoint
@app.post("/predict/churn")
def predict_churn(data: CustomerData):

    customer = [[
        data.Recency,
        data.Frequency,
        data.Monetary
    ]]

    prediction = churn_model.predict(customer)[0]

    return {
        "churn_prediction": int(prediction),
        "result": "Likely to Purchase Again" if prediction == 1
                  else "Unlikely to Purchase Again"
    }


# Review input structure
class ReviewData(BaseModel):
    review: str


# Sentiment prediction endpoint
@app.post("/predict/sentiment")
def predict_sentiment(data: ReviewData):

    review_vector = sentiment_vectorizer.transform(
        [data.review]
    )

    prediction = sentiment_model.predict(review_vector)[0]

    return {
        "sentiment": "Positive" if prediction == 1 else "Negative"
    }
