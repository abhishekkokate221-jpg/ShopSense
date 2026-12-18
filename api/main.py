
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
    Average_Order_Value: float
    Purchase_Diversity: int
# Repeat-purchase prediction endpoint
@app.post("/predict/repeat-purchase")
def predict_repeat_purchase(data: CustomerData):

    customer = [[
        data.Recency,
        data.Frequency,
        data.Monetary,
        data.Average_Order_Value,
        data.Purchase_Diversity
    ]]

    prediction = churn_model.predict(customer)[0]
    probability = churn_model.predict_proba(customer)[0][1]

    return {
        "repeat_purchase_prediction": int(prediction),
        "repeat_purchase_probability": round(float(probability), 4),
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
