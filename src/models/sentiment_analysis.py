import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw"

df = pd.read_csv(DATA_PATH / "olist_order_reviews_dataset.csv")

print("Dataset Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nReview Samples:")
print(df[["review_score", "review_comment_message"]].head())

# Remove reviews without comments
df = df.dropna(subset=["review_comment_message"]).copy()

# Create sentiment labels
df["Sentiment"] = df["review_score"].apply(
    lambda score: 1 if score >= 4 else (
        0 if score <= 2 else None
    )
)

# Remove neutral reviews
df = df.dropna(subset=["Sentiment"])

df["Sentiment"] = df["Sentiment"].astype(int)
# Convert sentiment values into readable labels
df["Sentiment_Label"] = df["Sentiment"].map({
    1: "Positive",
    0: "Negative"
})

# Export sentiment dataset for Power BI
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"
PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

export_columns = [
    "review_id",
    "order_id",
    "review_score",
    "review_comment_message",
    "Sentiment",
    "Sentiment_Label"
]

# Include review dates if available
for col in ["review_creation_date", "review_answer_timestamp"]:
    if col in df.columns:
        export_columns.append(col)

sentiment_export = df[export_columns].copy()

sentiment_export.to_csv(
    PROCESSED_PATH / "sentiment_reviews.csv",
    index=False
)

print("Power BI sentiment dataset exported successfully.")
print("Exported Shape:", sentiment_export.shape)

print("Prepared Dataset:", df.shape)
print("\nSentiment Distribution:")
print(df["Sentiment"].value_counts())

from sklearn.feature_extraction.text import TfidfVectorizer

# Convert review text into TF-IDF features
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words=None
)

X = vectorizer.fit_transform(df["review_comment_message"])
y = df["Sentiment"]

print("Feature Matrix Shape:", X.shape)
print("Target Shape:", y.shape)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

import joblib

MODEL_PATH = PROJECT_ROOT / "models"

MODEL_PATH.mkdir(exist_ok=True)

joblib.dump(model, MODEL_PATH / "sentiment_model.pkl")
joblib.dump(vectorizer, MODEL_PATH / "sentiment_vectorizer.pkl")

print("Sentiment model and vectorizer saved successfully.")

# Load saved model and vectorizer
loaded_model = joblib.load(MODEL_PATH / "sentiment_model.pkl")
loaded_vectorizer = joblib.load(MODEL_PATH / "sentiment_vectorizer.pkl")

# Test customer review
new_review = ["The product quality is excellent and delivery was fast"]

review_vector = loaded_vectorizer.transform(new_review)

prediction = loaded_model.predict(review_vector)

print("Predicted Sentiment:",
      "Positive" if prediction[0] == 1 else "Negative")
