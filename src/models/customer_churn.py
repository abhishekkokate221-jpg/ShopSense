import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)
from sklearn.ensemble import RandomForestClassifier
import joblib

df=pd.read_csv("data/processed/shopsense_main.csv")

df["order_purchase_timestamp"]=pd.to_datetime(df["order_purchase_timestamp"])

print("Dataset shape:",df.shape)

print("first purchase date:",
      df["order_purchase_timestamp"].min()
)

print("last purchasse date:",
      df["order_purchase_timestamp"].max()
)
# find unique order
orders = df.loc[
    df["order_status"] == "delivered",
    [
        "order_id",
        "customer_unique_id",
        "order_purchase_timestamp",
        "price",
        "product_category_name"
    ]
].copy()

print("Rows after filtering:", len(orders))


print("Unique orders:", orders["order_id"].nunique())
print("Unique customers:", orders["customer_unique_id"].nunique())
print("Final shape:", orders.shape)


# define the cutoff date
cutoff_date=pd.Timestamp("2017-04-01")
# histrorical windows 
hist_date=cutoff_date-pd.DateOffset(months=6)
#future window
future_date=cutoff_date+pd.Timedelta(days=90)

print(" cutff date:",cutoff_date)
print("histrorical date:",hist_date)
print("future observation date:",future_date)

# Historical customer purchases
historical_orders = orders[
    (orders["order_purchase_timestamp"] >= hist_date) &
    (orders["order_purchase_timestamp"] < cutoff_date)
].copy()

# Future customer purchases
future_orders = orders[
    (orders["order_purchase_timestamp"] >= cutoff_date) &
    (orders["order_purchase_timestamp"] < future_date)
].copy()

print("Historical orders:", historical_orders.shape)
print("Future orders:", future_orders.shape)

print(
    "Historical unique customers:",
    historical_orders["customer_unique_id"].nunique()
)

print(
    "Future unique customers:",
    future_orders["customer_unique_id"].nunique()
)
# calculate the the customer levle features
customer_fetures=historical_orders.groupby("customer_unique_id").agg(
    Recency=(
        "order_purchase_timestamp",
        lambda x:(cutoff_date-x.max()).days
    ),
    Frequency=("order_id","nunique"),
    Monetary=("price","sum")

).reset_index()
print(customer_fetures.head())

# create the traget varible.

future_customer= future_orders["customer_unique_id"].unique()
#create the target varible.
customer_fetures["Purchased again"]=(
    customer_fetures["customer_unique_id"].isin(future_customer).astype(int)
)
print(customer_fetures.head(10))

print("\n target distribution:",customer_fetures["Purchased again"].value_counts())

print("\n target percentage:",customer_fetures["Purchased again"].value_counts(normalize=True)*100
)
# Generate monthly prediction cutoff dates
cutoff_dates = pd.date_range(
    start="2017-04-01",
    end="2018-06-01",
    freq="MS"
)

print("Number of cutoff dates:", len(cutoff_dates))
print("\nCutoff dates:")
print(cutoff_dates)

# Store customer snapshots
all_snapshots = []

for cutoff_date in cutoff_dates:

    # Historical window
    history_start = cutoff_date - pd.DateOffset(months=6)

    # Future observation window
    future_end = cutoff_date + pd.Timedelta(days=90)

    print("\nCutoff:", cutoff_date)
    print("History start:", history_start)
    print("Future end:", future_end)

    # Filter historical orders
    historical_orders = orders[
        (orders["order_purchase_timestamp"] >= history_start) &
        (orders["order_purchase_timestamp"] < cutoff_date)
    ].copy()

    # Filter future orders
    future_orders = orders[
        (orders["order_purchase_timestamp"] >= cutoff_date) &
        (orders["order_purchase_timestamp"] < future_end)
    ].copy()

    print("Historical orders:", len(historical_orders))
    print("Future orders:", len(future_orders))

    # Calculate historical customer features
    order_values = historical_orders.groupby(
        ["customer_unique_id", "order_id"]
    )["price"].sum().reset_index(name="Order_Value")

    snapshot = historical_orders.groupby(
        "customer_unique_id"
    ).agg(
        Recency=(
            "order_purchase_timestamp",
            lambda x: (cutoff_date - x.max()).days
        ),
        Frequency=("order_id", "nunique"),
        Monetary=("price", "sum"),
        Purchase_Diversity=("product_category_name", "nunique")
    ).reset_index()

    average_order_values = order_values.groupby(
        "customer_unique_id"
    )["Order_Value"].mean()

    snapshot["Average_Order_Value"] = snapshot[
        "customer_unique_id"
    ].map(average_order_values)
    print(snapshot.head().to_string())
    print(snapshot.shape)

    snapshot["Cutoff_Date"] = cutoff_date
    # Identify customers who purchased in the next 90 days
    future_customers = future_orders["customer_unique_id"].unique()

# Create the target variable
    snapshot["Purchased_Again"] = (
    snapshot["customer_unique_id"]
    .isin(future_customers)
    .astype(int)
    )

# Store this monthly snapshot
    all_snapshots.append(snapshot)

# Combine all monthly snapshots into one dataset
churn_data = pd.concat(all_snapshots, ignore_index=True)

print("Final dataset shape:", churn_data.shape)
print(churn_data.head())

print("\nPurchased Again Distribution:")
print(churn_data["Purchased_Again"].value_counts())

print("\nPercentage Distribution:")
print(
    churn_data["Purchased_Again"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)
# Save the final churn dataset
churn_data.to_csv(
    "data/processed/customer_churn_dataset.csv",
    index=False
)

print("Churn dataset saved successfully")

# Check missing values
print("\nMissing values:")
print(churn_data.isnull().sum())

# Check data types
print("\nData types:")
print(churn_data.dtypes)

# Check cutoff date distribution
print("\nRows per cutoff date:")
print(churn_data["Cutoff_Date"].value_counts().sort_index())

# Convert cutoff date to datetime
churn_data["Cutoff_Date"] = pd.to_datetime(
    churn_data["Cutoff_Date"]
)

# Chronological training data
train_data = churn_data[
    churn_data["Cutoff_Date"] <= "2018-01-01"
].copy()

# Chronological testing data
test_data = churn_data[
    churn_data["Cutoff_Date"] >= "2018-04-01"
].copy()

# Select model features
X_train = train_data[
    [
        "Recency",
        "Frequency",
        "Monetary",
        "Average_Order_Value",
        "Purchase_Diversity"
    ]
]

X_test = test_data[
    [
        "Recency",
        "Frequency",
        "Monetary",
        "Average_Order_Value",
        "Purchase_Diversity"
    ]
]

# Select target
y_train = train_data["Purchased_Again"]
y_test = test_data["Purchased_Again"]

# Check dataset shapes
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

# Check target distribution
print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True) * 100)

# Check date ranges
print("\nTraining date range:")
print(train_data["Cutoff_Date"].min(),
      train_data["Cutoff_Date"].max())

print("\nTesting date range:")
print(test_data["Cutoff_Date"].min(),
      test_data["Cutoff_Date"].max())





print("Churn dataset shape:", churn_data.shape)

print("\nTarget distribution:")
print(churn_data["Purchased_Again"].value_counts())

print("\nTarget percentages:")
print(
    churn_data["Purchased_Again"]
    .value_counts(normalize=True) * 100
)

print("\nMissing values:")
print(churn_data.isnull().sum())


logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=23
    ))
])

logistic_model.fit(X_train, y_train)
# Export Logistic Regression Feature Importance

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": logistic_model.named_steps["model"].coef_[0]
})

feature_importance["Importance"] = (
    feature_importance["Coefficient"].abs()
)

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

feature_importance.to_csv(
    "data/processed/churn_feature_importance.csv",
    index=False
)

print("\nChurn Feature Importance:")
print(feature_importance)

print("Logistic Regression training completed.")

y_pred = logistic_model.predict(X_test)

y_prob = logistic_model.predict_proba(X_test)[:, 1]

print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Average Precision (PR-AUC):")
print(average_precision_score(y_test, y_prob))

# random forest model

rf_model=RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    max_depth=12,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=23,
    n_jobs=-1
    )

#train the model
rf_model.fit(X_train,y_train)
print("random forest trainig complete")


# make the predication
# predict customer classes
rf_pred=rf_model.predict(X_test)
# predict probalbilties of repet purchase
rf_prob=rf_model.predict_proba(X_test)[:,1]
# eva;ite the random the forest
print("\n random forst classsifiaction:")
print(classification_report(y_test,rf_pred))

print("\n random forst confusion matrix:")
print(confusion_matrix(y_test,rf_pred))

print("\n random forest avaerage prescion (pr_AUC):")
print(average_precision_score(y_test,rf_prob))

# save the model
joblib.dump(
    logistic_model,
    "models/customer_churn_logistic.pkl"
)

print("Logistic Regression model saved.")
