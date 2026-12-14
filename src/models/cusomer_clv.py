import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Load ShopSense dataset
df = pd.read_csv(
    "data/processed/shopsense_main.csv"
)

# Convert timestamp
df["order_purchase_timestamp"] = pd.to_datetime(
    df["order_purchase_timestamp"]
)

print("Dataset shape:", df.shape)
print(df.head())


# Keep only delivered orders
df = df[df["order_status"] == "delivered"].copy()

# Group transactions by customer
customer_clv = df.groupby("customer_unique_id").agg(
    Total_Spending=("price", "sum"),
    Total_Orders=("order_id", "nunique"),
    First_Purchase=("order_purchase_timestamp", "min"),
    Last_Purchase=("order_purchase_timestamp", "max")
).reset_index()

print("\nCustomer CLV dataset:")
print(customer_clv.head())

print("\nDataset shape:", customer_clv.shape)
# Calculate Historical CLV
customer_clv["Historical_CLV"] = (
    customer_clv["Total_Spending"]
)

# Calculate Average Order Value
customer_clv["Average_Order_Value"] = (
    customer_clv["Total_Spending"]
    / customer_clv["Total_Orders"]
)

#calculate the clv value
customer_clv["Customer_Duration_Days"]=(
    customer_clv["Last_Purchase"]
    -customer_clv["First_Purchase"]
).dt.days
print("\n histrorical clv:")
print(
    customer_clv[[
        "customer_unique_id",
        "Total_Spending",
        "Total_Orders",
        "Historical_CLV",
        "Average_Order_Value",
        "Customer_Duration_Days"

    ]].head()
)
print("\n clv Staticstics:")
print(
    customer_clv["Historical_CLV"].describe()
)

print("\nDataset date range:")
print("First purchase:", df["order_purchase_timestamp"].min())
print("Last purchase:", df["order_purchase_timestamp"].max())

# Monthly prediction cutoff dates
cutoff_dates = pd.date_range(
    start="2017-04-01",
    end="2018-05-01",
    freq="MS"
)

print("\nPrediction Cutoff Dates:")
print(cutoff_dates)
print("\nTotal Cutoffs:", len(cutoff_dates))

# Store all customer snapshots
all_snapshots = []

for cutoff_date in cutoff_dates:

    # Previous 6 months
    history_start = cutoff_date - pd.DateOffset(months=6)

    # Filter historical transactions
    historical_orders = df[
        (df["order_purchase_timestamp"] >= history_start) &
        (df["order_purchase_timestamp"] < cutoff_date)
    ].copy()

    # Calculate customer features
    snapshot = historical_orders.groupby(
        "customer_unique_id"
    ).agg(
        Recency=(
            "order_purchase_timestamp",
            lambda x: (cutoff_date - x.max()).days
        ),
        Frequency=("order_id", "nunique"),
        Monetary=("price", "sum"),
        First_Purchase=("order_purchase_timestamp", "min"),
        Last_Purchase=("order_purchase_timestamp", "max")
    ).reset_index()

    # Average Order Value
    snapshot["Average_Order_Value"] = (
        snapshot["Monetary"] / snapshot["Frequency"]
    )

    # Customer duration
    snapshot["Customer_Duration_Days"] = (
        snapshot["Last_Purchase"] - snapshot["First_Purchase"]
    ).dt.days

    # Store cutoff date
    snapshot["Cutoff_Date"] = cutoff_date

    # Save this month's snapshot
    all_snapshots.append(snapshot)

    print(
        cutoff_date,
        "Customers:",
        len(snapshot)
    )

# Combine all monthly snapshots
clv_data = pd.concat(
    all_snapshots,
    ignore_index=True
)

print("\nCombined CLV dataset:")
print(clv_data.head())

print("\nCLV dataset shape:", clv_data.shape)

# Store future spending targets
future_spending = []

for cutoff_date in cutoff_dates:

    # Define next 90 days
    future_end = cutoff_date + pd.Timedelta(days=90)

    # Filter future transactions
    future_orders = df[
        (df["order_purchase_timestamp"] >= cutoff_date) &
        (df["order_purchase_timestamp"] < future_end)
    ].copy()

    # Calculate future spending for each customer
    future_customer_spending = (
        future_orders.groupby("customer_unique_id")["price"]
        .sum()
        .reset_index()
    )

    future_customer_spending = future_customer_spending.rename(
        columns={"price": "Future_90D_Spending"}
    )

    # Attach cutoff date
    future_customer_spending["Cutoff_Date"] = cutoff_date

    future_spending.append(future_customer_spending)

# Combine all future spending records
future_data = pd.concat(
    future_spending,
    ignore_index=True
)

print("\nFuture spending dataset:")
print(future_data.head())

print("\nFuture spending shape:", future_data.shape)

# Merge historical features with future spending
clv_data = clv_data.merge(
    future_data,
    on=["customer_unique_id", "Cutoff_Date"],
    how="left",
    validate="one_to_one"
)

# Customers without future purchases get zero spending
clv_data["Future_90D_Spending"] = (
    clv_data["Future_90D_Spending"].fillna(0)
)

print("\nFinal CLV dataset:")
print(clv_data.head())

print("\nFinal dataset shape:", clv_data.shape)

print("\nFuture spending statistics:")
print(clv_data["Future_90D_Spending"].describe())

print(
    "\nCustomers with zero future spending:",
    (clv_data["Future_90D_Spending"] == 0).sum()
)

# Convert cutoff date to datetime
clv_data["Cutoff_Date"] = pd.to_datetime(
    clv_data["Cutoff_Date"]
)

# Training data
train_data = clv_data[
    clv_data["Cutoff_Date"] <= "2018-01-01"
].copy()

# Testing data
test_data = clv_data[
    clv_data["Cutoff_Date"] >= "2018-04-01"
].copy()

print("Training shape:", train_data.shape)
print("Testing shape:", test_data.shape)

print("\nTraining date range:")
print(train_data["Cutoff_Date"].min())
print(train_data["Cutoff_Date"].max())

print("\nTesting date range:")
print(test_data["Cutoff_Date"].min())
print(test_data["Cutoff_Date"].max())

# Select input features
features = [
    "Recency",
    "Frequency",
    "Monetary",
    "Average_Order_Value",
    "Customer_Duration_Days"
]

# Training features and target
X_train = train_data[features]
y_train = train_data["Future_90D_Spending"]

# Testing features and target
X_test = test_data[features]
y_test = test_data["Future_90D_Spending"]

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.describe())

print("\nTesting target distribution:")
print(y_test.describe())

print("\nMissing values in training features:")
print(X_train.isnull().sum())


# Create Random Forest Regressor
clv_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

# Train the model
clv_model.fit(X_train, y_train)

print("CLV model training completed")

# Predict future customer spending
y_pred = clv_model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)

print("\nCLV Model Evaluation:")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Baseline: predict zero spending for every customer
zero_predictions = np.zeros(len(y_test))

baseline_mae = mean_absolute_error(
    y_test,
    zero_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, zero_predictions)
)

print("\nZero Baseline Evaluation:")
print("Baseline MAE:", baseline_mae)
print("Baseline RMSE:", baseline_rmse)

print("\nModel vs Baseline:")
print("Random Forest MAE:", mae)
print("Zero Baseline MAE:", baseline_mae)

print("Random Forest RMSE:", rmse)
print("Zero Baseline RMSE:", baseline_rmse)

# Save historical customer CLV
customer_clv.to_csv(
    "data/processed/customer_clv.csv",
    index=False
)

# Save predictive CLV experiment dataset
clv_data.to_csv(
    "data/processed/clv_prediction_dataset.csv",
    index=False
)

print("CLV datasets saved successfully")