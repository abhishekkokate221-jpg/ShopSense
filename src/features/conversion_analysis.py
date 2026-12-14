import pandas as pd
import matplotlib.pyplot as plt

# Load original Olist orders dataset
df = pd.read_csv("data/raw/olist_orders_dataset.csv")

print("Dataset shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nOrder status distribution:")
print(df["order_status"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

# Calculate order status counts
status_counts = df["order_status"].value_counts()

print("\nOrder Status Analysis:")
print(status_counts)

# Calculate order status percentages
status_percentage = (
    df["order_status"].value_counts(normalize=True) * 100
)

print("\nOrder Status Percentage:")
print(status_percentage.round(2))

# Total orders
total_orders = len(df)

# Delivered orders
delivered_orders = (
    df["order_status"] == "delivered"
).sum()

# Canceled orders
canceled_orders = (
    df["order_status"] == "canceled"
).sum()

# Unavailable orders
unavailable_orders = (
    df["order_status"] == "unavailable"
).sum()

# Calculate percentages
delivery_rate = (delivered_orders / total_orders) * 100

cancellation_rate = (canceled_orders / total_orders) * 100

unavailable_rate = (unavailable_orders / total_orders) * 100

print("\nOrder Performance Metrics")
print("Total Orders:", total_orders)
print("Delivered Orders:", delivered_orders)
print("Canceled Orders:", canceled_orders)
print("Unavailable Orders:", unavailable_orders)

print(f"Delivery Rate: {delivery_rate:.2f}%")
print(f"Cancellation Rate: {cancellation_rate:.2f}%")
print(f"Unavailable Rate: {unavailable_rate:.2f}%")


# Convert date columns to datetime
df["order_delivered_customer_date"] = pd.to_datetime(
    df["order_delivered_customer_date"]
)

df["order_estimated_delivery_date"] = pd.to_datetime(
    df["order_estimated_delivery_date"]
)

# Keep delivered orders
delivered_df = df[
    df["order_status"] == "delivered"
].copy()

# Calculate delivery delay in days
delivered_df["delivery_delay_days"] = (
    delivered_df["order_delivered_customer_date"]
    - delivered_df["order_estimated_delivery_date"]
).dt.total_seconds() / 86400

# Calculate delivery performance
early_orders = (
    delivered_df["delivery_delay_days"] < 0
).sum()

on_time_orders = (
    delivered_df["delivery_delay_days"] == 0
).sum()

late_orders = (
    delivered_df["delivery_delay_days"] > 0
).sum()

print("\nDelivery Performance")
print("Early Deliveries:", early_orders)
print("On-Time Deliveries:", on_time_orders)
print("Late Deliveries:", late_orders)

print(
    "\nAverage Delivery Delay:",
    round(delivered_df["delivery_delay_days"].mean(), 2),
    "days"
)

print("\nDelivery timestamp validation:")

print(
    "Delivered orders:",
    len(delivered_df)
)

print(
    "Missing actual delivery dates:",
    delivered_df["order_delivered_customer_date"].isnull().sum()
)

print(
    "Missing estimated delivery dates:",
    delivered_df["order_estimated_delivery_date"].isnull().sum()
)

print("\nDelivery delay statistics:")
print(delivered_df["delivery_delay_days"].describe())


# Convert purchase timestamp
df["order_purchase_timestamp"] = pd.to_datetime(
    df["order_purchase_timestamp"]
)

# Extract month
df["order_month"] = (
    df["order_purchase_timestamp"].dt.to_period("M")
)

# Monthly total orders
monthly_orders = (
    df.groupby("order_month")["order_id"]
    .count()
)

# Monthly delivered orders
monthly_delivered = (
    df[df["order_status"] == "delivered"]
    .groupby("order_month")["order_id"]
    .count()
)

# Combine results
monthly_analysis = pd.DataFrame({
    "Total_Orders": monthly_orders,
    "Delivered_Orders": monthly_delivered
}).fillna(0)

# Calculate delivery rate
monthly_analysis["Delivery_Rate"] = (
    monthly_analysis["Delivered_Orders"]
    / monthly_analysis["Total_Orders"] * 100
)

print("\nMonthly Order Analysis:")
print(monthly_analysis)

# Create reports directory
from pathlib import Path

Path("reports/figures").mkdir(
    parents=True,
    exist_ok=True
)

# Convert PeriodIndex to strings for plotting
months = monthly_analysis.index.astype(str)

# Chart 1: Monthly order volume
plt.figure(figsize=(14, 6))

plt.plot(
    months,
    monthly_analysis["Total_Orders"],
    marker="o",
    label="Total Orders"
)

plt.plot(
    months,
    monthly_analysis["Delivered_Orders"],
    marker="o",
    label="Delivered Orders"
)

plt.title("Monthly Order Performance")
plt.xlabel("Month")
plt.ylabel("Number of Orders")
plt.xticks(rotation=90)
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "reports/figures/monthly_order_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# Chart 2: Monthly delivery rate
plt.figure(figsize=(14, 6))

plt.plot(
    months,
    monthly_analysis["Delivery_Rate"],
    marker="o"
)

plt.title("Monthly Delivery Rate")
plt.xlabel("Month")
plt.ylabel("Delivery Rate (%)")
plt.xticks(rotation=90)
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "reports/figures/monthly_delivery_rate.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nMonthly charts saved successfully.")

from pathlib import Path

Path("data/processed").mkdir(parents=True, exist_ok=True)

monthly_analysis.to_csv(
    "data/processed/monthly_order_analysis.csv"
)

print("Monthly analysis CSV saved successfully.")

# Overall operational summary

status_counts = df["order_status"].str.lower().value_counts()

total_orders = len(df)
delivered_orders = status_counts.get("delivered", 0)
canceled_orders = status_counts.get("canceled", 0)
unavailable_orders = status_counts.get("unavailable", 0)

summary = pd.DataFrame({
    "Metric": [
        "Total Orders",
        "Delivered Orders",
        "Canceled Orders",
        "Unavailable Orders",
        "Delivery Rate (%)",
        "Cancellation Rate (%)",
        "Unavailable Rate (%)"
    ],
    "Value": [
        total_orders,
        delivered_orders,
        canceled_orders,
        unavailable_orders,
        round(delivered_orders / total_orders * 100, 2),
        round(canceled_orders / total_orders * 100, 2),
        round(unavailable_orders / total_orders * 100, 2)
    ]
})

summary.to_csv(
    "data/processed/order_operational_summary.csv",
    index=False
)

print("\nOperational summary:")
print(summary)
print("\nOperational summary saved successfully.")