from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed"

# Load main dataset
df = pd.read_csv(
    DATA_PATH / "shopsense_main.csv",
    parse_dates=["order_purchase_timestamp"]
)

print("ShopSense dataset loaded successfully")
print("Shape:", df.shape)

# Calculate total revenue
total_revenue = df[df["order_status"] == "delivered"]["price"].sum()

print("Total Revenue:", round(total_revenue, 2))
#top 10 product
category_sales = (
    df[df["order_status"] == "delivered"]
    .groupby("product_category_name")["price"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Product Categories:")
print(category_sales)
#calculating the monthly sales
# Extract month and year
delivered = df[df["order_status"] == "delivered"].copy()

delivered["month"] = (
    delivered["order_purchase_timestamp"].dt.to_period("M")
)

# Calculate monthly revenue
monthly_sales = (
    delivered.groupby("month")["price"]
    .sum()
    .sort_values(ascending=False)
)

print("\nTop 10 Months by Revenue:")
print(monthly_sales.head(10))
# step wise anlysis(which state genrates the highest revenue)
# Top 10 customer states by revenue
state_sales = (
    delivered.groupby("customer_state")["price"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 States by Revenue:")
print(state_sales)
# calculating the  average order value
# Calculate revenue for each order
order_revenue = (
    delivered.groupby("order_id")["price"].sum()
)

# Calculate average order value
average_order_value = order_revenue.mean()

print("\nAverage Order Value:")
print(round(average_order_value, 2))
