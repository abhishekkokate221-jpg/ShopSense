from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed"

# Load dataset
df = pd.read_csv(DATA_PATH / "shopsense_main.csv")

# Filter delivered orders
delivered = df[df["order_status"] == "delivered"]

# Calculate category revenue
category_sales = (
    delivered.groupby("product_category_name")["price"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

# Create bar chart
plt.figure(figsize=(5, 6))

sns.barplot(
    x=category_sales.values,
    y=category_sales.index
)

plt.title("Top 10 Product Categories by Revenue")
plt.xlabel("Revenue (BRL)")
plt.ylabel("Product Category")

plt.tight_layout()
# Save chart
OUTPUT_PATH = PROJECT_ROOT / "reports" / "figures"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

plt.savefig(
    OUTPUT_PATH / "top_10_categories.png",
    dpi=300,
    bbox_inches="tight"
)

print("Chart saved successfully")


# Monthly sales analysis

# Convert purchase timestamp to datetime
df["order_purchase_timestamp"] = pd.to_datetime(
    df["order_purchase_timestamp"]
)

# Filter delivered orders
delivered = df[df["order_status"] == "delivered"].copy()

# Extract month
delivered["month"] = (
    delivered["order_purchase_timestamp"].dt.to_period("M")
)

# Calculate monthly revenue
monthly_sales = (
    delivered.groupby("month")["price"]
    .sum()
    .sort_index()
)

# Create line chart
plt.figure(figsize=(12, 6))

sns.lineplot(
    x=monthly_sales.index.astype(str),
    y=monthly_sales.values,
    marker="o"
)

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Revenue (BRL)")
plt.xticks(rotation=45)

plt.tight_layout()

# Save chart
plt.savefig(
    OUTPUT_PATH / "monthly_sales_trend.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Monthly sales chart saved successfully")

# State-wise revenue analysis

state_sales = (
    delivered.groupby("customer_state")["price"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

# Create bar chart
plt.figure(figsize=(10, 6))

sns.barplot(
    x=state_sales.index,
    y=state_sales.values
)

plt.title("Top 10 Customer States by Revenue")
plt.xlabel("Customer State")
plt.ylabel("Revenue (BRL)")

plt.tight_layout()

# Save chart
plt.savefig(
    OUTPUT_PATH / "top_10_states.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("State-wise revenue chart saved successfully")
