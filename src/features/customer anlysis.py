

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed"

df = pd.read_csv(DATA_PATH / "shopsense_main.csv")

# Keep delivered orders
delivered = df[df["order_status"] == "delivered"]

# Count unique orders per customer
customer_orders = (
    delivered.groupby("customer_unique_id")["order_id"]
    .nunique()
)

# Customer analysis
total_customers = len(customer_orders)
repeat_customers = (customer_orders > 1).sum()
one_time_customers = (customer_orders == 1).sum()

repeat_rate = (repeat_customers / total_customers) * 100

print("Total Customers:", total_customers)
print("Repeat Customers:", repeat_customers)
print("One-time Customers:", one_time_customers)
print("Repeat Purchase Rate:", round(repeat_rate, 2), "%")

customer_summary = pd.DataFrame({
    "Metric": [
        "Total Customers",
        "Repeat Customers",
        "One-time Customers",
        "Repeat Purchase Rate"
    ],
    "Value": [
        total_customers,
        repeat_customers,
        one_time_customers,
        round(repeat_rate, 2)
    ]
})

customer_summary.to_csv(
    DATA_PATH / "customer_summary.csv",
    index=False
)

print("Customer summary saved successfully")