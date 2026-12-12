
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"

# Load cleaned datasets
orders = pd.read_csv(PROCESSED_PATH / "orders_cleaned.csv")
items = pd.read_csv(PROCESSED_PATH / "items_cleaned.csv")
products = pd.read_csv(PROCESSED_PATH / "products_cleaned.csv")
customers = pd.read_csv(PROCESSED_PATH / "customers_cleaned.csv")

# Merge datasets
shop_df = items.merge(
    orders,
    on="order_id",
    how="left",
    validate="many_to_one"
)

shop_df = shop_df.merge(
    products,
    on="product_id",
    how="left",
    validate="many_to_one"
)

shop_df = shop_df.merge(
    customers,
    on="customer_id",
    how="left",
    validate="many_to_one"
)

# Save the final integrated dataset
shop_df.to_csv(
    PROCESSED_PATH / "shopsense_main.csv",
    index=False
)

print("ShopSense main dataset created successfully")
print("Final shape:", shop_df.shape)
