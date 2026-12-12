from pathlib import Path
import pandas as pd

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw data directory
DATA_PATH = PROJECT_ROOT / "data" / "raw"

# Processed data directory
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"

# Create processed directory if it doesn't exist
PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

print("ShopSense preprocessing environment ready")


# Load core datasets

orders_df = pd.read_csv(DATA_PATH / "olist_orders_dataset.csv")

items_df = pd.read_csv(DATA_PATH / "olist_order_items_dataset.csv")

products_df = pd.read_csv(DATA_PATH / "olist_products_dataset.csv")

customers_df = pd.read_csv(DATA_PATH / "olist_customers_dataset.csv")


print("\nAll core datasets loaded successfully")

print("Orders:", orders_df.shape)
print("Items:", items_df.shape)
print("Products:", products_df.shape)
print("Customers:", customers_df.shape)

print("\n print data types")
print(orders_df.dtypes)
print("\n print data types")
print(items_df.dtypes)
print("\n print data types")
print(products_df.dtypes)
print("\n print data types")
print(customers_df.dtypes)


# Convert order date columns

order_date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

for col in order_date_columns:
    orders_df[col] = pd.to_datetime(orders_df[col], errors="coerce")


# Convert shipping date

items_df["shipping_limit_date"] = pd.to_datetime(
    items_df["shipping_limit_date"],

)

print("\nDate columns converted successfully")
print(orders_df[order_date_columns].dtypes)
print(items_df["shipping_limit_date"].dtype)

# Convert ZIP code prefix into string

customers_df["customer_zip_code_prefix"] = (
    customers_df["customer_zip_code_prefix"].astype(str)
)

print("Customer ZIP prefix data type:")
print(customers_df["customer_zip_code_prefix"].dtype)


# Check missing values

datasets = {
    "Orders": orders_df,
    "Items": items_df,
    "Products": products_df,
    "Customers": customers_df
}

for name, df in datasets.items():
    print(f"\n--- {name} ---")
    print(df.isnull().sum()[df.isnull().sum() > 0])

products_df['product_category_name']=(products_df['product_category_name'].fillna("Unkown"))

print("after cleaning")
print(products_df['product_category_name'].isnull().sum())


print(products_df.isnull().sum())

# Save processed datasets

orders_df.to_csv(PROCESSED_PATH / "orders_cleaned.csv", index=False)

items_df.to_csv(PROCESSED_PATH / "items_cleaned.csv", index=False)

products_df.to_csv(PROCESSED_PATH / "products_cleaned.csv", index=False)

customers_df.to_csv(PROCESSED_PATH / "customers_cleaned.csv", index=False)

print("\nAll processed datasets saved successfully")


print("Files in processed folder:")

for file in PROCESSED_PATH.glob("*.csv"):
    print(file.name)
