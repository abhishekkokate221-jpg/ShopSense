from pathlib import Path
import pandas as pd

Project_root=Path(__file__).resolve().parents[2]
Data_path=Project_root / "data" / "raw"

print("Project root",Project_root)
print("Dataset path",Data_path)

csv_files=list(Data_path.glob("*.csv"))

print("total csv files:",len(csv_files))

for file in csv_files:
    print(file.name)

order_files=Data_path / "olist_orders_dataset.csv"
order_df=pd.read_csv(order_files)

print(order_df.head())

print("Dateset shape:",order_df.shape)

print("Columns names:",order_df.columns.tolist())


print(order_df.info())

print(order_df.isnull().sum())

print(order_df['order_status'].value_counts())

missing_delivery=order_df[order_df["order_delivered_customer_date"].isnull()]

print(missing_delivery['order_status'].value_counts())


deliverd_missing=missing_delivery[missing_delivery["order_status"]=="delivered"]
print(deliverd_missing)

print(
    deliverd_missing[
        [
            "order_id",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date"
        ]
    ].to_string(index=False)
)

print("total order",len(order_df))

print("deliverd order:",(order_df["order_status"]=="delivered").sum())

print("deliverd order with missing delivery date:",len(deliverd_missing))

for file in csv_files:
    df=pd.read_csv(file)
    print("/n dataset:",file.name)
    print("Shape of dataset:",df.shape)
    print("Missing value:",df.isnull().sum())
    print("find duplicate value:",df.duplicated().sum())

geo_file=Data_path/"olist_geolocation_dataset.csv"
geo_df=pd.read_csv(geo_file)
print("\n geolaction dataset investigate")
print("total rows:",len(geo_df))
print("extract the duplicate rows:",geo_df.duplicated().sum())

print("zip duplicated prefix:",
      geo_df["geolocation_zip_code_prefix"].duplicated().sum())

print("\n sample duplicated rows")
print(
   geo_df[geo_df.duplicated(keep=False)].head(10).to_string(index=False)
)

print("n-----------zip prfix investigate 1046")
zip_1046=geo_df[geo_df['geolocation_zip_code_prefix']==1046]

print("total records:",len(zip_1046))

print(
    "unique coordinate combination:",zip_1046[
        ["geolocation_lat","geolocation_lng"
        ]
    ].drop_duplicates().shape[0]
)

print("\n geographical records:")


seller_file=Data_path/"olist_sellers_dataset.csv"

seller_df=pd.read_csv(seller_file)

print("\n-----------selers dataset---------")

print("Shape",seller_df.shape)
print("\ncolumns:",seller_df.columns.to_list())
print("\n dataset information:")
seller_df.info()
print("\n missing value:",seller_df.isnull().sum())

print("\n duplicated value:",seller_df.duplicated().sum())\

print("\n first 5 records:",seller_df.head())

# Load order items dataset

items_file = Data_path / "olist_order_items_dataset.csv"

items_df = pd.read_csv(items_file)

print("\n--- ORDER ITEMS DATASET ---")

print("Shape:", items_df.shape)

print("\nColumns:")
print(items_df.columns.tolist())

print("\nDataset information:")
items_df.info()

print("\nMissing values:")
print(items_df.isnull().sum())

print("\nFirst 5 records:")
print(items_df.head())

print("total item records:",len(items_df))

print("unique records:",items_df['order_id'].nunique())

print("unique products:", items_df['product_id'].nunique())

print("unique sellers:", items_df['seller_id'].nunique())



print("Matching order IDs:",items_df['order_id'].isin(order_df['order_id']).sum())

print("unmatched order ids:",(~items_df['order_id'].isin(order_df['order_id'])).sum())


product_file = Data_path / "olist_products_dataset.csv"

product_df = pd.read_csv(product_file)

print("\n--- PRODUCT DATASET ---")

print("Shape:", product_df.shape)

print("\nColumns:")
print(product_df.columns.tolist())

print("\nMissing values:")
print(product_df.isnull().sum())

print("\nFirst 5 records:")
print(product_df.head())

# Load customers dataset

customer_file = Data_path / "olist_customers_dataset.csv"

customer_df = pd.read_csv(customer_file)

print("\n--- CUSTOMERS DATASET ---")
print("Shape:", customer_df.shape)
print("Columns:", customer_df.columns.tolist())
print("\nMissing values:")
print(customer_df.isnull().sum())
print("\nFirst 5 records:")
print(customer_df.head())
payment_file = Data_path / "olist_order_payments_dataset.csv"

payment_df = pd.read_csv(payment_file)

print("\n--- PAYMENTS DATASET ---")
print("Shape:", payment_df.shape)
print("Columns:", payment_df.columns.tolist())
print("\nMissing values:")
print(payment_df.isnull().sum())
print("\nFirst 5 records:")
print(payment_df.head())
review_file = Data_path / "olist_order_reviews_dataset.csv"

review_df = pd.read_csv(review_file)

print("\n--- REVIEWS DATASET ---")
print("Shape:", review_df.shape)
print("Columns:", review_df.columns.tolist())
print("\nMissing values:")
print(review_df.isnull().sum())
print("\nFirst 5 records:")
print(review_df.head())


translation_file = Data_path / "product_category_name_translation.csv"

translation_df = pd.read_csv(translation_file)

print("Shape:", translation_df.shape)
print("Columns:", translation_df.columns.tolist())
print(translation_df.head())
