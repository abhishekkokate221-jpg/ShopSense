import pandas as pd

#load the main dataset
df=pd.read_csv("data/processed/shopsense_main.csv")

print("dataset shape:",df.shape)
# display the column name
print("\n column names:")
print(df.columns.to_list())
# display the first 5 records
print(df.head().to_string())

# check unique costmoer and orders

print("\nunique custmoer :",
df["customer_unique_id"].nunique())

print("unique customers:",
      df['order_id'].nunique())
# check order status
print("\n order status:")
print(df['order_status'].value_counts())
# check the missing value
print("\n missing value")
print(df.isnull().sum())
