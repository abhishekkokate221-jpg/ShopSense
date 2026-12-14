
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load ShopSense dataset
df = pd.read_csv("data/processed/shopsense_main.csv")

print("Dataset shape:", df.shape)
print(df.head())

# Convert purchase timestamp into datetime
df["order_purchase_timestamp"] = pd.to_datetime(
    df["order_purchase_timestamp"]
)

# Keep only delivered orders
df = df[df["order_status"] == "delivered"].copy()

print("Delivered records:", df.shape)
print("Unique customers:", df["customer_unique_id"].nunique())

# find  the  fist purchase month for every customer

# Extract purchase month
df["Order_Month"] = (
    df["order_purchase_timestamp"]
    .dt.to_period("M")
)

# Find each customer's first purchase month
df["Cohort_Month"] = (
    df.groupby("customer_unique_id")["Order_Month"]
    .transform("min")
)

# Display customer cohort information
print("\nCustomer cohort details:")
print(
    df[
        ["customer_unique_id", "Order_Month", "Cohort_Month"]
    ].head(10)
)
#  calculte the number of moth from first purchase
df["Cohort_Index"]=(
    (df["Order_Month"].dt.year-df['Cohort_Month'].dt.year)*12
    +(df['Order_Month'].dt.month-df["Cohort_Month"].dt.month)
)
# disply the cohort index

print("]\n cohort index details:")
print(
    df[
        ["customer_unique_id","Order_Month",
         "Cohort_Month","Cohort_Index"]

    ].head(10)
)

print("cohort index distribution:",df["Cohort_Index"].value_counts().sort_index())



# Count unique customers in each cohort month
cohort_data = (
    df.groupby(["Cohort_Month", "Cohort_Index"])
    ["customer_unique_id"]
    .nunique()
    .reset_index()
)

# Convert cohort data into a matrix
cohort_table = cohort_data.pivot(
    index="Cohort_Month",
    columns="Cohort_Index",
    values="customer_unique_id"
)

print("\nCohort customer count table:")
print(cohort_table)


# Calculate monthly customer retention percentage
cohort_size = cohort_table.iloc[:, 0]

retention_table = cohort_table.divide(
    cohort_size,
    axis=0
) * 100

print("\nCohort retention percentage:")
print(retention_table.round(2))



# Create cohort retention heatmap
plt.figure(figsize=(18, 10))

sns.heatmap(
    retention_table,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    linewidths=0.5
)

plt.title("ShopSense - Customer Cohort Retention")
plt.xlabel("Months Since First Purchase")
plt.ylabel("Customer Acquisition Month")

plt.tight_layout()

# Save heatmap
plt.savefig(
    "reports/figures/customer_cohort_retention.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nCohort retention heatmap saved successfully.")


# Save cohort customer counts
cohort_table.to_csv(
    "data/processed/cohort_customer_counts.csv"
)

# Save cohort retention percentages
retention_table.to_csv(
    "data/processed/cohort_retention.csv"
)

print("Cohort analysis CSV files saved successfully.")

