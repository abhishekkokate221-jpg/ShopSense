import pandas as pd
import numpy as np
df = pd.read_csv("data/processed/shopsense_main.csv")
# convrt the purchase time stamp into real date time formate
df["order_purchase_timestamp"]=pd.to_datetime(df['order_purchase_timestamp'])

# keep only deliverd order
df=df[df['order_status']=='delivered']
# display the filter row

print("delieverd recorde:",df.shape[0])

print("unique deliverd  customers:",
      df['customer_unique_id'].nunique())
reference_date = (
    df["order_purchase_timestamp"].max()
    + pd.Timedelta(days=1)
)


#calculate rfm
rfm=df.groupby("customer_unique_id").agg(

   Recency=(
       "order_purchase_timestamp",
       lambda x : (reference_date - x.max()).days
   ),
   Frequency=(
       "order_id",
       "nunique"
   ),
   Monetary=(
       "price",
       "sum"
   )

).reset_index()

print("\n first 5 customer rfm records:",rfm.head().to_string())
print("\n rfm statistical summary:",rfm[["Recency","Frequency","Monetary"]].describe())


# save the file 

output_path='data/processed/customer_rfm.csv'

rfm.to_csv(output_path,index=False)
# calculate the rfm score
# 8. Calculate RFM scores

rfm["R_score"] = np.ceil(
    rfm["Recency"].rank(pct=True, ascending=False) * 5
).clip(1, 5).astype(int)

rfm["F_score"] = np.ceil(
    rfm["Frequency"].rank(pct=True, ascending=True) * 5
).clip(1, 5).astype(int)

rfm["M_score"] = np.ceil(
    rfm["Monetary"].rank(pct=True, ascending=True) * 5
).clip(1, 5).astype(int)
rfm['Frequency'].rank(pct=True,ascending=True).apply(np.ceil).clip(1,5).astype(int)

# display the rfm score
print("\nRFM scores:")
print(
    rfm[
        ["customer_unique_id", "Recency", "Frequency",
         "Monetary", "R_score", "F_score", "M_score"]
    ].head()
)
print("\nR_score distribution:")
print(rfm["R_score"].value_counts().sort_index())

print("\nF_score distribution:")
print(rfm["F_score"].value_counts().sort_index())

print("\nM_score distribution:")
print(rfm["M_score"].value_counts().sort_index())

print(
    rfm[
        ["Recency", "Frequency", "Monetary",
         "R_score", "F_score", "M_score"]
    ].head().to_string(index=False)
)

print("\nRFM dataset saved successfully.")
print("Saved file:", output_path)
print("Final RFM shape:", rfm.shape)
# display rfm score for first 5 records
print(rfm[["R_score", "F_score", "M_score"]].describe())

for col in ["R_score", "F_score", "M_score"]:
    print(f"\n{col}")
    print(rfm[col].value_counts().sort_index())

# display combined rfm scores
rfm["RFM_Score"]=(
    rfm["R_score"].astype(int)
    +rfm['F_score'].astype(int)
    +rfm['M_score'].astype(int)
)
print(" RFM customer score:")
print(rfm[["customer_unique_id","RFM_Score"]].head(10))

print("unique customer RFM")
print(rfm["RFM_Score"].nunique())
# customer segmentation

def segment_customer(row):
    if row['R_score']>=4 and row["F_score"]>=4:
        return "Champion"
    elif row['F_score']>=4:
        return "Loyal Customers"
    elif row['R_score']>=4 and row["F_score"]==3:
        return "Potential Loyalist"
    elif row["R_score"]>=4:
      return "New Customer"

    elif row["R_score"]<=2 and row["F_score"]>=4:
        return "At Risk"
    else:
        return "Hibernating"

# apply segmentation to every customer
rfm["Customer_Segment"]=rfm.apply(
    segment_customer,
    axis=1
)

# display
print("\n Customer Segmentation:")
print(
    rfm[["customer_unique_id","R_score",
         "F_score",'M_score','Customer_Segment']].head(10)
)




# Count customers in each segment
segment_counts = rfm["Customer_Segment"].value_counts()

print("\nCustomer Segment Distribution:")
print(segment_counts)

# Calculate percentage
segment_percentage = (
    rfm["Customer_Segment"].value_counts(normalize=True) * 100
)

print("\nCustomer Segment Percentage:")
print(segment_percentage.round(2))


# Save RFM customer analysis
rfm.to_csv(
    "data/processed/customer_rfm.csv",
    index=False
)

print("\nRFM customer analysis saved successfully.")