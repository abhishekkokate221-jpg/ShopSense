import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
#load the customer data
df=pd.read_csv("data/processed/customer_rfm.csv")
# display informatin
print("Dataset_shape",df.shape)

print("\n first 5 records")
print(df.head())
# select numerical features for clustering
x=df[["Recency","Frequency","Monetary"]]

# display selected features
print("\n selected features:")
print(x.head())

print("\n features shape:",x.shape)

# initialize the standard scaler
scaler=StandardScaler()
#scale the selected feture
x_scaled=scaler.fit_transform(x)
#display th4 scale data
print("Scaled fetures:")
print(x_scaled[:5])

print("\n Scaled shape:",x_scaled.shape)

# check the standardization work
print("\nScaled feature means:")
print(x_scaled.mean(axis=0))

print("\nScaled feature standard deviations:")
print(x_scaled.std(axis=0))


#Elbow method

wcss=[]
for k in range(1,11):
    kmeans=KMeans(
     n_clusters=k,random_state=42,
     n_init=10   
    )
    kmeans.fit(x_scaled)
    wcss.append(kmeans.inertia_)

print("wcss values:")
print(wcss)

#plot the elbow curve using matplotlib.
import matplotlib.pyplot as plt

plt.figure(figsize=(5,3))

plt.plot(
    range(1, 11),
    wcss,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.title("Elbow Method - ShopSense")

plt.xticks(range(1, 11))
plt.grid(True)

# plt.savefig(
#     "reports/figures/customer_segmentation_elbow.png",
#     dpi=300,
#     bbox_inches="tight"
# )

# plt.close()

# print("Elbow chart saved successfully.")


# Silhouette Score
silhouette_scores = []

for k in range(2, 7):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(x_scaled)

    score = silhouette_score(
        x_scaled,
        labels,
        sample_size=5000,
        random_state=42
    )

    silhouette_scores.append((k, score))

print("\nSilhouette Scores:")
print(silhouette_scores)

 # Plot Silhouette Scores

k_values = [item[0] for item in silhouette_scores]
score_values = [item[1] for item in silhouette_scores]

plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    score_values,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score - ShopSense")

plt.xticks(k_values)
plt.grid(True)

# plt.savefig(
#     "reports/figures/silhouette_scores.png",
#     dpi=300,
#     bbox_inches="tight"
# )

plt.close()
# Final K-Means model (initially testing K=2)

kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(x_scaled)

# Count customers in each cluster
print("\nCustomer count per cluster:")
print(df["Cluster"].value_counts().sort_index())


# Analyze customer clusters

cluster_summary = df.groupby("Cluster").agg(
    Customer_Count=("customer_unique_id", "count"),
    Avg_Recency=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean")
)

print("\nCluster Summary:")
print(cluster_summary.round(2))



# Test K-Means with 4 clusters

kmeans_4 = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["Cluster_4"] = kmeans_4.fit_predict(x_scaled)

# Analyze 4 clusters
cluster_summary_4 = df.groupby("Cluster_4").agg(
    Customer_Count=("customer_unique_id", "count"),
    Avg_Recency=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean")
)

print("\nK=4 Cluster Summary:")
print(cluster_summary_4.round(2))

print("\nMonetary distribution by cluster:")

print(
    df.groupby("Cluster_4")["Monetary"]
    .describe()
    .round(2)
)
# Assign business labels to clusters

cluster_labels = {
    0: "Recent One-Time Buyers",
    1: "Inactive One-Time Buyers",
    2: "High-Spending Buyers",
    3: "Repeat Buyers"
}

df["Customer_Segment_KMeans"] = (
    df["Cluster_4"].map(cluster_labels)
)

print("\nCustomer Segmentation Results:")

print(
    df[
        ["customer_unique_id", "Cluster_4",
         "Customer_Segment_KMeans"]
    ].head(10)
)

# Save final customer segmentation

output_path = "data/processed/customer_segmentation.csv"

df.to_csv(output_path, index=False)

print("\nCustomer segmentation saved successfully.")
print("File:", output_path)

# Customer Segment Distribution

import matplotlib.pyplot as plt

segment_counts = df["Customer_Segment_KMeans"].value_counts()

plt.figure(figsize=(10, 6))

plt.bar(
    segment_counts.index,
    segment_counts.values
)

plt.xlabel("Customer Segments")
plt.ylabel("Number of Customers")
plt.title("ShopSense - Customer Segment Distribution")

plt.xticks(rotation=20)
plt.grid(axis="y")

plt.savefig(
    "reports/figures/customer_segment_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Customer distribution chart saved.")