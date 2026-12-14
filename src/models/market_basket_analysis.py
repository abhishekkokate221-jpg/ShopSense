import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori,association_rules

# Load dataset
df = pd.read_csv("data/processed/shopsense_main.csv")

# Keep delivered orders
df = df[df["order_status"] == "delivered"].copy()

# Keep only required columns
df = df[["order_id", "product_category_name"]]

# Remove missing product categories
df = df.dropna(subset=["product_category_name"])

print("Dataset shape:", df.shape)
print(df.head(10))

# Group product categories by order
transactions = (
    df.groupby("order_id")["product_category_name"]
    .apply(list)
    .tolist()
)

print("Total transactions:", len(transactions))

print("\nFirst 5 transactions:")
for transaction in transactions[:5]:
    print(transaction)

#convert the transication data into a boolean matrix
encoder=TransactionEncoder()

encoder_array=encoder.fit(transactions).transform(transactions)
#convert into dataframe
basket_df=pd.DataFrame(
    encoder_array,
    columns=encoder.columns_
)
print("\n encoder basket shape:",basket_df.shape)
print("first 5 row:",basket_df.head())

#find frequent data using apriori
frequent_itemsets=apriori(
    basket_df,
    min_support=0.001,
    use_colnames=True

)

print("frequent itemsets:",frequent_itemsets.head(10))
print("\n length of total frequent itemset :",len(frequent_itemsets))

# Calculate the number of items in each itemset
frequent_itemsets["length"] = (
    frequent_itemsets["itemsets"].apply(len)
)

print("\nItemset length distribution:")
print(frequent_itemsets["length"].value_counts().sort_index())

print("\nFrequent combinations (2 or more categories):")
print(
    frequent_itemsets[
        frequent_itemsets["length"] >= 2
    ].sort_values("support", ascending=False)
)
frequent_itemsets = apriori(
    basket_df,
    min_support=0.0001,
    use_colnames=True
)

frequent_itemsets["length"] = (
    frequent_itemsets["itemsets"].apply(len)
)

print("Itemset length distribution:")
print(
    frequent_itemsets["length"]
    .value_counts()
    .sort_index()
)

print("\nFrequent combinations:")
print(
    frequent_itemsets[
        frequent_itemsets["length"] >= 2
    ].sort_values("support", ascending=False).head(20)
)

# Display actual category combinations
pairs = frequent_itemsets[
    frequent_itemsets["length"] == 2
].sort_values("support", ascending=False)

for _, row in pairs.iterrows():
    categories = list(row["itemsets"])

    print(
        f"{categories[0]} + {categories[1]} "
        f"| Support: {row['support']:.6f} "
        f"| Orders: {round(row['support'] * len(transactions))}"
    )

# Generate association rules
rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.01
)

# Sort rules by lift
rules = rules.sort_values(
    by="lift",
    ascending=False
)

print("\nAssociation Rules:")
print(
    rules[
        ["antecedents", "consequents",
         "support", "confidence", "lift"]
    ].head(20)
)

print("\nTotal association rules:", len(rules))

for _, row in rules.iterrows():
    print("--------------------------------")
    print("If customer buys:", list(row["antecedents"]))
    print("Then customer also buys:", list(row["consequents"]))
    print(f"Support: {row['support']:.6f}")
    print(f"Confidence: {row['confidence']:.4f}")
    print(f"Lift: {row['lift']:.4f}")


# Save frequent itemsets
frequent_itemsets.to_csv(
    "data/processed/frequent_itemsets.csv",
    index=False
)

# Save association rules
rules.to_csv(
    "data/processed/association_rules.csv",
    index=False
)

print("\nMarket Basket Analysis completed.")
print("Frequent itemsets and association rules saved.")