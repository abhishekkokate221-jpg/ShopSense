import pandas as pd
import torch
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
a=torch.tensor(10)
print(a.ndim)
b=torch.tensor([10,20,30])
print(b.ndim)
c=torch.tensor([
    [1,2,3],
    [4,5,6]
])
print(c.ndim)
print("Scalar:",a)
print("Vector:",b)
print("Matrix:",c)
print("Vector Shape:",b.shape)
print("Matrix Shape:",c.shape)
print("Matrix Dimention:",c.ndim)
# inspect the churn dataset
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed"

df = pd.read_csv(DATA_PATH / "customer_churn_dataset.csv")

print("Dataset Shape:", df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nFirst 5 Rows:")
print(df.head())

import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed"

df = pd.read_csv(DATA_PATH / "customer_churn_dataset.csv")

features = ["Recency", "Frequency", "Monetary"]
target = "Purchased_Again"

X = df[features]
y = df[target]

print("Input Features:")
print(X.head())

print("\nTarget:")
print(y.head())

print("\nMissing Values:")
print(X.isnull().sum())

print("\nTarget Distribution:")
print(y.value_counts())

print("\nTarget Percentages:")
print(y.value_counts(normalize=True) * 100)

import pandas as pd
import torch

from pathlib import Path
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed"

df = pd.read_csv(DATA_PATH / "customer_churn_dataset.csv")

# Select input features and target
features = ["Recency", "Frequency", "Monetary"]
target = "Purchased_Again"

# Convert cutoff date into datetime
df["Cutoff_Date"] = pd.to_datetime(df["Cutoff_Date"])

# Preserve our earlier time-based split
train_mask = df["Cutoff_Date"] <= "2018-01-01"
test_mask = df["Cutoff_Date"] >= "2018-04-01"

X_train = df.loc[train_mask, features]
y_train = df.loc[train_mask, target]

X_test = df.loc[test_mask, features]
y_test = df.loc[test_mask, target]

# Standardize features using training data only
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert data into PyTorch tensors
X_train_tensor = torch.tensor(
    X_train_scaled, dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test_scaled, dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train.to_numpy(), dtype=torch.float32
).reshape(-1, 1)

y_test_tensor = torch.tensor(
    y_test.to_numpy(), dtype=torch.float32
).reshape(-1, 1)

print("Training Features:", X_train_tensor.shape)
print("Testing Features:", X_test_tensor.shape)

print("Training Target:", y_train_tensor.shape)
print("Testing Target:", y_test_tensor.shape)

print("Tensor Data Type:", X_train_tensor.dtype)
print("Training Positive Labels:", int(y_train_tensor.sum().item()))
print("Testing Positive Labels:", int(y_test_tensor.sum().item()))

# Create PyTorch datasets
train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

test_dataset = TensorDataset(
    X_test_tensor,
    y_test_tensor
)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=256,
    shuffle=False
)

# Inspect dataset and batches
print("\nTraining Dataset Size:", len(train_dataset))
print("Testing Dataset Size:", len(test_dataset))

print("Training Batches:", len(train_loader))
print("Testing Batches:", len(test_loader))

# Inspect one training batch
X_batch, y_batch = next(iter(train_loader))

print("\nTraining Batch Features:", X_batch.shape)
print("Training Batch Labels:", y_batch.shape)

class ShopSenseChurnModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),

            nn.Linear(16, 8),
            nn.ReLU(),

            nn.Linear(8, 1)
        )

    def forward(self, x):
        return self.network(x)

# Initialize the ShopSense churn model
model = ShopSenseChurnModel()

# Display model architecture
print("\nShopSense Neural Network:")
print(model)

# Pass one training batch through the model
sample_predictions = model(X_batch)

print("\nSample Predictions Shape:", sample_predictions.shape)
print("Sample Predictions:", sample_predictions[:5])

# Calculate class weights from training data
positive_count = y_train_tensor.sum()
negative_count = len(y_train_tensor) - positive_count

pos_weight = negative_count / positive_count

# Create loss function
criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

print("\nPositive Samples:", int(positive_count.item()))
print("Negative Samples:", int(negative_count.item()))
print("Positive Class Weight:", pos_weight.item())
model = ShopSenseChurnModel()

# Define optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nOptimizer:", optimizer)
print("Loss Function:", criterion)

# Train the neural network
epochs = 10

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()

        predictions = model(X_batch)

        loss = criterion(predictions, y_batch)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {average_loss:.4f}"
    )

from sklearn.metrics import classification_report, confusion_matrix

model.eval()

with torch.no_grad():
    test_logits = model(X_test_tensor)
    test_probabilities = torch.sigmoid(test_logits)
    test_predictions = (test_probabilities >= 0.5).int()

print("\nConfusion Matrix:")
print(confusion_matrix(y_test_tensor.numpy(), test_predictions.numpy()))

print("\nClassification Report:")
print(classification_report(
    y_test_tensor.numpy(),
    test_predictions.numpy(),
    zero_division=0
))
from sklearn.metrics import average_precision_score

pr_auc = average_precision_score(
    y_test_tensor.numpy(),
    test_probabilities.numpy()
)

print("Neural Network PR-AUC:", pr_auc)

MODEL_PATH = PROJECT_ROOT / "models" / "customer_churn_pytorch.pth"

torch.save(model.state_dict(), MODEL_PATH)

print("PyTorch model saved:", MODEL_PATH)

# Load the saved model
loaded_model = ShopSenseChurnModel()

loaded_model.load_state_dict(
    torch.load(MODEL_PATH, weights_only=True)
)

loaded_model.eval()

# Make predictions
with torch.no_grad():
    predictions = torch.sigmoid(
        loaded_model(X_test_tensor[:5])
    )

print("Customer Purchase Probabilities:")
print(predictions)
