

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
)

# CONFIG — change this if your CSV is in a different location

CSV_PATH = "iris_dataset.csv"   # <-- update this path if needed

# STEP 1: INPUT — Load and understand the dataset

df = pd.read_csv(CSV_PATH)

feature_cols = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
target_col = "species"

X = df[feature_cols].values
y = df[target_col].astype("category").cat.codes.values  # encode species -> 0,1,2
target_names = df[target_col].astype("category").cat.categories.tolist()

print("=" * 60)
print("STEP 1: INPUT — Dataset Overview")
print("=" * 60)
print(f"Samples: {df.shape[0]}, Features: {len(feature_cols)}, Classes: {len(target_names)}")
print("\nFirst 5 rows:")
print(df.head())
print("\nClass distribution:")
print(df[target_col].value_counts())

# STEP 2: PROCESS — Train/Test split (80/20, shuffled) + Scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y
)

# Gatekeeper Rule: Scale AFTER splitting (fit only on train, transform both)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n" + "=" * 60)
print("STEP 2: PROCESS — Train/Test Split & Scaling")
print("=" * 60)
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples:  {X_test.shape[0]}")
print("Feature scaling applied (StandardScaler: mean=0, variance=1)")

# STEP 3: PROCESS — Choosing optimal K (the "Elbow" method)
error_rates = []
k_range = range(1, 21)
for k in k_range:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_scaled, y_train)
    pred_temp = knn_temp.predict(X_test_scaled)
    error_rates.append(np.mean(pred_temp != y_test))

optimal_k = k_range[np.argmin(error_rates)]

plt.figure(figsize=(8, 5))
plt.plot(k_range, error_rates, marker="o", linestyle="--", color="steelblue")
plt.axvline(optimal_k, color="orange", linestyle=":", label=f"Optimal K = {optimal_k}")
plt.title("Tuning the Engine: Choosing K")
plt.xlabel("K Value")
plt.ylabel("Error Rate")
plt.legend()
plt.tight_layout()
plt.savefig("k_tuning.png", dpi=150)   # saves in current working directory
plt.show()                              # displays inline (e.g., in Colab/Jupyter)
plt.close()

print("\n" + "=" * 60)
print("STEP 3: Tuning K")
print("=" * 60)
print(f"Optimal K found: {optimal_k}")

# STEP 4: PROCESS — Instantiate, Fit, Predict (scikit-learn workflow)
model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train_scaled, y_train)             # FIT: memorize the map
predictions = model.predict(X_test_scaled)      # PREDICT: apply logic

# STEP 5: OUTPUT — Validation (Confusion Matrix + F1 Score)
acc = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="weighted")
cm = confusion_matrix(y_test, predictions)

print("\n" + "=" * 60)
print("STEP 4 & 5: OUTPUT — Model Training & Validation")
print("=" * 60)
print(f"Model: KNeighborsClassifier (K={optimal_k})")
print(f"Accuracy:      {acc:.4f}")
print(f"F1 Score (wt): {f1:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=target_names))

# Plot confusion matrix
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=target_names, yticklabels=target_names
)
plt.title(f"Confusion Matrix (KNN, K={optimal_k})")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)   
plt.show()                                      
plt.close()

print("\nSaved plots: k_tuning.png, confusion_matrix.png")
print("\nPROJECT 2 PIPELINE COMPLETE")
