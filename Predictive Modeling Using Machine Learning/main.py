# ============================================
# Predictive Modeling Using Machine Learning
# ============================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# ============================================
# Create Folders if Not Exists
# ============================================

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ============================================
# Load Dataset
# ============================================

data = pd.read_excel(
    r"E:\Predictive Modeling Using Machine Learning\data\predictive_modeling_dataset.xlsx"
)

print("Dataset Loaded Successfully\n")

print(data.head())

# ============================================
# Features and Target
# ============================================

X = data.drop("target", axis=1)
y = data["target"]

# ============================================
# Split Dataset
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================
# Feature Scaling
# ============================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================================
# Create Models
# ============================================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

# ============================================
# Train and Evaluate Models
# ============================================

best_model = None
best_accuracy = 0
best_model_name = ""

for name, model in models.items():

    print("\n================================")
    print(f"Training Model: {name}")
    print("================================")

    # Train Model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, predictions)

    print(f"\nAccuracy: {accuracy:.4f}")

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    print("\nConfusion Matrix:")
    print(cm)

    # Save Best Model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name

# ============================================
# Save Best Model
# ============================================

joblib.dump(best_model, "models/best_model.pkl")

print("\n================================")
print(f"Best Model: {best_model_name}")
print(f"Best Accuracy: {best_accuracy:.4f}")
print("Model Saved Successfully")
print("================================")

# ============================================
# Final Predictions
# ============================================

y_pred = best_model.predict(X_test)

# ============================================
# Confusion Matrix Visualization
# ============================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/confusion_matrix.png")

plt.show()

# ============================================
# ROC Curve
# ============================================

if hasattr(best_model, "predict_proba"):

    probabilities = best_model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, probabilities)

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))

    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")

    plt.plot([0, 1], [0, 1], linestyle='--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend()

    plt.savefig("outputs/roc_curve.png")

    plt.show()

# ============================================
# Save Results
# ============================================

with open("outputs/model_results.txt", "w") as file:

    file.write(f"Best Model: {best_model_name}\n")
    file.write(f"Best Accuracy: {best_accuracy:.4f}\n")

print("\nResults Saved Successfully")