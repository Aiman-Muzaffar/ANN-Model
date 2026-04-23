"""
train_ann.py
ANN-Based Student Performance Evaluator
Tasks 1, 3, 4, 5, 6, 8
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────
# TASK 1 – Understand the Dataset
# ─────────────────────────────────────────────────
print("=" * 60)
print("TASK 1 – DATASET OVERVIEW")
print("=" * 60)

df = pd.read_excel("dataset.xlsx")

print("\n📋 First 5 rows:")
print(df.head().to_string())

print(f"\n📐 Shape: {df.shape[0]} rows × {df.shape[1]} columns")

print("\n🏷️  Column names:", df.columns.tolist())

print("\n📊 Column descriptions:")
descriptions = {
    "attendance":   "Attendance percentage (0–100)",
    "assignment":   "Assignment marks (0–100)",
    "quiz":         "Quiz marks (0–100)",
    "mid":          "Mid-term marks (0–100)",
    "study_hours":  "Weekly study hours",
    "result":       "Pass (1) / Fail (0) – TARGET VARIABLE",
}
for col, desc in descriptions.items():
    print(f"  • {col:15s}: {desc}")

print("\n🎯 Problem type: CLASSIFICATION")
print("  Reason: 'result' is binary (0 = Fail, 1 = Pass).")
print("  We predict a discrete class, not a continuous value.")
print(f"\n  Class distribution:\n{df['result'].value_counts().rename({1:'Pass',0:'Fail'}).to_string()}")

# ─────────────────────────────────────────────────
# TASK 3 – Data Preprocessing
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 3 – DATA PREPROCESSING")
print("=" * 60)

X = df.drop(columns=["result"])
y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\n✅ Training samples : {len(X_train)}")
print(f"✅ Testing  samples : {len(X_test)}")
print(f"\n📏 Scaling applied  : StandardScaler")
print("  Why scaling is required in ANN:")
print("  • ANN weights are updated via gradient descent.")
print("  • Features on large scales (e.g. attendance 0–100)")
print("    dominate those on small scales (study_hours 0–20).")
print("  • Scaling makes all features contribute equally,")
print("    leading to faster convergence and better accuracy.")

# ─────────────────────────────────────────────────
# TASK 4 – Build ANN Model
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 4 – ANN ARCHITECTURE")
print("=" * 60)

# Architecture: 5 inputs → 64 → 32 → 1 output (sigmoid)
model = MLPClassifier(
    hidden_layer_sizes=(64, 32),   # Two hidden layers
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    verbose=False
)

print("\n🏗️  ANN Design:")
print("  Input  layer : 5 neurons  (one per feature)")
print("  Hidden layer 1 : 64 neurons, ReLU activation")
print("  Hidden layer 2 : 32 neurons, ReLU activation")
print("  Output layer   : 1 neuron,  Sigmoid (binary classification)")

print("\n📚 Concepts:")
print("  Neurons          : Basic units; each computes a weighted sum")
print("                     of its inputs then applies an activation fn.")
print("  Activation fns   : Introduce non-linearity. ReLU = max(0,x).")
print("                     Without them, the net is just linear algebra.")
print("  Hidden layers    : Extract increasingly abstract features from")
print("                     raw inputs so the output can be learned.")

# ─────────────────────────────────────────────────
# TASK 5 – Train
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 5 – TRAINING")
print("=" * 60)

model.fit(X_train_scaled, y_train)

print(f"\n✅ Training complete!")
print(f"  Iterations run     : {model.n_iter_}")
best_loss = model.best_loss_ if model.best_loss_ is not None else model.loss_
print(f"  Loss at convergence: {best_loss:.4f}")
print(f"  Early stopping     : {'Yes' if model.n_iter_ < 500 else 'No'}")

# ─────────────────────────────────────────────────
# TASK 6 – Evaluate
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 6 – MODEL EVALUATION")
print("=" * 60)

y_pred = model.predict(X_test_scaled)
acc    = accuracy_score(y_test, y_pred)
cm     = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=["Fail","Pass"])

print(f"\n🎯 Accuracy : {acc*100:.2f}%")
print("  Accuracy = correct predictions / total predictions")
print("  A high accuracy means the model correctly classifies")
print("  most students as Pass or Fail on unseen data.\n")

print("📉 Confusion Matrix:")
print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
print("  FP = predicted Pass but actually Fail (false optimism)")
print("  FN = predicted Fail but actually Pass (false alarm)\n")

print("📋 Classification Report:")
print(report)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Fail","Pass"],
            yticklabels=["Fail","Pass"], ax=ax)
ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()
print("  📊 Confusion matrix saved → confusion_matrix.png")

# ─────────────────────────────────────────────────
# TASK 8 – Save Model & Scaler
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 8 – SAVING MODEL")
print("=" * 60)

joblib.dump(model,  "model.joblib")
joblib.dump(scaler, "scaler.joblib")

print("\n✅ model.joblib  – saved (trained ANN weights)")
print("✅ scaler.joblib – saved (fitted StandardScaler)")
print("\n  Why save BOTH?")
print("  • model.joblib  : the learned function f(x)→y.")
print("  • scaler.joblib : the exact mean/std used during training.")
print("  • If we scale new inputs differently, predictions break.")
print("  • Both must be loaded together at inference time.")
print("\nDone! ✅")
