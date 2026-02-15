import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import PROCESSED_DATA_DIR, TARGET_COLUMN

import pandas as pd
from src.train import train_models
from src.evaluate import evaluate_model, plot_confusion_matrix, plot_roc_curve

# ---- Load Processed Data ----
train_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train.csv"))
test_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "test.csv"))

X_train = train_df.drop(columns=[TARGET_COLUMN])
y_train = train_df[TARGET_COLUMN]
X_test = test_df.drop(columns=[TARGET_COLUMN])
y_test = test_df[TARGET_COLUMN]

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ---- Train & Compare Models ----
results, best_model = train_models(X_train, X_test, y_train, y_test)

# ---- Best Model Evaluation ----
metrics = evaluate_model(best_model, X_test, y_test)
print("\n--- Best Model Metrics ---")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")

plot_confusion_matrix(best_model, X_test, y_test)
plot_roc_curve(best_model, X_test, y_test)
