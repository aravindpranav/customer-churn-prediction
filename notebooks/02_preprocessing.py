import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import RAW_DATA_FILE, PROCESSED_DATA_DIR

import pandas as pd
from src.data_preprocessing import load_and_clean, encode_features, split_and_scale

# ---- Load & Clean ----
df = load_and_clean(RAW_DATA_FILE)
print(df.head())

# ---- Encode Categoricals ----
df = encode_features(df)
print(df.head())

# ---- Train/Test Split & Scaling ----
X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ---- Save Processed Data ----
train_df = pd.concat([X_train, y_train], axis=1)
test_df = pd.concat([X_test, y_test], axis=1)

train_df.to_csv(os.path.join(PROCESSED_DATA_DIR, "train.csv"), index=False)
test_df.to_csv(os.path.join(PROCESSED_DATA_DIR, "test.csv"), index=False)
print("Processed data saved!")
