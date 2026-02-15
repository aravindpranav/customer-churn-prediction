import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import PROCESSED_DATA_DIR, MODEL_PATH, TARGET_COLUMN

import pandas as pd
import joblib
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# ---- Load processed data ----
train_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train.csv"))
test_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "test.csv"))

X_train = train_df.drop(columns=[TARGET_COLUMN])
y_train = train_df[TARGET_COLUMN]
X_test = test_df.drop(columns=[TARGET_COLUMN])
y_test = test_df[TARGET_COLUMN]

# ---- Balance training data ----
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# ---- Hyperparameter search ----
param_grid = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [3, 5, 7, 9],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'min_child_weight': [1, 3, 5],
    'gamma': [0, 0.1, 0.2]
}

xgb = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

search = RandomizedSearchCV(
    xgb, param_grid,
    n_iter=50,
    scoring='roc_auc',
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

search.fit(X_train_bal, y_train_bal)

print(f"Best AUC-ROC: {search.best_score_:.4f}")
print(f"Best Params:  {search.best_params_}")

# Save tuned model
joblib.dump(search.best_estimator_, MODEL_PATH)
print(f"Tuned model saved to {MODEL_PATH}")
