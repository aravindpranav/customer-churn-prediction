import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import MODEL_PATH

from src.data_preprocessing import load_and_clean, encode_features, split_and_scale
from src.feature_engineering import create_features


def train_models(X_train, X_test, y_train, y_test):
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
    print(f"After SMOTE:  {y_train_bal.value_counts().to_dict()}\n")

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
        'XGBoost': XGBClassifier(
            n_estimators=200, learning_rate=0.1,
            use_label_encoder=False, eval_metric='logloss', random_state=42
        ),
    }

    results = {}
    best_auc = 0
    best_model = None
    best_name = ""

    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training: {name}")
        print('='*50)

        model.fit(X_train_bal, y_train_bal)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_prob)
        results[name] = {
            'model': model,
            'auc_roc': auc,
            'predictions': y_pred,
            'probabilities': y_prob
        }

        print(classification_report(y_test, y_pred))
        print(f"AUC-ROC: {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_name = name

    print(f"\nBest Model: {best_name} (AUC-ROC: {best_auc:.4f})")

    joblib.dump(best_model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    return results, best_model


if __name__ == "__main__":
    from config import RAW_DATA_FILE
    df = load_and_clean(RAW_DATA_FILE)
    df = create_features(df)
    df = encode_features(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
    results, best = train_models(X_train, X_test, y_train, y_test)
