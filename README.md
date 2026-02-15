# Customer Churn Prediction

Predicting customer churn for a telecom company using the [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset. The goal is to identify customers likely to leave so the business can take proactive retention actions.

## Dataset

- **7,043 customers** with 21 features (demographics, account info, services subscribed)
- **Target**: `Churn` (Yes/No) — ~26% churn rate (imbalanced)
- Key predictors: contract type, tenure, monthly charges, internet service type

## Approach

1. **EDA** — Analyzed churn patterns across contract types, services, and tenure. Found that month-to-month contracts and fiber optic customers without security add-ons churn the most.

2. **Feature Engineering** — Created derived features like `AvgMonthlySpend`, `NumServices` (count of subscribed services), `HasProtection` (security/support flag), and `ContractRisk` score.

3. **Preprocessing** — Label encoding for binary columns, one-hot encoding for multi-category features, StandardScaler on numeric columns (tenure, charges).

4. **Modeling** — Trained 4 classifiers on SMOTE-balanced data:
   - Logistic Regression
   - Random Forest
   - Gradient Boosting
   - XGBoost

   Best model selected by AUC-ROC on the test set.

5. **Hyperparameter Tuning** — RandomizedSearchCV (50 iterations, 5-fold CV) on XGBoost.

6. **Deployment** — Streamlit app that takes customer details as input and returns churn probability with actionable risk factors.

## Project Structure

```
├── src/
│   ├── data_preprocessing.py    # Loading, cleaning, encoding, scaling
│   ├── feature_engineering.py   # Derived features
│   ├── train.py                 # Model training with SMOTE + model comparison
│   └── evaluate.py              # Metrics, confusion matrix, ROC curve
├── notebooks/
│   ├── 01_eda.py                # Exploratory data analysis
│   ├── 02_preprocessing.py      # Data pipeline
│   ├── 03_modeling.py           # Training and evaluation
│   └── hyperparameter_tuning.py # XGBoost tuning
├── app.py                       # Streamlit prediction app
├── config.py                    # Centralized paths and constants
├── data/                        # Raw and processed data (not in repo)
├── models/                      # Saved models (not in repo)
└── reports/figures/              # EDA plots
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place `telco_churn.csv` in `data/raw/`.

## Usage

Run the pipeline in order:

```bash
python notebooks/01_eda.py
python notebooks/02_preprocessing.py
python notebooks/03_modeling.py
```

Optional — tune XGBoost hyperparameters:

```bash
python notebooks/hyperparameter_tuning.py
```

Launch the prediction app:

```bash
streamlit run app.py
```

## Results

| Model               | AUC-ROC |
|---------------------|---------|
| Logistic Regression | ~0.84   |
| Random Forest       | ~0.83   |
| Gradient Boosting   | ~0.85   |
| XGBoost             | ~0.85   |

The best model is automatically saved to `models/best_model.pkl`.

## Tech Stack

Python, pandas, scikit-learn, XGBoost, imbalanced-learn (SMOTE), Streamlit, matplotlib, seaborn
# customer-churn-prediction
