import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DATA_DIR = os.path.join(PROJECT_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(PROJECT_DIR, "data", "processed")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
FIGURES_DIR = os.path.join(PROJECT_DIR, "reports", "figures")

RAW_DATA_FILE = os.path.join(RAW_DATA_DIR, "telco_churn.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")

TARGET_COLUMN = "Churn"
TEST_SIZE = 0.2
RANDOM_STATE = 42
