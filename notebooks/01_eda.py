import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import RAW_DATA_FILE, FIGURES_DIR

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(RAW_DATA_FILE)

# ---- Basic Info ----
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())

# ---- Fix TotalCharges (has blank strings instead of NaN) ----
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(f"Missing TotalCharges: {df['TotalCharges'].isnull().sum()}")

# ---- Target Distribution ----
fig, ax = plt.subplots(figsize=(6, 4))
df['Churn'].value_counts().plot(kind='bar', color=['#2ecc71', '#e74c3c'], ax=ax)
ax.set_title('Churn Distribution')
ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'churn_distribution.png'), dpi=150)
plt.show()

# ~26% churn rate — imbalanced dataset, will need SMOTE later

# ---- Churn vs Numeric Features ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, col in enumerate(['tenure', 'MonthlyCharges', 'TotalCharges']):
    sns.boxplot(data=df, x='Churn', y=col, ax=axes[i], palette=['#2ecc71', '#e74c3c'])
    axes[i].set_title(f'{col} by Churn')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'numeric_vs_churn.png'), dpi=150)
plt.show()

# ---- Churn vs Categorical Features ----
cat_cols = ['Contract', 'InternetService', 'PaymentMethod', 'TechSupport']
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for i, col in enumerate(cat_cols):
    ax = axes[i // 2][i % 2]
    pd.crosstab(df[col], df['Churn'], normalize='index').plot(
        kind='bar', stacked=True, ax=ax, color=['#2ecc71', '#e74c3c']
    )
    ax.set_title(f'Churn Rate by {col}')
    ax.set_ylabel('Proportion')
    ax.legend(title='Churn')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'categorical_vs_churn.png'), dpi=150)
plt.show()

# ---- Correlation Heatmap ----
numeric_df = df.select_dtypes(include=[np.number])
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(numeric_df.corr(), annot=True, cmap='RdBu_r', center=0, ax=ax)
ax.set_title('Correlation Heatmap')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'correlation_heatmap.png'), dpi=150)
plt.show()
