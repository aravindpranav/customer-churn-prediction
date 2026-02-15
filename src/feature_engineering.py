import pandas as pd


def create_features(df):
    # Average monthly spend (avoid division by zero for tenure=0)
    df['AvgMonthlySpend'] = df['TotalCharges'] / (df['tenure'] + 1)

    df['TenureGroup'] = pd.cut(
        df['tenure'],
        bins=[0, 12, 24, 48, 60, 72],
        labels=['0-1yr', '1-2yr', '2-4yr', '4-5yr', '5-6yr']
    )

    # Count how many optional services the customer has
    service_cols = [
        'PhoneService', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    df['NumServices'] = df[service_cols].apply(
        lambda row: sum(1 for val in row if val == 'Yes'), axis=1
    )

    df['HasProtection'] = (
        (df['OnlineSecurity'] == 'Yes') |
        (df['TechSupport'] == 'Yes') |
        (df['DeviceProtection'] == 'Yes')
    ).astype(int)

    contract_risk = {
        'Month-to-month': 2,
        'One year': 1,
        'Two year': 0
    }
    df['ContractRisk'] = df['Contract'].map(contract_risk)

    return df
