import pandas as pd
import numpy as np
import joblib

def analyze_nulls(df):
    null_counts = df.isnull().sum()
    null_percent = (df.isnull().sum() / len(df) * 100).round(2)
    
    null_df = pd.DataFrame({
        'Null Count': null_counts,
        'Null %': null_percent
    })
    
    null_df = null_df[null_df['Null Count'] > 0].sort_values('Null %', ascending=False)
    print(null_df)
    print(f"\nTotal rows: {len(df)}")

def clean_f1_data(df):
    df = df.copy()
    
    if 'Q2_seconds' in df.columns:
        df['MadeQ2'] = df['Q2_seconds'].notna().astype(int)
    
    if 'Q3_seconds' in df.columns:
        df['MadeQ3'] = df['Q3_seconds'].notna().astype(int)
    
    for fp in ['FP1', 'FP2', 'FP3']:
        col = f'{fp}_BestLap'
        if col in df.columns:
            df[f'Did{fp}'] = df[col].notna().astype(int)
    
    df = df.drop(columns=['Q2_seconds', 'Q3_seconds'], errors='ignore')
    
    if 'Q1_seconds' in df.columns:
        df['Q1_seconds'] = df.groupby(['Year', 'Event'])['Q1_seconds'].transform(
            lambda x: x.fillna(x.max() + 3) if x.notna().any() else x
        )
        df['Q1_seconds'] = df['Q1_seconds'].fillna(df['Q1_seconds'].median())
    
    practice_cols = ['FP1_BestLap', 'FP2_BestLap', 'FP3_BestLap',
                     'FP1_AvgLap', 'FP2_AvgLap', 'FP3_AvgLap']
    
    for col in practice_cols:
        if col in df.columns:
            df[col] = df.groupby(['Year', 'Event'])[col].transform(
                lambda x: x.fillna(x.max() + 3) if x.notna().any() else x
            )
            df[col] = df[col].fillna(df[col].median())
    
    for col in ['FP1_Laps', 'FP2_Laps', 'FP3_Laps']:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    defaults = {
        'DriverAvgPosition_Last5': 15,
        'DriverAvgQuali_Last5': 15,
        'TeamAvgPosition_Last5': 15,
        'DriverWins_Season': 0,
        'DriverPodiums_Season': 0,
    }
    
    for col, default in defaults.items():
        if col in df.columns:
            df[col] = df[col].fillna(default)
    
    if 'QualiToGridDiff' in df.columns:
        df['QualiToGridDiff'] = df['QualiToGridDiff'].fillna(0)
    
    for col in ['FP_BestLap_Relative', 'Quali_Relative']:
        if col in df.columns:
            df[col] = df.groupby(['Year', 'Event'])[col].transform(
                lambda x: x.fillna(x.max() + 2) if x.notna().any() else 5
            )
            df[col] = df[col].fillna(5)
    
    if 'FP_BestLap' in df.columns:
        fp_cols = ['FP1_BestLap', 'FP2_BestLap', 'FP3_BestLap']
        available = [c for c in fp_cols if c in df.columns]
        if available:
            df['FP_BestLap'] = df[available].min(axis=1)
    
    critical = ['GridPosition', 'QualiPosition', 'RacePosition']
    existing_critical = [c for c in critical if c in df.columns]
    df = df.dropna(subset=existing_critical)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    
    return df

def get_feature_columns(df):
    exclude = ['Driver', 'Team', 'Year', 'Event', 'RacePosition', 'DriverNumber']
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in exclude]
    return feature_cols


if __name__ == "__main__":
    print("Loading data...")
    df = pd.read_csv('f1_prediction_dataset.csv')
    
    print("\nBefore cleaning:")
    analyze_nulls(df)
    
    df_clean = clean_f1_data(df)
    feature_cols = get_feature_columns(df_clean)
    
    print(f"\nAfter cleaning: {len(df_clean)} rows, {len(df_clean.columns)} columns")
    print(f"Features: {len(feature_cols)}")
    print(f"Nulls remaining: {df_clean.select_dtypes(include=[np.number]).isna().sum().sum()}")
    
    df_clean.to_csv('f1_prediction_dataset_clean.csv', index=False)
    joblib.dump(feature_cols, 'feature_cols.pkl')
    
    print("\nSaved: f1_prediction_dataset_clean.csv")
    print("Saved: feature_cols.pkl")