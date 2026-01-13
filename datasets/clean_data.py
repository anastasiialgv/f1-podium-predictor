"""
Clean F1 Data
-------------
Prepares raw session data for machine learning:
- Creates indicator flags for missing sessions (MadeQ2, MadeQ3, etc.)
- Fills missing lap times with slowest time + penalty
- Fills missing historical stats with defaults
- Drops rows missing critical data
- Generates column descriptions for documentation

The output is a clean dataset with no null values, ready for training.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# Column descriptions for documentation
# Helps users understand what each feature means
COLUMN_DESCRIPTIONS = {
    # Identifiers
    'Driver': 'Three-letter driver abbreviation (e.g., VER, HAM, NOR)',
    'DriverNumber': 'Car number assigned to driver',
    'Team': 'Constructor/team name (e.g., Red Bull Racing, Mercedes)',
    'Year': 'Season year',
    'Event': 'Grand Prix name (e.g., Monaco Grand Prix)',
    
    # Qualifying data
    'QualiPosition': 'Final qualifying position (1-20)',
    'Q1_seconds': 'Q1 lap time in seconds (all drivers participate)',
    'MadeQ2': 'Flag: 1 if driver advanced to Q2, 0 if eliminated in Q1',
    'MadeQ3': 'Flag: 1 if driver advanced to Q3, 0 if eliminated earlier',
    
    # Practice data
    'FP1_BestLap': 'Best lap time in Free Practice 1 (seconds)',
    'FP2_BestLap': 'Best lap time in Free Practice 2 (seconds)',
    'FP3_BestLap': 'Best lap time in Free Practice 3 (seconds)',
    'FP1_AvgLap': 'Average lap time in Free Practice 1 (seconds)',
    'FP2_AvgLap': 'Average lap time in Free Practice 2 (seconds)',
    'FP3_AvgLap': 'Average lap time in Free Practice 3 (seconds)',
    'FP1_Laps': 'Number of laps completed in FP1',
    'FP2_Laps': 'Number of laps completed in FP2',
    'FP3_Laps': 'Number of laps completed in FP3',
    'DidFP1': 'Flag: 1 if driver participated in FP1, 0 if missed',
    'DidFP2': 'Flag: 1 if driver participated in FP2, 0 if missed',
    'DidFP3': 'Flag: 1 if driver participated in FP3, 0 if missed',
    'FP_BestLap': 'Best lap time across all practice sessions (seconds)',
    
    # Race data
    'GridPosition': 'Starting position on the grid (1-20, may differ from quali due to penalties)',
    'RacePosition': 'Final race finishing position (TARGET VARIABLE)',
    
    # Relative performance
    'FP_BestLap_Relative': 'Gap to fastest practice lap (seconds, 0 = fastest)',
    'Quali_Relative': 'Gap to pole position in qualifying (seconds, 0 = pole)',
    'QualiToGridDiff': 'Grid position minus quali position (positive = penalty applied)',
    
    # Historical stats
    'DriverAvgPosition_Last5': 'Driver average finish position in last 5 races',
    'DriverAvgQuali_Last5': 'Driver average qualifying position in last 5 races',
    'TeamAvgPosition_Last5': 'Team average finish position in last 5 races',
    'DriverWins_Season': 'Number of wins by driver in current season',
    'DriverPodiums_Season': 'Number of podiums (top 3) by driver in current season',
}


def analyze_nulls(df):
    """Print summary of null values in dataset."""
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
    """
    Clean raw F1 data for machine learning.
    
    Strategy for handling nulls:
    1. Create indicator flags before dropping columns (preserve information)
    2. Fill lap times with slowest + 3 seconds (reasonable penalty)
    3. Fill historical stats with mid-pack defaults
    4. Drop rows missing critical data (grid, quali, race position)
    5. Fill any remaining nulls with column median
    """
    df = df.copy()
    
    # Create flags for Q2/Q3 advancement before dropping times
    # This preserves info about who was fast enough to advance
    if 'Q2_seconds' in df.columns:
        df['MadeQ2'] = df['Q2_seconds'].notna().astype(int)
    
    if 'Q3_seconds' in df.columns:
        df['MadeQ3'] = df['Q3_seconds'].notna().astype(int)
    
    # Create flags for practice participation
    # Drivers sometimes miss sessions due to crashes, illness, etc.
    for fp in ['FP1', 'FP2', 'FP3']:
        col = f'{fp}_BestLap'
        if col in df.columns:
            df[f'Did{fp}'] = df[col].notna().astype(int)
    
    # Drop Q2/Q3 times (replaced by flags)
    df = df.drop(columns=['Q2_seconds', 'Q3_seconds'], errors='ignore')
    
    # Fill Q1 times: use slowest time + 3 seconds for drivers who didn't set a time
    # This makes sense because they would have been slower anyway
    if 'Q1_seconds' in df.columns:
        df['Q1_seconds'] = df.groupby(['Year', 'Event'])['Q1_seconds'].transform(
            lambda x: x.fillna(x.max() + 3) if x.notna().any() else x
        )
        df['Q1_seconds'] = df['Q1_seconds'].fillna(df['Q1_seconds'].median())
    
    # Fill practice lap times with same logic
    practice_cols = ['FP1_BestLap', 'FP2_BestLap', 'FP3_BestLap',
                     'FP1_AvgLap', 'FP2_AvgLap', 'FP3_AvgLap']
    
    for col in practice_cols:
        if col in df.columns:
            df[col] = df.groupby(['Year', 'Event'])[col].transform(
                lambda x: x.fillna(x.max() + 3) if x.notna().any() else x
            )
            df[col] = df[col].fillna(df[col].median())
    
    # Fill lap counts with 0 (didn't participate)
    for col in ['FP1_Laps', 'FP2_Laps', 'FP3_Laps']:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    # Fill historical stats with mid-pack defaults
    # New drivers or first race of season won't have history
    defaults = {
        'DriverAvgPosition_Last5': 15,      # Mid-pack assumption
        'DriverAvgQuali_Last5': 15,
        'TeamAvgPosition_Last5': 15,
        'DriverWins_Season': 0,             # No wins yet
        'DriverPodiums_Season': 0,
    }
    
    for col, default in defaults.items():
        if col in df.columns:
            df[col] = df[col].fillna(default)
    
    # Grid penalties: 0 means no change from quali position
    if 'QualiToGridDiff' in df.columns:
        df['QualiToGridDiff'] = df['QualiToGridDiff'].fillna(0)
    
    # Fill relative performance gaps
    for col in ['FP_BestLap_Relative', 'Quali_Relative']:
        if col in df.columns:
            df[col] = df.groupby(['Year', 'Event'])[col].transform(
                lambda x: x.fillna(x.max() + 2) if x.notna().any() else 5
            )
            df[col] = df[col].fillna(5)
    
    # Calculate combined best practice lap
    if 'FP_BestLap' in df.columns:
        fp_cols = ['FP1_BestLap', 'FP2_BestLap', 'FP3_BestLap']
        available = [c for c in fp_cols if c in df.columns]
        if available:
            df['FP_BestLap'] = df[available].min(axis=1)
    
    # Drop rows missing critical data
    # Can't predict without knowing grid position and race result
    critical = ['GridPosition', 'QualiPosition', 'RacePosition']
    existing_critical = [c for c in critical if c in df.columns]
    df = df.dropna(subset=existing_critical)
    
    # Final cleanup: fill any remaining nulls with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    
    return df


def get_feature_columns(df):
    """Get list of columns to use as features (exclude identifiers and target)."""
    exclude = ['Driver', 'Team', 'Year', 'Event', 'RacePosition', 'DriverNumber']
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in exclude]
    return feature_cols


def save_column_descriptions(df, output_path):
    """Save column descriptions to a text file for documentation."""
    with open(output_path, 'w') as f:
        f.write("F1 Prediction Dataset - Column Descriptions\n")
        f.write("=" * 50 + "\n\n")
        
        for col in df.columns:
            desc = COLUMN_DESCRIPTIONS.get(col, 'No description available')
            f.write(f"{col}\n")
            f.write(f"  {desc}\n\n")


if __name__ == "__main__":
    print("Loading data...")
    input_path = Path('f1_prediction_dataset.csv')
    df = pd.read_csv(input_path)
    
    print("\nBefore cleaning:")
    analyze_nulls(df)
    
    df_clean = clean_f1_data(df)
    feature_cols = get_feature_columns(df_clean)
    
    print(f"\nAfter cleaning: {len(df_clean)} rows, {len(df_clean.columns)} columns")
    print(f"Features: {len(feature_cols)}")
    print(f"Nulls remaining: {df_clean.select_dtypes(include=[np.number]).isna().sum().sum()}")
    
    # Save cleaned data
    output_dir = Path('datasets')
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'f1_prediction_dataset_clean.csv'
    
    df_clean.to_csv(output_path, index=False)
    
    # Save column descriptions
    desc_path = Path('column_descriptions.txt')
    save_column_descriptions(df_clean, desc_path)
    print(f"Saved: {desc_path}")