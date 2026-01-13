"""
Train F1 Race Predictor
-----------------------
Trains a Gradient Boosting model to predict race finishing positions.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib
from pathlib import Path

def train_and_save():
    print("Loading data...")
    # Check if file exists relative to this script
    current_dir = Path(__file__).parent
    dataset_path = current_dir / 'datasets' / 'f1_prediction_dataset_clean.csv'
    
    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}")
        return

    # 1. Load Data
    df = pd.read_csv(dataset_path)

    # 2. Define Features
    exclude_cols = ['Driver', 'Team', 'Year', 'Event', 'RacePosition', 'DriverNumber']
    feature_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                    if col not in exclude_cols]

    # 3. Handle Nulls
    cols_to_fill = [c for c in feature_cols if c in df.columns]
    if len(cols_to_fill) > 0:
        df[cols_to_fill] = df[cols_to_fill].fillna(df[cols_to_fill].median())

    # ---------------------------------------------------------
    # SPLITTING LOGIC
    # ---------------------------------------------------------
    unique_races = df[['Year', 'Event']].drop_duplicates().sort_values('Year')
    train_races, test_races = train_test_split(unique_races, test_size=0.2, shuffle=False)

    print(f"Total Races: {len(unique_races)}")
    print(f"Training on {len(train_races)} races.")
    print(f"Testing on {len(test_races)} races.")

    train_df = df.merge(train_races, on=['Year', 'Event'])
    test_df = df.merge(test_races, on=['Year', 'Event'])

    X_train = train_df[feature_cols]
    y_train = train_df['RacePosition']
    X_test = test_df[feature_cols]
    y_test = test_df['RacePosition']

    # 4. Train Model
    print("Training Gradient Boosting Model...")
    model = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    # 5. Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"\nModel Performance (MAE): {mae:.4f}")
    print(f"  - On average, the prediction is off by {mae:.1f} positions.")

    # Save the model and the feature columns used
    joblib.dump(model, current_dir / 'f1_race_predictor.pkl')
    joblib.dump(feature_cols, current_dir / 'feature_cols.pkl')
    print("\nModel saved to f1_race_predictor.pkl")

if __name__ == "__main__":
    train_and_save()