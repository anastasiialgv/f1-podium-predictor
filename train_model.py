"""
Train F1 Race Predictor
-----------------------
Trains a Gradient Boosting model to predict race finishing positions.

Key decisions:
- Splits by RACE (not randomly) to avoid data leakage
- Uses chronological split (train on past, test on recent races)
- Excludes post-race data (points, status) to prevent cheating

Output: Trained model saved to f1_race_predictor.pkl
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error
import joblib

# 1. Load Data
df = pd.read_csv('datasets/f1_prediction_dataset_clean.csv')

# 2. Define Features (Same as before)
exclude_cols = ['Driver', 'Team', 'Year', 'Event', 'RacePosition', 'DriverNumber']
feature_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                if col not in exclude_cols]

# 3. Handle Nulls (Same as before)
# It is better to fill nulls based on the training set only to avoid leakage,
# but for simplicity, we keep your current global fill logic here or you can move it after splitting.
cols_to_fill = [c for c in feature_cols if c in df.columns]
if len(cols_to_fill) > 0:
    df[cols_to_fill] = df[cols_to_fill].fillna(df[cols_to_fill].median())

# ---------------------------------------------------------
# NEW SPLITTING LOGIC START
# ---------------------------------------------------------

# Get a list of all unique races (Year + Event)
# We assume the CSV is sorted chronologically. If not, sort by Year first.
unique_races = df[['Year', 'Event']].drop_duplicates().sort_values('Year')

# Split the RACES, not the drivers. 
# shuffle=False ensures we hold out the LAST 20% of races for testing.
train_races, test_races = train_test_split(unique_races, test_size=0.2, shuffle=False)

print(f"Total Races: {len(unique_races)}")
print(f"Training on {len(train_races)} races.")
print(f"Testing on {len(test_races)} races.")

# Filter the original dataframe to create the datasets
train_df = df.merge(train_races, on=['Year', 'Event'])
test_df = df.merge(test_races, on=['Year', 'Event'])

X_train = train_df[feature_cols]
y_train = train_df['RacePosition']
X_test = test_df[feature_cols]
y_test = test_df['RacePosition']

# ---------------------------------------------------------
# NEW SPLITTING LOGIC END
# ---------------------------------------------------------

# 4. Train Model
model = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

print(f"\nModel Performance (MAE): {mae:.4f}")
print(f"  - On average, the prediction is off by {mae:.1f} positions.")

# Save the model and the feature columns used
joblib.dump(model, 'f1_race_predictor.pkl')
joblib.dump(feature_cols, 'feature_cols.pkl')
print("\nModel saved to f1_race_predictor.pkl")