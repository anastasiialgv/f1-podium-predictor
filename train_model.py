import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error
import joblib

df = pd.read_csv('f1_prediction_dataset_clean.csv')

exclude_cols = ['Driver', 'Team', 'Year', 'Event', 'RacePosition']
feature_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                if col not in exclude_cols]

X = df[feature_cols]
y = df['RacePosition']

if X.isna().any().any():
    X = X.fillna(X.median())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

scores = cross_val_score(model, X, y, cv=5, scoring='neg_mean_absolute_error')

print(f"Features: {len(feature_cols)}")
print(f"Training samples: {len(X_train)}")
print(f"Test MAE: {mae:.2f} positions")
print(f"CV MAE: {-scores.mean():.2f} (+/- {scores.std():.2f})")

joblib.dump(model, 'f1_race_predictor.pkl')
joblib.dump(feature_cols, 'feature_cols.pkl')
print("Model saved")