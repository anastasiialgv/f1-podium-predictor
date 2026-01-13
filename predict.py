import pandas as pd
import numpy as np
import joblib

def predict_race(race_data):
    model = joblib.load('f1_race_predictor.pkl')
    feature_cols = joblib.load('feature_cols.pkl')
    
    X = race_data[feature_cols]
    race_data = race_data.copy()
    race_data['PredictedPosition'] = model.predict(X)
    
    return race_data.sort_values('PredictedPosition')

def show_results(results, race_data):
    print("\nPREDICTED PODIUM:")
    for i in range(3):
        row = results.iloc[i]
        print(f"  {i+1}. {row['Driver']} ({row['Team']})")
    
    if 'RacePosition' in race_data.columns and race_data['RacePosition'].notna().any():
        actual_order = race_data.sort_values('RacePosition')
        actual_podium = actual_order.head(3)['Driver'].tolist()
        pred_podium = results.head(3)['Driver'].tolist()
        
        print("\nACTUAL PODIUM:")
        for i in range(3):
            row = actual_order.iloc[i]
            print(f"  {i+1}. {row['Driver']} ({row['Team']})")
        
        podium_correct = len(set(pred_podium) & set(actual_podium))
        winner_correct = pred_podium[0] == actual_podium[0]
        
        print(f"\nPodium correct: {podium_correct}/3")
        print(f"Winner correct: {'YES' if winner_correct else 'NO'}")

def list_races(df):
    # Group by Year/Event to get unique races
    races = df.groupby(['Year', 'Event']).size().reset_index(name='Drivers')
    
    # Calculate the split index (same logic as train_model.py: 80% train, 20% test)
    # We use int() to round down, matching standard slice behavior
    split_index = int(len(races) * 0.8)
    
    print("\nAvailable races:")
    for i, row in races.iterrows():
        # Determine if this race was likely in the Training or Test set
        status = "[TRAIN]" if i < split_index else "[TEST]  <-- Real Prediction"
        print(f"  {i+1}. {row['Year']} - {row['Event']} {status}")
        
    return races

def load_model_artifacts():
    try:
        model = joblib.load('f1_race_predictor.pkl')
        feature_cols = joblib.load('feature_cols.pkl')
        return model, feature_cols
    except FileNotFoundError:
        return None, None

if __name__ == "__main__":
    df = pd.read_csv('datasets/f1_prediction_dataset_clean.csv')
    races = list_races(df)
    
    print("\nEnter race number (or 'q' to quit):")
    
    while True:
        choice = input("> ").strip()
        
        if choice.lower() == 'q':
            break
        
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(races):
                selected = races.iloc[idx]
                race_data = df[(df['Year'] == selected['Year']) & 
                               (df['Event'] == selected['Event'])].copy()
                
                print(f"\n{selected['Year']} {selected['Event']}")
                results = predict_race(race_data)
                show_results(results, race_data)
            else:
                print(f"Enter 1-{len(races)}")
        except ValueError:
            print("Enter a number or 'q'")