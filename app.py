import streamlit as st
import pandas as pd
import subprocess
import sys
import os
import joblib
import io
from contextlib import redirect_stdout
from pathlib import Path

# Setup Page
st.set_page_config(page_title="F1 Predictor", layout="wide")
st.title("F1 Race Predictor")

# Sidebar Navigation
step = st.sidebar.radio("Pipeline Step", [
    "Data Collection", 
    "Data Processing", 
    "Model Training", 
    "Race Prediction"
])

def run_process(command_list, log_area, cwd=None):
    """
    Helper to run a script and stream output.
    cwd: The folder to run the command inside (e.g., 'datasets')
    """
    command_list[0] = sys.executable 
    
    process = subprocess.Popen(
        command_list,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
        cwd=cwd  
    )
    
    logs = ""
    while True:
        line = process.stdout.readline()
        if not line and process.poll() is not None:
            break
        if line:
            logs += line
            log_area.code(logs)
    return process.poll()

# --------------------------------------------------------------------------
# 1. DATA COLLECTION
# --------------------------------------------------------------------------
if step == "Data Collection":
    st.header("Download F1 Data")
    
    year_input = st.number_input("Select Season Year", min_value=2018, max_value=2030, value=2024)
    
    if st.button("Start Download"):
        st.write(f"Running data collector for {year_input}...")
        log_box = st.empty()
        
        # This script is in the ROOT folder, so cwd is not needed
        cmd = ["python", r"./datasets/f1_data_collector.py", "--year", str(year_input)]
        exit_code = run_process(cmd, log_box)
        
        if exit_code == 0:
            st.success(f"Successfully downloaded data for {year_input}!")
        else:
            st.error("Data collection failed. Check logs above.")

# --------------------------------------------------------------------------
# 2. DATA PROCESSING
# --------------------------------------------------------------------------
elif step == "Data Processing":
    st.header("Normalize & Process Data")
    
    # We look for files inside datasets/raw_data/separate_years
    raw_dir = Path("datasets/raw_data/separate_years")
    
    if not raw_dir.exists():
        st.warning(f"Directory not found: {raw_dir}")
    else:
        files = list(raw_dir.glob("*.csv"))
        file_names = [f.name for f in files]

        if not file_names:
            st.warning("No raw data found in 'datasets/raw_data/separate_years'.")
        else:
            st.write("Found the following raw year files:")
            st.code("\n".join(file_names))
            
            if st.button("Run Processing Pipeline"):
                log_box = st.empty()
                full_logs = "Starting Pipeline...\n"
                
                # 1. Combine
                full_logs += "\n--- Running combine_years.py ---\n"
                log_box.code(full_logs)
                run_process(["python", "combine_years.py"], log_box, cwd="datasets")
                
                # 2. Prepare
                full_logs += "\n--- Running prepare_features.py ---\n"
                log_box.code(full_logs + "Running prepare_features.py...") 
                run_process(["python", "prepare_features.py"], log_box, cwd="datasets")
                
                # 3. Clean
                full_logs += "\n--- Running clean_data.py ---\n"
                log_box.code(full_logs + "Running clean_data.py...")
                run_process(["python", "clean_data.py"], log_box, cwd="datasets")
                
                st.success("Pipeline complete! 'datasets/f1_prediction_dataset_clean.csv' is ready.")

# --------------------------------------------------------------------------
# 3. MODEL TRAINING
# --------------------------------------------------------------------------
elif step == "Model Training":
    st.header("Train Model")
    
    dataset_path = Path("datasets/f1_prediction_dataset_clean.csv")
    
    if not dataset_path.exists():
        st.error(f"Dataset not found at {dataset_path}. Please run Data Processing first.")
    else:
        df = pd.read_csv(dataset_path)
        st.write(f"Training file: {dataset_path.name}")
        st.write(f"Total Rows: {len(df)}")
        
        st.dataframe(df.head(5))
        st.markdown("**... (showing first 5 rows only)**")
        
        if st.button("Train Gradient Boosting Model"):
            st.write("Training in progress...")
            log_box = st.empty()
            
            # DIRECT IMPORT METHOD (Same as before)
            import train_model
            
            f = io.StringIO()
            with redirect_stdout(f):
                try:
                    import importlib
                    importlib.reload(train_model)
                    train_model.train_and_save()
                    success = True
                except Exception as e:
                    print(f"Error: {e}")
                    success = False
            
            log_box.code(f.getvalue())
            
            if success:
                st.balloons()
                st.success("Model Trained Successfully!")

# --------------------------------------------------------------------------
# 4. PREDICTION
# --------------------------------------------------------------------------
elif step == "Race Prediction":
    st.header("Predict Race Results")
    
    import predict
    
    try:
        model, features = predict.load_model_artifacts()
    except Exception as e:
        model = None
        st.error(f"Error loading model artifacts: {e}")

    if model is None:
        st.warning("Model not found. Please run 'Model Training' first.")
    else:
        mode = st.radio("Choose Prediction Mode", ["Existing Race (Dataset)", "New Race (Manual Input)"])

        if mode == "Existing Race (Dataset)":
            data_path = Path("datasets/f1_prediction_dataset_clean.csv")
            if data_path.exists():
                df = pd.read_csv(data_path)
                df['Year'] = df['Year'].astype(int)
                races = df[['Year', 'Event']].drop_duplicates().sort_values(['Year', 'Event'])
                races['label'] = races['Year'].astype(str) + " - " + races['Event']
                
                race_choice = st.selectbox("Select a race from history:", races['label'])
                
                if st.button("Predict Archived Race"):
                    selected_year = int(race_choice.split(" - ")[0])
                    selected_event = race_choice.split(" - ")[1]
                    race_data = df[(df['Year'] == selected_year) & (df['Event'] == selected_event)].copy()
                    results = predict.predict_race(race_data)
                    
                    st.subheader(f"Results for {race_choice}")
                    st.dataframe(results[['PredictedPosition', 'Driver', 'Team']].head(10), hide_index=True)
            else:
                st.error("Clean dataset not found.")

        else:
            st.subheader("Manual Data Entry for Upcoming Race")
            st.info("Edit the table below to add drivers and their current stats. The model requires all numerical features used during training.")

            columns = ['Driver', 'Team'] + features
            
            sample_data = pd.DataFrame([['Driver Name', 'Team Name'] + [0.0]*len(features)], columns=columns)
            
            st.write("### Race Entry Table")
            input_df = st.data_editor(
                sample_data,
                num_rows="dynamic", 
                use_container_width=True,
                hide_index=True,
                key="manual_race_editor"
            )

            if st.button("Predict Custom Race Results"):
                if input_df.empty:
                    st.error("Please add at least one driver.")
                else:
                    for col in features:
                        input_df[col] = pd.to_numeric(input_df[col], errors='coerce').fillna(0)
                    
                    with st.spinner('AI is calculating podium probabilities...'):
                        results = predict.predict_race(input_df)
                        
                        st.success("Prediction Complete!")
                        st.subheader("AI Predicted Finishing Order")
                
                        final_results = results.sort_values('PredictedPosition').reset_index(drop=True)
                        final_results['Rank'] = final_results.index + 1
        
                        st.table(final_results[['Rank', 'Driver', 'Team', 'PredictedPosition']])