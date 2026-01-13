"""
F1 Data Collector
-----------------
Collects raw session data from the FastF1 API for a single season.
Prompts user for which year to download.
Saves to raw_data/separate_years/
"""

import fastf1
from pathlib import Path
import pandas as pd
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR = Path(__file__).parent

# Setup cache to avoid re-downloading data
cache_dir = SCRIPT_DIR / '..' / 'cache'
cache_dir.mkdir(exist_ok=True)
fastf1.Cache.enable_cache(str(cache_dir))


def load_session_data(year, weekend, session_type):
    """Load a single session (FP1, Q, R, etc.) from FastF1 API."""
    try:
        session = fastf1.get_session(year, weekend, session_type)
        session.load()
        return session
    except Exception as e:
        print(f"  Skipping {session_type}: {e}")
        return None


def get_event_schedule(year):
    """Get list of all race weekends for a given year."""
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    races = schedule[schedule['EventFormat'].notna()]
    return races


def extract_session_metrics(session, session_type, year, event_name):
    """
    Extract relevant metrics from a session for each driver.
    Different session types have different available data:
    - FP1/FP2/FP3: Practice lap times
    - Q/SQ: Qualifying times for Q1, Q2, Q3
    - R: Race results, grid position, points
    """
    metrics = []
    
    if session is None:
        return metrics
    
    try:
        laps = session.laps
        results = session.results
        
        for _, driver_result in results.iterrows():
            driver_abbr = driver_result.get('Abbreviation', '')
            if not driver_abbr:
                continue
            
            # Base info for every session
            driver_data = {
                'Driver': driver_abbr,
                'DriverNumber': driver_result.get('DriverNumber', ''),
                'Team': driver_result.get('TeamName', ''),
                'Year': year,
                'Event': event_name,
                'Session': session_type,
            }
            
            driver_laps = laps.pick_drivers(driver_abbr)
            
            # Practice sessions: extract lap times
            if session_type in ['FP1', 'FP2', 'FP3', 'S']:
                if len(driver_laps) > 0:
                    best_lap = driver_laps.pick_fastest()
                    if best_lap is not None and hasattr(best_lap, 'LapTime'):
                        lap_time = best_lap['LapTime']
                        if pd.notna(lap_time):
                            driver_data['BestLapTime_seconds'] = lap_time.total_seconds()
                    driver_data['TotalLaps'] = len(driver_laps)
                    
                    valid_laps = driver_laps[driver_laps['LapTime'].notna()]
                    if len(valid_laps) > 0:
                        avg_time = valid_laps['LapTime'].mean()
                        if pd.notna(avg_time):
                            driver_data['AvgLapTime_seconds'] = avg_time.total_seconds()
                
                if pd.notna(driver_result.get('Position')):
                    driver_data['Position'] = int(driver_result['Position'])
            
            # Qualifying: extract Q1, Q2, Q3 times
            elif session_type in ['Q', 'SQ']:
                for q_session in ['Q1', 'Q2', 'Q3']:
                    q_time = driver_result.get(q_session)
                    if pd.notna(q_time):
                        driver_data[f'{q_session}_seconds'] = q_time.total_seconds()
                
                if pd.notna(driver_result.get('Position')):
                    driver_data['Position'] = int(driver_result['Position'])
            
            # Race: extract final position, grid, points
            elif session_type == 'R':
                if pd.notna(driver_result.get('Position')):
                    driver_data['Position'] = int(driver_result['Position'])
                if pd.notna(driver_result.get('GridPosition')):
                    driver_data['GridPosition'] = int(driver_result['GridPosition'])
                if pd.notna(driver_result.get('Points')):
                    driver_data['Points'] = float(driver_result['Points'])
                driver_data['Status'] = driver_result.get('Status', '')
                
                if len(driver_laps) > 0:
                    best_lap = driver_laps.pick_fastest()
                    if best_lap is not None and hasattr(best_lap, 'LapTime'):
                        lap_time = best_lap['LapTime']
                        if pd.notna(lap_time):
                            driver_data['FastestLap_seconds'] = lap_time.total_seconds()
                    driver_data['TotalLaps'] = len(driver_laps)
            
            metrics.append(driver_data)
            
    except Exception as e:
        print(f"    Error: {e}")
    
    return metrics


def collect_year_data(year):
    """Collect all session data for a single year."""
    all_session_data = []
    
    print(f"\n{'='*60}")
    print(f"COLLECTING {year}")
    print('='*60)
    
    try:
        schedule = get_event_schedule(year)
    except Exception as e:
        print(f"Error getting schedule for {year}: {e}")
        return pd.DataFrame()
    
    for idx, event in schedule.iterrows():
        event_name = event['EventName']
        event_format = event.get('EventFormat', 'conventional')
        
        print(f"\n{event_name} ({event_format})")
        
        # Sprint weekends have different session structure
        if 'sprint' in str(event_format).lower():
            sessions = ['FP1', 'SQ', 'S', 'Q', 'R']
        else:
            sessions = ['FP1', 'FP2', 'FP3', 'Q', 'R']
        
        for session_type in sessions:
            print(f"  Loading {session_type}...", end=" ")
            session = load_session_data(year, event_name, session_type)
            
            if session is not None:
                metrics = extract_session_metrics(session, session_type, year, event_name)
                all_session_data.extend(metrics)
                print(f"OK ({len(metrics)} drivers)")
            else:
                print("SKIP")
    
    return pd.DataFrame(all_session_data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, help='Year to download')
    args = parser.parse_args()

    print("F1 Data Collector")
    print("=" * 40)
    
    if args.year:
        year = args.year
    else:
        # Fallback to interactive mode if run manually
        while True:
            user_input = input("\nEnter year to download (e.g., 2023, 2024): ").strip()
            try:
                year = int(user_input)
                if 2018 <= year <= 2030: break
            except ValueError: pass
    
    print(f"\nStarting data collection for {year}...")
    
    # Create output directory
    output_dir = SCRIPT_DIR / 'raw_data' / 'separate_years'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df = collect_year_data(year)
    
    if len(df) > 0:
        output_path = output_dir / f'f1_raw_session_data_{year}.csv'
        df.to_csv(output_path, index=False)
        print(f"\nSaved {year}: {len(df)} records to {output_path}")
    else:
        print(f"\nNo data collected for {year}")