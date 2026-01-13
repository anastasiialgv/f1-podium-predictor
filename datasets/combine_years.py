"""
Combine Yearly Data
-------------------
Merges all year CSV files from raw_data/separate_years into one combined dataset.
Run this after collecting data for multiple years.
"""

import pandas as pd
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent


def combine_yearly_data():
    """Load all yearly files and combine into single CSV."""
    input_dir = SCRIPT_DIR / 'raw_data' / 'separate_years'
    
    # Find all year files automatically
    year_files = sorted(input_dir.glob('f1_raw_session_data_*.csv'))
    
    if len(year_files) == 0:
        print(f"No data files found in {input_dir}")
        print("Run f1_data_collector.py first to download data.")
        return None
    
    print(f"Found {len(year_files)} year file(s):")
    for f in year_files:
        print(f"  {f.name}")
    
    # Load all files
    dfs = []
    for filepath in year_files:
        df = pd.read_csv(filepath)
        dfs.append(df)
        print(f"Loaded {filepath.name}: {len(df)} records")
    
    # Concatenate all years
    combined = pd.concat(dfs, ignore_index=True)
    
    # Save combined file
    output_path = SCRIPT_DIR / 'raw_data' / 'f1_raw_session_data.csv'
    combined.to_csv(output_path, index=False)
    
    print(f"\nCombined: {len(combined)} total records")
    print(f"Saved to: {output_path}")
    
    # Summary statistics
    print(f"\nRecords per year:")
    print(combined.groupby('Year').size())
    
    print(f"\nRecords per session type:")
    print(combined.groupby('Session').size())
    
    return combined


if __name__ == "__main__":
    combine_yearly_data()