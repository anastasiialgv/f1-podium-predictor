"""
Combine Yearly Data
-------------------
Merges separate year CSV files into one combined dataset.
Run this after collecting data for multiple years.
"""

import pandas as pd
from pathlib import Path


def combine_yearly_data():
    """Load all yearly files and combine into single CSV."""
    years = [2023, 2024, 2025]
    dfs = []
    
    input_dir = Path('raw_data/separate_years')
    
    for year in years:
        filepath = input_dir / f'f1_raw_session_data_{year}.csv'
        
        if filepath.exists():
            df = pd.read_csv(filepath)
            dfs.append(df)
            print(f"Loaded {year}: {len(df)} records")
        else:
            print(f"No data for {year} (file not found)")
    
    if len(dfs) == 0:
        print("\nNo data files found!")
        return None
    
    # Concatenate all years
    combined = pd.concat(dfs, ignore_index=True)
    
    output_path = Path('raw_data/f1_raw_session_data.csv')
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