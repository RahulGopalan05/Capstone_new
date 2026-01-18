"""
Preprocess CICIDS2017 Dataset
Loads Parquet files, cleans data, creates train/test splits
"""

import sys
import os
sys.path.append('src')

from utils import (
    setup_directories,
    load_cicids2017_parquet,
    preprocess_cicids2017,
    save_processed_data
)

def main():
    # Setup
    setup_directories()
    
    print("\n" + "="*70)
    print("CICIDS2017 PREPROCESSING PIPELINE")
    print("="*70)
    
    # Load data
    print("\n[STEP 1] Loading Parquet files...")
    df = load_cicids2017_parquet('data/raw/archive')
    
    # Preprocess
    print("\n[STEP 2] Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_cicids2017(
        df,
        sample_size=None,      # Use all data (set to e.g. 100000 for quick experiments)
        balance_data=True      # Balance benign/attack classes
    )
    
    # Save
    print("\n[STEP 3] Saving processed data...")
    save_processed_data(X_train, X_test, y_train, y_test, scaler, feature_names)
    
    print("\n" + "="*70)
    print("✓ PREPROCESSING COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Train baseline defenders: python src/03_train_defenders.py")
    print("  2. Train autoencoder: python src/04_train_autoencoder.py")
    print("="*70)

if __name__ == "__main__":
    main()
