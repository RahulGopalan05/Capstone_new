import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

# Create directories if they don't exist
def setup_directories():
    """Create project directory structure"""
    dirs = [
        'data/raw', 'data/processed', 'data/results',
        'models/defenders', 'models/attackers',
        'notebooks'
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✓ Project directories created")

# Load CICIDS2017 Parquet files
def load_cicids2017_parquet(data_path='data/raw/archive'):
    """
    Load all CICIDS2017 Parquet files and combine them
    Returns: Combined DataFrame with labels
    """
    parquet_files = [f for f in os.listdir(data_path) if f.endswith('.parquet')]
    
    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found in {data_path}. "
            f"Please check the path."
        )
    
    print(f"Found {len(parquet_files)} Parquet files:")
    for f in parquet_files:
        print(f"  - {f}")
    
    dfs = []
    
    for parquet_file in parquet_files:
        print(f"\nLoading {parquet_file}...")
        df = pd.read_parquet(os.path.join(data_path, parquet_file))
        
        # Extract label from filename
        if 'Benign' in parquet_file:
            label = 'BENIGN'
        elif 'Botnet' in parquet_file:
            label = 'Botnet'
        elif 'Bruteforce' in parquet_file:
            label = 'Bruteforce'
        elif 'DDoS' in parquet_file:
            label = 'DDoS'
        elif 'DoS' in parquet_file:
            label = 'DoS'
        elif 'Infiltration' in parquet_file:
            label = 'Infiltration'
        elif 'Portscan' in parquet_file:
            label = 'Portscan'
        elif 'WebAttacks' in parquet_file:
            label = 'WebAttacks'
        else:
            label = 'Unknown'
        
        df['Label'] = label
        print(f"  Shape: {df.shape}, Label: {label}")
        dfs.append(df)
    
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\n✓ Loaded {len(combined_df):,} total samples")
    print(f"✓ Total features: {combined_df.shape[1] - 1}")  # -1 for Label column
    
    return combined_df

# Clean and preprocess dataset
def preprocess_cicids2017(df, sample_size=None, balance_data=True):
    """
    Clean CICIDS2017 dataset:
    - Remove NaN/Inf values
    - Drop low-variance features
    - Binary classification (Benign vs Attack)
    - Balance classes if needed
    - Normalize features
    """
    print("\n" + "="*70)
    print("PREPROCESSING CICIDS2017")
    print("="*70)
    print(f"Initial shape: {df.shape}")
    
    # 1. Separate features and labels
    X = df.drop(columns=['Label'])
    y = df['Label']
    
    print(f"\nOriginal Label distribution:")
    print(y.value_counts())
    
    # 2. Remove non-numeric columns
    X = X.select_dtypes(include=[np.number])
    
    # 3. Remove rows with NaN or Inf
    print("\nRemoving NaN/Inf values...")
    X = X.replace([np.inf, -np.inf], np.nan)
    mask = ~X.isna().any(axis=1)
    X = X[mask]
    y = y[mask]
    print(f"After cleaning: {X.shape}")
    
    # 4. Drop columns with zero variance or constant values
    print("\nRemoving low-variance features...")
    variances = X.var()
    low_var_cols = variances[variances < 1e-10].index
    X = X.drop(columns=low_var_cols)
    print(f"Removed {len(low_var_cols)} low-variance features")
    print(f"Remaining features: {X.shape[1]}")
    
    # 5. Create binary labels (Benign=0, Attack=1)
    y_binary = (y != 'BENIGN').astype(int)
    
    print(f"\nBinary classification:")
    print(f"  Benign (0): {(y_binary == 0).sum():,}")
    print(f"  Attack (1): {(y_binary == 1).sum():,}")
    print(f"  Attack ratio: {(y_binary == 1).sum() / len(y_binary):.2%}")
    
    # 6. Balance dataset if needed
    if balance_data:
        print("\nBalancing dataset...")
        benign_indices = np.where(y_binary == 0)[0]
        attack_indices = np.where(y_binary == 1)[0]
        
        # Undersample majority class
        min_samples = min(len(benign_indices), len(attack_indices))
        
        # Take equal samples from both classes
        benign_sample = np.random.choice(benign_indices, min_samples, replace=False)
        attack_sample = np.random.choice(attack_indices, min_samples, replace=False)
        
        balanced_indices = np.concatenate([benign_sample, attack_sample])
        np.random.shuffle(balanced_indices)
        
        X = X.iloc[balanced_indices].reset_index(drop=True)
        y_binary = y_binary.iloc[balanced_indices].reset_index(drop=True)
        
        print(f"  Balanced to {min_samples:,} samples per class")
        print(f"  Total samples: {len(X):,}")
    
    # 7. Sample dataset if needed (for faster experimentation)
    if sample_size and len(X) > sample_size:
        print(f"\nSampling {sample_size:,} rows for experiments...")
        indices = np.random.choice(len(X), sample_size, replace=False)
        X = X.iloc[indices].reset_index(drop=True)
        y_binary = y_binary.iloc[indices].reset_index(drop=True)
    
    # 8. Normalize features
    print("\nNormalizing features using StandardScaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 9. Train/test split (80/20)
    print("\nSplitting into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_binary, 
        test_size=0.2, 
        random_state=42,
        stratify=y_binary
    )
    
    print(f"\n✓ PREPROCESSING COMPLETE")
    print("="*70)
    print(f"Training set: {X_train.shape} ({len(y_train):,} samples)")
    print(f"  - Benign: {(y_train == 0).sum():,}")
    print(f"  - Attack: {(y_train == 1).sum():,}")
    print(f"\nTest set: {X_test.shape} ({len(y_test):,} samples)")
    print(f"  - Benign: {(y_test == 0).sum():,}")
    print(f"  - Attack: {(y_test == 1).sum():,}")
    print(f"\nNumber of features: {X_train.shape[1]}")
    print("="*70)
    
    return X_train, X_test, y_train, y_test, scaler, X.columns.tolist()

# Save processed data
def save_processed_data(X_train, X_test, y_train, y_test, scaler, feature_names):
    """Save preprocessed data and metadata"""
    print("\nSaving processed data...")
    np.save('data/processed/X_train.npy', X_train)
    np.save('data/processed/X_test.npy', X_test)
    np.save('data/processed/y_train.npy', y_train)
    np.save('data/processed/y_test.npy', y_test)
    
    # Save scaler and feature names
    joblib.dump(scaler, 'data/processed/scaler.pkl')
    joblib.dump(feature_names, 'data/processed/feature_names.pkl')
    
    # Save metadata
    metadata = {
        'n_features': X_train.shape[1],
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'train_benign': int((y_train == 0).sum()),
        'train_attack': int((y_train == 1).sum()),
        'test_benign': int((y_test == 0).sum()),
        'test_attack': int((y_test == 1).sum()),
    }
    joblib.dump(metadata, 'data/processed/metadata.pkl')
    
    print("✓ Saved to data/processed/:")
    print("  - X_train.npy, X_test.npy")
    print("  - y_train.npy, y_test.npy")
    print("  - scaler.pkl")
    print("  - feature_names.pkl")
    print("  - metadata.pkl")

# Load processed data
def load_processed_data():
    """Load preprocessed data"""
    X_train = np.load('data/processed/X_train.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_train = np.load('data/processed/y_train.npy')
    y_test = np.load('data/processed/y_test.npy')
    scaler = joblib.load('data/processed/scaler.pkl')
    feature_names = joblib.load('data/processed/feature_names.pkl')
    metadata = joblib.load('data/processed/metadata.pkl')
    
    print("✓ Loaded processed data:")
    print(f"  Features: {metadata['n_features']}")
    print(f"  Train samples: {metadata['train_samples']:,}")
    print(f"  Test samples: {metadata['test_samples']:,}")
    
    return X_train, X_test, y_train, y_test, scaler, feature_names
