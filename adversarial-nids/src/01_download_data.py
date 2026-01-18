"""
Download CICIDS2017 Dataset
Official source: https://www.unb.ca/cic/datasets/ids-2017.html
Kaggle mirror: https://www.kaggle.com/datasets/cicdataset/cicids2017
"""

import os
import sys

def download_instructions():
    """Print download instructions"""
    print("=" * 70)
    print("CICIDS2017 Dataset Download Instructions")
    print("=" * 70)
    print("\nOption 1: Kaggle (Recommended)")
    print("-" * 70)
    print("1. Install Kaggle CLI: pip install kaggle")
    print("2. Setup API credentials from https://www.kaggle.com/settings")
    print("3. Run:")
    print("   kaggle datasets download -d cicdataset/cicids2017")
    print("   unzip cicids2017.zip -d data/raw/")
    print()
    
    print("\nOption 2: Manual Download")
    print("-" * 70)
    print("1. Visit: https://www.kaggle.com/datasets/dhoogla/cicids2017")
    print("2. Click 'Download' button")
    print("3. Extract all CSV files to: data/raw/")
    print()
    
    print("\nOption 3: Official Source")
    print("-" * 70)
    print("1. Visit: https://www.unb.ca/cic/datasets/ids-2017.html")
    print("2. Download 'MachineLearningCSV.zip'")
    print("3. Extract to: data/raw/")
    print()
    
    print("=" * 70)
    print("After download, your data/raw/ folder should contain:")
    print("  - Monday-WorkingHours.pcap_ISCX.csv")
    print("  - Tuesday-WorkingHours.pcap_ISCX.csv")
    print("  - Wednesday-workingHours.pcap_ISCX.csv")
    print("  - Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv")
    print("  - Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv")
    print("  - Friday-WorkingHours-Morning.pcap_ISCX.csv")
    print("  - Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv")
    print("  - Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
    print("=" * 70)
    
    # Check if data exists
    if os.path.exists('data/raw'):
        csv_files = [f for f in os.listdir('data/raw') if f.endswith('.csv')]
        if csv_files:
            print(f"\n✓ Found {len(csv_files)} CSV files in data/raw/")
            print("You can proceed to preprocessing!")
            return True
        else:
            print("\n✗ No CSV files found in data/raw/")
            return False
    else:
        os.makedirs('data/raw', exist_ok=True)
        print("\n✗ Created data/raw/ directory - please download dataset")
        return False

if __name__ == "__main__":
    from utils import setup_directories
    setup_directories()
    download_instructions()
