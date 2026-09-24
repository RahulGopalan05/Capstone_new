"""
Adaptive Attacks Against Full Defense Pipeline
Tests adversarial examples against: Autoencoder → Classifier
"""

import sys
import os
sys.path.append('src')

import numpy as np
import torch
import torch.nn as nn
import joblib
from sklearn.metrics import accuracy_score

from utils import load_processed_data

class Autoencoder(nn.Module):
    """Autoencoder architecture (must match training)"""
    def __init__(self, input_dim=69):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

def load_autoencoder(device):
    """Load trained autoencoder"""
    metadata = joblib.load('models/defenders/Autoencoder_metadata.pkl')
    
    model = Autoencoder(input_dim=metadata['input_dim']).to(device)
    model.load_state_dict(torch.load('models/defenders/Autoencoder.pth'))
    model.eval()
    
    return model, metadata['threshold']

def calculate_reconstruction_error(autoencoder, X, device):
    """Calculate reconstruction error for samples"""
    X_tensor = torch.FloatTensor(X).to(device)
    
    with torch.no_grad():
        X_reconstructed = autoencoder(X_tensor)
        errors = torch.mean((X_tensor - X_reconstructed) ** 2, dim=1)
    
    return errors.cpu().numpy()

def evaluate_full_defense(X_samples, y_true, autoencoder, ae_threshold, 
                         classifier, defense_name, device):
    """
    Evaluate samples against full 3-layer defense:
    1. Autoencoder anomaly detection
    2. Classifier prediction
    
    Returns detection statistics
    """
    # Step 1: Autoencoder anomaly detection
    reconstruction_errors = calculate_reconstruction_error(autoencoder, X_samples, device)
    flagged_by_ae = reconstruction_errors > ae_threshold
    
    # Step 2: Classifier prediction
    y_pred = classifier.predict(X_samples)
    
    # Defense decision: Flag if EITHER autoencoder OR classifier detects
    detected = flagged_by_ae | (y_pred == 1)  # 1 = attack detected
    
    # Metrics
    ae_detection_rate = flagged_by_ae.mean()
    classifier_accuracy = accuracy_score(y_true, y_pred)
    combined_detection_rate = detected.mean()
    
    # Evasion: samples that fooled BOTH defenses
    fully_evaded = (~flagged_by_ae) & (y_pred == 0)  # 0 = classified as benign
    full_evasion_rate = fully_evaded.mean()
    
    return {
        'defense': defense_name,
        'ae_detection_rate': ae_detection_rate,
        'classifier_accuracy': classifier_accuracy,
        'combined_detection_rate': combined_detection_rate,
        'full_evasion_rate': full_evasion_rate,
        'mean_reconstruction_error': reconstruction_errors.mean(),
        'flagged_by_ae_only': (flagged_by_ae & (y_pred == 0)).mean(),
        'flagged_by_classifier_only': ((~flagged_by_ae) & (y_pred == 1)).mean(),
        'flagged_by_both': (flagged_by_ae & (y_pred == 1)).mean()
    }

def main():
    print("\n" + "="*70)
    print("ADAPTIVE ATTACKS: FULL DEFENSE PIPELINE EVALUATION")
    print("="*70)
    
    # Load data
    print("\n[STEP 1] Loading data and models...")
    X_train, X_test, y_train, y_test, scaler, feature_names = load_processed_data()
    
    # Extract attack samples
    X_test_attacks = X_test[y_test == 1]
    y_test_attacks = y_test[y_test == 1]
    
    sample_size = 10000
    indices = np.random.choice(len(X_test_attacks), sample_size, replace=False)
    X_clean = X_test_attacks[indices]
    y_true = y_test_attacks[indices]
    
    print(f"  Using {len(X_clean):,} attack samples")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")
    
    # Load autoencoder
    print("\n[STEP 2] Loading autoencoder...")
    autoencoder, ae_threshold = load_autoencoder(device)
    print(f"  Threshold: {ae_threshold:.6f}")
    
    # Load best classifiers
    print("\n[STEP 3] Loading classifiers...")
    rf_model = joblib.load('models/defenders/RandomForest.pkl')
    xgb_model = joblib.load('models/defenders/XGBoost.pkl')
    print("  ✓ Loaded Random Forest and XGBoost")
    
    # Results storage
    all_results = []
    
    # Test clean samples first
    print("\n" + "="*70)
    print("[BASELINE] Clean Attack Samples (No Perturbation)")
    print("="*70)
    
    result_rf_clean = evaluate_full_defense(
        X_clean, y_true, autoencoder, ae_threshold, 
        rf_model, "RandomForest (Clean)", device
    )
    all_results.append(result_rf_clean)
    
    result_xgb_clean = evaluate_full_defense(
        X_clean, y_true, autoencoder, ae_threshold,
        xgb_model, "XGBoost (Clean)", device
    )
    all_results.append(result_xgb_clean)
    
    print("\nRandom Forest + Autoencoder (Clean Samples):")
    print(f"  AE Detection Rate: {result_rf_clean['ae_detection_rate']:.4f}")
    print(f"  Classifier Accuracy: {result_rf_clean['classifier_accuracy']:.4f}")
    print(f"  Combined Detection: {result_rf_clean['combined_detection_rate']:.4f}")
    print(f"  Full Evasion Rate: {result_rf_clean['full_evasion_rate']:.4f}")
    
    print("\nXGBoost + Autoencoder (Clean Samples):")
    print(f"  AE Detection Rate: {result_xgb_clean['ae_detection_rate']:.4f}")
    print(f"  Classifier Accuracy: {result_xgb_clean['classifier_accuracy']:.4f}")
    print(f"  Combined Detection: {result_xgb_clean['combined_detection_rate']:.4f}")
    print(f"  Full Evasion Rate: {result_xgb_clean['full_evasion_rate']:.4f}")
    
    # Test adversarial samples
    print("\n" + "="*70)
    print("[ADVERSARIAL] Testing FGSM and PGD Attacks")
    print("="*70)
    
    attack_types = ['fgsm', 'pgd']
    epsilon_values = [0.01, 0.05, 0.1, 0.2]
    
    for attack_type in attack_types:
        print(f"\n--- {attack_type.upper()} Attack ---")
        
        for eps in epsilon_values:
            # Load adversarial examples
            X_adv = np.load(f'data/results/X_adv_{attack_type}_eps{eps}.npy')
            
            print(f"\nEpsilon = {eps}:")
            
            # Test against Random Forest
            result_rf = evaluate_full_defense(
                X_adv, y_true, autoencoder, ae_threshold,
                rf_model, f"RandomForest ({attack_type.upper()} ε={eps})", device
            )
            all_results.append(result_rf)
            
            print(f"  Random Forest:")
            print(f"    Full Evasion: {result_rf['full_evasion_rate']:.4f} "
                  f"({result_rf['full_evasion_rate']*100:.2f}%)")
            print(f"    AE Detection: {result_rf['ae_detection_rate']:.4f} | "
                  f"Classifier: {result_rf['classifier_accuracy']:.4f}")
            
            # Test against XGBoost
            result_xgb = evaluate_full_defense(
                X_adv, y_true, autoencoder, ae_threshold,
                xgb_model, f"XGBoost ({attack_type.upper()} ε={eps})", device
            )
            all_results.append(result_xgb)
            
            print(f"  XGBoost:")
            print(f"    Full Evasion: {result_xgb['full_evasion_rate']:.4f} "
                  f"({result_xgb['full_evasion_rate']*100:.2f}%)")
            print(f"    AE Detection: {result_xgb['ae_detection_rate']:.4f} | "
                  f"Classifier: {result_xgb['classifier_accuracy']:.4f}")
    
    # Save results
    import pandas as pd
    df_results = pd.DataFrame(all_results)
    df_results.to_csv('data/results/adaptive_attack_results.csv', index=False)
    joblib.dump(df_results, 'data/results/adaptive_attack_results.pkl')
    
    print("\n" + "="*70)
    print("SUMMARY: Best Adversarial Attack Against Full Defense")
    print("="*70)
    
    # Find best attack (lowest combined detection)
    df_adv = df_results[~df_results['defense'].str.contains('Clean')]
    best_idx = df_adv['full_evasion_rate'].idxmax()
    best_attack = df_adv.loc[best_idx]
    
    print(f"\nBest Attack Configuration:")
    print(f"  Defense Target: {best_attack['defense']}")
    print(f"  Full Evasion Rate: {best_attack['full_evasion_rate']:.4f} ({best_attack['full_evasion_rate']*100:.2f}%)")
    print(f"  AE Detection Rate: {best_attack['ae_detection_rate']:.4f}")
    print(f"  Classifier Accuracy: {best_attack['classifier_accuracy']:.4f}")
    
    # Comparison
    print("\n" + "="*70)
    print("KEY INSIGHT: Autoencoder Defense Layer Impact")
    print("="*70)
    
    print("\nWithout Autoencoder (Classifier Only):")
    print("  Best adversarial samples achieve ~80-87% evasion (from previous results)")
    
    print(f"\nWith Autoencoder + Classifier (Layered Defense):")
    print(f"  Best evasion rate: {best_attack['full_evasion_rate']*100:.2f}%")
    print(f"  → Autoencoder catches additional {best_attack['ae_detection_rate']*100:.2f}% of attacks")
    
    print("\n" + "="*70)
    print("✓ Adaptive attack evaluation complete!")
    print("="*70)

if __name__ == "__main__":
    main()
