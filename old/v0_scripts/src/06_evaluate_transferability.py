"""
Transferability Analysis
Test if adversarial examples transfer across different model architectures
"""

import sys
import os
sys.path.append('src')

import numpy as np
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

from utils import load_processed_data

def load_defender_model(model_name):
    """Load a trained defender model"""
    model_path = f'models/defenders/{model_name}.pkl'
    return joblib.load(model_path)

def evaluate_transferability(model, X_clean, X_adv, y_true, model_name):
    """
    Evaluate how well adversarial examples transfer to a different model
    
    Returns:
        - clean_accuracy: Model's accuracy on clean samples
        - adv_accuracy: Model's accuracy on adversarial samples
        - transfer_rate: How many adversarial examples still fool this model
    """
    # Predict on clean samples
    if hasattr(model, 'predict_proba'):
        y_pred_clean = model.predict(X_clean)
    else:
        y_pred_clean = model.predict(X_clean)
    
    # Predict on adversarial samples
    y_pred_adv = model.predict(X_adv)
    
    # Calculate metrics
    clean_accuracy = accuracy_score(y_true, y_pred_clean)
    adv_accuracy = accuracy_score(y_true, y_pred_adv)
    transfer_rate = 1 - adv_accuracy  # How many are still misclassified
    
    return {
        'model': model_name,
        'clean_accuracy': clean_accuracy,
        'adv_accuracy': adv_accuracy,
        'transfer_rate': transfer_rate
    }

def main():
    print("\n" + "="*70)
    print("TRANSFERABILITY ANALYSIS")
    print("="*70)
    
    # Load data
    print("\n[STEP 1] Loading data and models...")
    X_train, X_test, y_train, y_test, scaler, feature_names = load_processed_data()
    
    # Extract attack samples
    X_test_attacks = X_test[y_test == 1]
    y_test_attacks = y_test[y_test == 1]
    
    # Use same 10,000 samples as attack script
    sample_size = 10000
    indices = np.random.choice(len(X_test_attacks), sample_size, replace=False)
    X_clean = X_test_attacks[indices]
    y_true = y_test_attacks[indices]
    
    print(f"  Using {len(X_clean):,} attack samples")
    
    # Load defender models
    defender_models = {
        'LogisticRegression': load_defender_model('LogisticRegression'),
        'SVM': load_defender_model('SVM'),
        'RandomForest': load_defender_model('RandomForest'),
        'XGBoost': load_defender_model('XGBoost'),
        'MLP': load_defender_model('MLP')
    }
    print(f"✓ Loaded {len(defender_models)} defender models")
    
    # Load adversarial examples
    attack_types = ['fgsm', 'pgd']
    epsilon_values = [0.01, 0.05, 0.1, 0.2]
    
    # Results storage
    all_results = []
    
    # Analyze each attack type and epsilon
    for attack_type in attack_types:
        print(f"\n{'='*70}")
        print(f"Analyzing {attack_type.upper()} Transferability")
        print(f"{'='*70}")
        
        for eps in epsilon_values:
            print(f"\n--- Epsilon = {eps} ---")
            
            # Load adversarial examples
            adv_path = f'data/results/X_adv_{attack_type}_eps{eps}.npy'
            X_adv = np.load(adv_path)
            
            # Test against each defender
            for model_name, model in defender_models.items():
                result = evaluate_transferability(
                    model, X_clean, X_adv, y_true, model_name
                )
                result['attack'] = attack_type.upper()
                result['epsilon'] = eps
                all_results.append(result)
                
                print(f"  {model_name:<20} "
                      f"Clean: {result['clean_accuracy']:.4f} | "
                      f"Adv: {result['adv_accuracy']:.4f} | "
                      f"Transfer: {result['transfer_rate']:.4f}")
    
    # Convert to DataFrame
    df_results = pd.DataFrame(all_results)
    
    # Save results
    df_results.to_csv('data/results/transferability_results.csv', index=False)
    joblib.dump(df_results, 'data/results/transferability_results.pkl')
    print("\n✓ Saved transferability results")
    
    # Create transferability matrices for best epsilon (0.1)
    print("\n" + "="*70)
    print("TRANSFERABILITY MATRICES (ε=0.1)")
    print("="*70)
    
    for attack_type in attack_types:
        print(f"\n{attack_type.upper()} Attack (ε=0.1):")
        print("-"*70)
        
        # Filter results for this attack and epsilon
        subset = df_results[
            (df_results['attack'] == attack_type.upper()) & 
            (df_results['epsilon'] == 0.1)
        ]
        
        # Display table
        print(f"{'Model':<20} {'Clean Acc':<12} {'Adv Acc':<12} {'Transfer Rate':<15}")
        print("-"*70)
        for _, row in subset.iterrows():
            print(f"{row['model']:<20} "
                  f"{row['clean_accuracy']:<12.4f} "
                  f"{row['adv_accuracy']:<12.4f} "
                  f"{row['transfer_rate']:<15.4f}")
    
    # Summary statistics
    print("\n" + "="*70)
    print("SUMMARY: Average Transfer Rates by Model")
    print("="*70)
    
    summary = df_results.groupby('model')['transfer_rate'].agg(['mean', 'std', 'max'])
    summary = summary.sort_values('mean', ascending=False)
    
    print(f"\n{'Model':<20} {'Mean Transfer':<15} {'Std':<10} {'Max':<10}")
    print("-"*70)
    for model, row in summary.iterrows():
        print(f"{model:<20} {row['mean']:<15.4f} {row['std']:<10.4f} {row['max']:<10.4f}")
    
    # Best attack configuration
    print("\n" + "="*70)
    print("BEST ATTACK CONFIGURATION (Highest Transfer Rate)")
    print("="*70)
    
    best_idx = df_results['transfer_rate'].idxmax()
    best_result = df_results.loc[best_idx]
    
    print(f"\nAttack: {best_result['attack']}")
    print(f"Epsilon: {best_result['epsilon']}")
    print(f"Target Model: {best_result['model']}")
    print(f"Transfer Rate: {best_result['transfer_rate']:.4f} ({best_result['transfer_rate']*100:.2f}%)")
    print(f"Adversarial Accuracy: {best_result['adv_accuracy']:.4f}")
    
    print("\n" + "="*70)
    print("TRANSFERABILITY ANALYSIS COMPLETE!")
    print("="*70)
    print("\nKey Findings:")
    print("  1. Check which models are most vulnerable to transfer attacks")
    print("  2. Identify if Random Forest/XGBoost resist better than linear models")
    print("  3. Compare FGSM vs PGD transferability")
    print("\nNext steps:")
    print("  1. Test against autoencoder: python src/07_adaptive_attacks.py")
    print("  2. Generate visualizations: python src/08_visualize_results.py")
    print("="*70)

if __name__ == "__main__":
    main()
