"""
Train Baseline Defender Models
Trains: Logistic Regression, SVM, Random Forest, XGBoost, MLP
"""

import sys
import os
import time
sys.path.append('src')

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, classification_report
)

from utils import load_processed_data

def train_and_evaluate_model(model, model_name, X_train, y_train, X_test, y_test):
    """Train a model and evaluate its performance"""
    print(f"\n{'='*70}")
    print(f"Training: {model_name}")
    print(f"{'='*70}")
    
    # Train
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Predict probabilities (for ROC-AUC)
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = model.decision_function(X_test)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    print(f"✓ Training completed in {train_time:.2f} seconds")
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    
    # Save model
    model_path = f'models/defenders/{model_name}.pkl'
    joblib.dump(model, model_path)
    print(f"\n✓ Saved model to {model_path}")
    
    # Save metrics
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'train_time': train_time
    }
    metrics_path = f'models/defenders/{model_name}_metrics.pkl'
    joblib.dump(metrics, metrics_path)
    
    return model, metrics

def main():
    print("\n" + "="*70)
    print("BASELINE DEFENDER TRAINING PIPELINE")
    print("="*70)
    
    # Load preprocessed data
    print("\n[STEP 1] Loading preprocessed data...")
    X_train, X_test, y_train, y_test, scaler, feature_names = load_processed_data()
    
    print("\n[STEP 2] Training baseline defenders...")
    print("This will train 6 models. Estimated time: 10-15 minutes")
    
    results = {}
    
    # 1. Logistic Regression (fastest)
    print("\n" + ">"*70)
    print("[1/6] LOGISTIC REGRESSION")
    print(">"*70)
    lr_model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    model, metrics = train_and_evaluate_model(
        lr_model, 'LogisticRegression', 
        X_train, y_train, X_test, y_test
    )
    results['LogisticRegression'] = metrics
    
    # 2. Support Vector Machine
    print("\n" + ">"*70)
    print("[2/6] SUPPORT VECTOR MACHINE")
    print(">"*70)
    print("⚠ Warning: SVM is slow on large datasets. Using subset for training...")
    # Use subset for SVM (it's very slow on large data)
    subset_size = 50000
    indices = np.random.choice(len(X_train), subset_size, replace=False)
    X_train_subset = X_train[indices]
    y_train_subset = y_train[indices]
    
    svm_model = SVC(
        kernel='rbf',
        probability=True,
        random_state=42,
        verbose=False
    )
    model, metrics = train_and_evaluate_model(
        svm_model, 'SVM',
        X_train_subset, y_train_subset, X_test, y_test
    )
    results['SVM'] = metrics
    
    # 3. Random Forest
    print("\n" + ">"*70)
    print("[3/6] RANDOM FOREST")
    print(">"*70)
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    model, metrics = train_and_evaluate_model(
        rf_model, 'RandomForest',
        X_train, y_train, X_test, y_test
    )
    results['RandomForest'] = metrics
    
    # 4. XGBoost
    print("\n" + ">"*70)
    print("[4/6] XGBOOST")
    print(">"*70)
    xgb_model = XGBClassifier(
        n_estimators=100,
        max_depth=10,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    model, metrics = train_and_evaluate_model(
        xgb_model, 'XGBoost',
        X_train, y_train, X_test, y_test
    )
    results['XGBoost'] = metrics
    
    # 5. Multi-Layer Perceptron (Neural Network)
    print("\n" + ">"*70)
    print("[5/6] MULTI-LAYER PERCEPTRON (MLP)")
    print(">"*70)
    mlp_model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        max_iter=50,
        random_state=42,
        verbose=False,
        early_stopping=True
    )
    model, metrics = train_and_evaluate_model(
        mlp_model, 'MLP',
        X_train, y_train, X_test, y_test
    )
    results['MLP'] = metrics
    
    # Summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*70)
    print(f"\n{'Model':<25} {'Accuracy':<12} {'F1-Score':<12} {'ROC-AUC':<12} {'Time (s)':<12}")
    print("-"*70)
    
    for model_name, metrics in results.items():
        print(f"{model_name:<25} "
              f"{metrics['accuracy']:<12.4f} "
              f"{metrics['f1_score']:<12.4f} "
              f"{metrics['roc_auc']:<12.4f} "
              f"{metrics['train_time']:<12.2f}")
    
    # Save summary
    joblib.dump(results, 'models/defenders/training_summary.pkl')
    print(f"\n✓ Saved training summary to models/defenders/training_summary.pkl")
    
    print("\n" + "="*70)
    print("Next steps:")
    print("  1. Train autoencoder anomaly detector: python src/04_train_autoencoder.py")
    print("  2. Implement attacks: python src/05_attack_fgsm_pgd.py")
    print("="*70)

if __name__ == "__main__":
    main()
