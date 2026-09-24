"""
Implement FGSM and PGD Adversarial Attacks
White-box gradient-based attacks on MLP classifier
"""

import sys
import os
sys.path.append('src')

import numpy as np
import torch
import torch.nn as nn
import joblib
from sklearn.metrics import accuracy_score, classification_report
import time

from utils import load_processed_data

class MLPClassifierPyTorch(nn.Module):
    """
    PyTorch wrapper for sklearn MLP to enable gradient-based attacks
    """
    def __init__(self, input_dim=69):
        super(MLPClassifierPyTorch, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)  # Binary classification
        )
    
    def forward(self, x):
        return self.network(x)

def train_pytorch_mlp(X_train, y_train, X_test, y_test, device):
    """
    Train a PyTorch MLP (needed for gradient-based attacks)
    """
    print("\n[TRAINING PYTORCH MLP FOR ATTACKS]")
    print("="*70)
    
    model = MLPClassifierPyTorch(input_dim=X_train.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    y_train_tensor = torch.LongTensor(y_train).to(device)
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    y_test_tensor = torch.LongTensor(y_test).to(device)
    
    # Train
    batch_size = 256
    num_epochs = 20
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for i in range(0, len(X_train_tensor), batch_size):
            batch_X = X_train_tensor[i:i+batch_size]
            batch_y = y_train_tensor[i:i+batch_size]
            
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if (epoch + 1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                outputs = model(X_test_tensor)
                _, predicted = torch.max(outputs, 1)
                accuracy = (predicted == y_test_tensor).sum().item() / len(y_test_tensor)
            print(f"  Epoch [{epoch+1}/{num_epochs}] - Loss: {total_loss/len(X_train_tensor):.6f} - Test Acc: {accuracy:.4f}")
    
    # Final evaluation
    model.eval()
    with torch.no_grad():
        outputs = model(X_test_tensor)
        _, predicted = torch.max(outputs, 1)
        accuracy = accuracy_score(y_test, predicted.cpu().numpy())
    
    print(f"\n✓ PyTorch MLP trained - Test Accuracy: {accuracy:.4f}")
    print("="*70)
    
    return model

def fgsm_attack(model, x, y, epsilon, device):
    """
    Fast Gradient Sign Method (FGSM) Attack
    
    Args:
        model: PyTorch model
        x: Input samples (attack samples only)
        y: True labels
        epsilon: Perturbation magnitude
        device: cuda/cpu
    
    Returns:
        Adversarial examples
    """
    x = torch.FloatTensor(x).to(device)
    y = torch.LongTensor(y).to(device)
    
    x.requires_grad = True
    
    # Forward pass
    outputs = model(x)
    loss = nn.CrossEntropyLoss()(outputs, y)
    
    # Backward pass
    model.zero_grad()
    loss.backward()
    
    # Generate adversarial example
    x_adv = x + epsilon * x.grad.sign()
    
    return x_adv.detach().cpu().numpy()

def pgd_attack(model, x, y, epsilon, alpha, num_steps, device):
    """
    Projected Gradient Descent (PGD) Attack
    
    Args:
        model: PyTorch model
        x: Input samples
        y: True labels
        epsilon: Maximum perturbation
        alpha: Step size
        num_steps: Number of attack iterations
        device: cuda/cpu
    
    Returns:
        Adversarial examples
    """
    x = torch.FloatTensor(x).to(device)
    y = torch.LongTensor(y).to(device)
    x_orig = x.clone()
    
    # Random initialization
    x_adv = x + torch.zeros_like(x).uniform_(-epsilon, epsilon)
    
    for step in range(num_steps):
        x_adv.requires_grad = True
        
        outputs = model(x_adv)
        loss = nn.CrossEntropyLoss()(outputs, y)
        
        model.zero_grad()
        loss.backward()
        
        # Update adversarial example
        with torch.no_grad():
            x_adv = x_adv + alpha * x_adv.grad.sign()
            
            # Project back to epsilon ball
            perturbation = torch.clamp(x_adv - x_orig, -epsilon, epsilon)
            x_adv = x_orig + perturbation
    
    return x_adv.detach().cpu().numpy()

def evaluate_attack(model, X_clean, X_adv, y_true, attack_name, device):
    """Evaluate attack success rate"""
    model.eval()
    
    with torch.no_grad():
        # Clean accuracy
        X_clean_tensor = torch.FloatTensor(X_clean).to(device)
        outputs_clean = model(X_clean_tensor)
        _, pred_clean = torch.max(outputs_clean, 1)
        clean_acc = (pred_clean.cpu().numpy() == y_true).mean()
        
        # Adversarial accuracy
        X_adv_tensor = torch.FloatTensor(X_adv).to(device)
        outputs_adv = model(X_adv_tensor)
        _, pred_adv = torch.max(outputs_adv, 1)
        adv_acc = (pred_adv.cpu().numpy() == y_true).mean()
    
    evasion_rate = 1 - adv_acc
    
    # Calculate perturbation magnitude
    l2_norm = np.linalg.norm(X_adv - X_clean, axis=1).mean()
    linf_norm = np.abs(X_adv - X_clean).max(axis=1).mean()
    
    print(f"\n{attack_name} Results:")
    print(f"  Clean Accuracy: {clean_acc:.4f}")
    print(f"  Adversarial Accuracy: {adv_acc:.4f}")
    print(f"  Evasion Rate: {evasion_rate:.4f} ({evasion_rate*100:.2f}%)")
    print(f"  Average L2 Perturbation: {l2_norm:.6f}")
    print(f"  Average L∞ Perturbation: {linf_norm:.6f}")
    
    return {
        'clean_accuracy': clean_acc,
        'adversarial_accuracy': adv_acc,
        'evasion_rate': evasion_rate,
        'l2_perturbation': l2_norm,
        'linf_perturbation': linf_norm
    }

def main():
    print("\n" + "="*70)
    print("ADVERSARIAL ATTACKS: FGSM & PGD")
    print("="*70)
    
    # Load data
    print("\n[STEP 1] Loading preprocessed data...")
    X_train, X_test, y_train, y_test, scaler, feature_names = load_processed_data()
    
    # Extract only attack samples for adversarial perturbation
    print("\n[STEP 2] Extracting attack samples...")
    X_test_attacks = X_test[y_test == 1]
    y_test_attacks = y_test[y_test == 1]
    
    # Limit to 10,000 samples for faster experimentation
    sample_size = min(10000, len(X_test_attacks))
    indices = np.random.choice(len(X_test_attacks), sample_size, replace=False)
    X_test_attacks = X_test_attacks[indices]
    y_test_attacks = y_test_attacks[indices]
    
    print(f"  Using {len(X_test_attacks):,} attack samples for testing")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[STEP 3] Using device: {device}")
    
    # Train PyTorch MLP
    print("\n[STEP 4] Training PyTorch MLP (for gradient-based attacks)...")
    model = train_pytorch_mlp(X_train, y_train, X_test, y_test, device)
    
    # Save PyTorch model
    torch.save(model.state_dict(), 'models/defenders/MLP_PyTorch.pth')
    print("✓ Saved PyTorch MLP to models/defenders/MLP_PyTorch.pth")
    
    # Run FGSM Attack
    print("\n" + "="*70)
    print("[STEP 5] Running FGSM Attack")
    print("="*70)
    
    epsilon_values = [0.01, 0.05, 0.1, 0.2]
    fgsm_results = {}
    
    for eps in epsilon_values:
        print(f"\n--- FGSM with epsilon={eps} ---")
        start_time = time.time()
        X_adv_fgsm = fgsm_attack(model, X_test_attacks, y_test_attacks, eps, device)
        attack_time = time.time() - start_time
        
        results = evaluate_attack(model, X_test_attacks, X_adv_fgsm, y_test_attacks, f"FGSM (ε={eps})", device)
        results['epsilon'] = eps
        results['attack_time'] = attack_time
        fgsm_results[f'epsilon_{eps}'] = results
        
        # Save adversarial examples
        np.save(f'data/results/X_adv_fgsm_eps{eps}.npy', X_adv_fgsm)
    
    # Run PGD Attack
    print("\n" + "="*70)
    print("[STEP 6] Running PGD Attack")
    print("="*70)
    
    pgd_results = {}
    
    for eps in epsilon_values:
        print(f"\n--- PGD with epsilon={eps}, alpha={eps/4}, steps=40 ---")
        start_time = time.time()
        X_adv_pgd = pgd_attack(
            model, X_test_attacks, y_test_attacks,
            epsilon=eps, alpha=eps/4, num_steps=40, device=device
        )
        attack_time = time.time() - start_time
        
        results = evaluate_attack(model, X_test_attacks, X_adv_pgd, y_test_attacks, f"PGD (ε={eps})", device)
        results['epsilon'] = eps
        results['attack_time'] = attack_time
        pgd_results[f'epsilon_{eps}'] = results
        
        # Save adversarial examples
        np.save(f'data/results/X_adv_pgd_eps{eps}.npy', X_adv_pgd)
    
    # Save all results
    attack_results = {
        'fgsm': fgsm_results,
        'pgd': pgd_results
    }
    joblib.dump(attack_results, 'data/results/attack_results.pkl')
    
    # Summary
    print("\n" + "="*70)
    print("ATTACK SUMMARY")
    print("="*70)
    print("\nFGSM Attack Results:")
    print(f"{'Epsilon':<10} {'Evasion Rate':<15} {'L2 Norm':<15} {'Time (s)':<10}")
    print("-"*70)
    for eps in epsilon_values:
        r = fgsm_results[f'epsilon_{eps}']
        print(f"{eps:<10} {r['evasion_rate']:<15.4f} {r['l2_perturbation']:<15.6f} {r['attack_time']:<10.2f}")
    
    print("\nPGD Attack Results:")
    print(f"{'Epsilon':<10} {'Evasion Rate':<15} {'L2 Norm':<15} {'Time (s)':<10}")
    print("-"*70)
    for eps in epsilon_values:
        r = pgd_results[f'epsilon_{eps}']
        print(f"{eps:<10} {r['evasion_rate']:<15.4f} {r['l2_perturbation']:<15.6f} {r['attack_time']:<10.2f}")
    
    print("\n" + "="*70)
    print("✓ Attacks complete! Results saved to data/results/")
    print("="*70)
    print("\nNext steps:")
    print("  1. Transferability analysis: python src/06_evaluate_transferability.py")
    print("  2. Test against autoencoder: python src/07_adaptive_attacks.py")
    print("="*70)

if __name__ == "__main__":
    main()
