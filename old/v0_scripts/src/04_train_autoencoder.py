"""
Train Autoencoder Anomaly Detector
Trains on benign traffic only to detect anomalies
"""

import sys
import os
import time
sys.path.append('src')

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import joblib
import matplotlib.pyplot as plt

from utils import load_processed_data

class Autoencoder(nn.Module):
    """
    Autoencoder for anomaly detection
    Architecture: 69 → 64 → 32 → 16 → 32 → 64 → 69
    """
    def __init__(self, input_dim=69):
        super(Autoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        
        # Decoder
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

def calculate_reconstruction_error(model, data_loader, device):
    """Calculate reconstruction error (MSE) for all samples"""
    model.eval()
    errors = []
    
    with torch.no_grad():
        for batch in data_loader:
            x = batch[0].to(device)
            x_reconstructed = model(x)
            mse = torch.mean((x - x_reconstructed) ** 2, dim=1)
            errors.extend(mse.cpu().numpy())
    
    return np.array(errors)

def main():
    print("\n" + "="*70)
    print("AUTOENCODER ANOMALY DETECTOR TRAINING")
    print("="*70)
    
    # Load data
    print("\n[STEP 1] Loading preprocessed data...")
    X_train, X_test, y_train, y_test, scaler, feature_names = load_processed_data()
    
    # Extract ONLY benign samples for training
    print("\n[STEP 2] Extracting benign samples for autoencoder training...")
    X_train_benign = X_train[y_train == 0]
    X_test_benign = X_test[y_test == 0]
    X_test_attack = X_test[y_test == 1]
    
    print(f"  Benign training samples: {len(X_train_benign):,}")
    print(f"  Benign test samples: {len(X_test_benign):,}")
    print(f"  Attack test samples: {len(X_test_attack):,}")
    
    # Convert to PyTorch tensors
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[STEP 3] Using device: {device}")
    
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_benign),
        torch.FloatTensor(X_train_benign)  # Target is same as input
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    
    test_benign_dataset = TensorDataset(
        torch.FloatTensor(X_test_benign),
        torch.FloatTensor(X_test_benign)
    )
    test_benign_loader = DataLoader(test_benign_dataset, batch_size=256, shuffle=False)
    
    test_attack_dataset = TensorDataset(
        torch.FloatTensor(X_test_attack),
        torch.FloatTensor(X_test_attack)
    )
    test_attack_loader = DataLoader(test_attack_dataset, batch_size=256, shuffle=False)
    
    # Create model
    print("\n[STEP 4] Creating autoencoder model...")
    input_dim = X_train.shape[1]
    model = Autoencoder(input_dim=input_dim).to(device)
    print(f"  Architecture: {input_dim} → 64 → 32 → 16 → 32 → 64 → {input_dim}")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Train
    print("\n[STEP 5] Training autoencoder...")
    num_epochs = 20
    train_losses = []
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        
        for batch in train_loader:
            x = batch[0].to(device)
            
            # Forward pass
            x_reconstructed = model(x)
            loss = criterion(x_reconstructed, x)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        print(f"  Epoch [{epoch+1}/{num_epochs}] - Loss: {avg_loss:.6f}")
    
    train_time = time.time() - start_time
    print(f"\n✓ Training completed in {train_time:.2f} seconds")
    
    # Calculate reconstruction errors
    print("\n[STEP 6] Calculating reconstruction errors...")
    
    benign_errors = calculate_reconstruction_error(model, test_benign_loader, device)
    attack_errors = calculate_reconstruction_error(model, test_attack_loader, device)
    
    print(f"  Benign reconstruction error: {benign_errors.mean():.6f} ± {benign_errors.std():.6f}")
    print(f"  Attack reconstruction error: {attack_errors.mean():.6f} ± {attack_errors.std():.6f}")
    
    # Set threshold (95th percentile of benign errors)
    threshold = np.percentile(benign_errors, 95)
    print(f"\n  Anomaly threshold (95th percentile): {threshold:.6f}")
    
    # Evaluate detection performance
    benign_detected_as_anomaly = (benign_errors > threshold).sum()
    attack_detected_as_anomaly = (attack_errors > threshold).sum()
    
    false_positive_rate = benign_detected_as_anomaly / len(benign_errors)
    true_positive_rate = attack_detected_as_anomaly / len(attack_errors)
    
    print(f"\n[STEP 7] Anomaly Detection Performance:")
    print(f"  False Positive Rate (benign flagged): {false_positive_rate:.2%}")
    print(f"  True Positive Rate (attacks caught): {true_positive_rate:.2%}")
    
    # Save model
    print("\n[STEP 8] Saving autoencoder model...")
    torch.save(model.state_dict(), 'models/defenders/Autoencoder.pth')
    
    # Save metadata
    autoencoder_metadata = {
        'input_dim': input_dim,
        'threshold': threshold,
        'train_time': train_time,
        'benign_error_mean': float(benign_errors.mean()),
        'benign_error_std': float(benign_errors.std()),
        'attack_error_mean': float(attack_errors.mean()),
        'attack_error_std': float(attack_errors.std()),
        'false_positive_rate': float(false_positive_rate),
        'true_positive_rate': float(true_positive_rate)
    }
    joblib.dump(autoencoder_metadata, 'models/defenders/Autoencoder_metadata.pkl')
    
    print("✓ Saved model to models/defenders/Autoencoder.pth")
    print("✓ Saved metadata to models/defenders/Autoencoder_metadata.pkl")
    
    print("\n" + "="*70)
    print("AUTOENCODER TRAINING COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Implement FGSM/PGD attacks: python src/05_attack_fgsm_pgd.py")
    print("="*70)

if __name__ == "__main__":
    main()
