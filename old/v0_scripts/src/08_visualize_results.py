"""
Generate Publication-Ready Visualizations
Creates figures for research paper
"""

import sys
import os
sys.path.append('src')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Set publication style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

def create_output_dir():
    """Create directory for figures"""
    os.makedirs('figures', exist_ok=True)

def plot_transferability_heatmap():
    """
    Figure 1: Transferability Heatmap
    Shows transfer rates across all models for FGSM and PGD
    """
    # Load results
    df = pd.read_csv('data/results/transferability_results.csv')
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    for idx, attack_type in enumerate(['FGSM', 'PGD']):
        # Filter for epsilon=0.1 (representative)
        subset = df[(df['attack'] == attack_type) & (df['epsilon'] == 0.1)]
        
        # Create pivot table
        pivot = subset.pivot_table(
            values='transfer_rate',
            index='model',
            aggfunc='mean'
        ).sort_values('transfer_rate', ascending=False)
        
        # Plot
        ax = axes[idx]
        bars = ax.barh(pivot.index, pivot['transfer_rate'], color=sns.color_palette("RdYlGn_r", len(pivot)))
        ax.set_xlabel('Transfer Rate', fontweight='bold')
        ax.set_title(f'{attack_type} Attack (ε=0.1)', fontweight='bold')
        ax.set_xlim([0, 1])
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width + 0.02, bar.get_y() + bar.get_height()/2,
                   f'{width:.2f}', ha='left', va='center', fontsize=9)
        
        ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figures/fig1_transferability_heatmap.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/fig1_transferability_heatmap.pdf', bbox_inches='tight')
    print("✓ Saved Figure 1: Transferability Heatmap")
    plt.close()

def plot_evasion_vs_epsilon():
    """
    Figure 2: Evasion Rate vs Epsilon
    Shows how attack strength affects evasion rate
    """
    df = pd.read_csv('data/results/transferability_results.csv')
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    models = ['RandomForest', 'XGBoost', 'MLP']
    colors = {'RandomForest': '#2ecc71', 'XGBoost': '#3498db', 'MLP': '#e74c3c'}
    
    for idx, attack_type in enumerate(['FGSM', 'PGD']):
        ax = axes[idx]
        
        for model in models:
            subset = df[(df['attack'] == attack_type) & (df['model'] == model)]
            subset = subset.sort_values('epsilon')
            
            ax.plot(subset['epsilon'], subset['transfer_rate'], 
                   marker='o', label=model, linewidth=2, 
                   color=colors[model], markersize=6)
        
        ax.set_xlabel('Perturbation Budget (ε)', fontweight='bold')
        ax.set_ylabel('Evasion Rate', fontweight='bold')
        ax.set_title(f'{attack_type} Attack', fontweight='bold')
        ax.legend(loc='best', frameon=True)
        ax.grid(alpha=0.3)
        ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig('figures/fig2_evasion_vs_epsilon.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/fig2_evasion_vs_epsilon.pdf', bbox_inches='tight')
    print("✓ Saved Figure 2: Evasion Rate vs Epsilon")
    plt.close()

def plot_layered_defense_comparison():
    """
    Figure 3: Layered Defense Effectiveness
    Compares single-layer vs multi-layer defense
    """
    df = pd.read_csv('data/results/adaptive_attack_results.csv')
    
    # Filter for PGD attacks only
    df_pgd = df[df['defense'].str.contains('PGD')]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot 1: Random Forest
    ax1 = axes[0]
    rf_data = df_pgd[df_pgd['defense'].str.contains('RandomForest')]
    
    # Extract epsilon values
    epsilons = [0.01, 0.05, 0.1, 0.2]
    classifier_only = [1 - rf_data[rf_data['defense'].str.contains(f'ε={eps}')]['classifier_accuracy'].values[0] 
                      for eps in epsilons]
    full_evasion = [rf_data[rf_data['defense'].str.contains(f'ε={eps}')]['full_evasion_rate'].values[0] 
                   for eps in epsilons]
    
    x = np.arange(len(epsilons))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, classifier_only, width, label='Classifier Only', 
                   color='#e74c3c', alpha=0.8)
    bars2 = ax1.bar(x + width/2, full_evasion, width, label='Classifier + Autoencoder', 
                   color='#2ecc71', alpha=0.8)
    
    ax1.set_xlabel('Perturbation Budget (ε)', fontweight='bold')
    ax1.set_ylabel('Evasion Rate', fontweight='bold')
    ax1.set_title('Random Forest Defense', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(epsilons)
    ax1.legend(loc='best', frameon=True)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0, 1])
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=8)
    
    # Plot 2: XGBoost
    ax2 = axes[1]
    xgb_data = df_pgd[df_pgd['defense'].str.contains('XGBoost')]
    
    classifier_only = [1 - xgb_data[xgb_data['defense'].str.contains(f'ε={eps}')]['classifier_accuracy'].values[0] 
                      for eps in epsilons]
    full_evasion = [xgb_data[xgb_data['defense'].str.contains(f'ε={eps}')]['full_evasion_rate'].values[0] 
                   for eps in epsilons]
    
    bars1 = ax2.bar(x - width/2, classifier_only, width, label='Classifier Only', 
                   color='#e74c3c', alpha=0.8)
    bars2 = ax2.bar(x + width/2, full_evasion, width, label='Classifier + Autoencoder', 
                   color='#2ecc71', alpha=0.8)
    
    ax2.set_xlabel('Perturbation Budget (ε)', fontweight='bold')
    ax2.set_ylabel('Evasion Rate', fontweight='bold')
    ax2.set_title('XGBoost Defense', fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(epsilons)
    ax2.legend(loc='best', frameon=True)
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim([0, 1])
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('figures/fig3_layered_defense.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/fig3_layered_defense.pdf', bbox_inches='tight')
    print("✓ Saved Figure 3: Layered Defense Comparison")
    plt.close()

def plot_autoencoder_detection_rates():
    """
    Figure 4: Autoencoder Detection Performance
    Shows how AE detection rate changes with epsilon
    """
    df = pd.read_csv('data/results/adaptive_attack_results.csv')
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Filter for adversarial attacks
    df_adv = df[~df['defense'].str.contains('Clean')]
    
    # Extract data for FGSM and PGD
    epsilons = [0.01, 0.05, 0.1, 0.2]
    
    fgsm_ae_rates = []
    pgd_ae_rates = []
    
    for eps in epsilons:
        fgsm_row = df_adv[df_adv['defense'].str.contains(f'FGSM ε={eps}')].iloc[0]
        pgd_row = df_adv[df_adv['defense'].str.contains(f'PGD ε={eps}')].iloc[0]
        
        fgsm_ae_rates.append(fgsm_row['ae_detection_rate'])
        pgd_ae_rates.append(pgd_row['ae_detection_rate'])
    
    ax.plot(epsilons, fgsm_ae_rates, marker='o', label='FGSM', 
           linewidth=2, markersize=8, color='#3498db')
    ax.plot(epsilons, pgd_ae_rates, marker='s', label='PGD', 
           linewidth=2, markersize=8, color='#e74c3c')
    
    ax.set_xlabel('Perturbation Budget (ε)', fontweight='bold')
    ax.set_ylabel('Autoencoder Detection Rate', fontweight='bold')
    ax.set_title('Autoencoder Anomaly Detection vs Perturbation Size', fontweight='bold')
    ax.legend(loc='best', frameon=True)
    ax.grid(alpha=0.3)
    ax.set_ylim([0, 1])
    
    # Add annotations
    for i, eps in enumerate(epsilons):
        ax.text(eps, fgsm_ae_rates[i] + 0.05, f'{fgsm_ae_rates[i]:.2f}', 
               ha='center', fontsize=8, color='#3498db')
        ax.text(eps, pgd_ae_rates[i] - 0.05, f'{pgd_ae_rates[i]:.2f}', 
               ha='center', fontsize=8, color='#e74c3c')
    
    plt.tight_layout()
    plt.savefig('figures/fig4_autoencoder_detection.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/fig4_autoencoder_detection.pdf', bbox_inches='tight')
    print("✓ Saved Figure 4: Autoencoder Detection Rates")
    plt.close()

def plot_perturbation_analysis():
    """
    Figure 5: Perturbation Magnitude Analysis
    Shows L2 and L∞ norms for different attacks
    """
    # Load attack results
    results = joblib.load('data/results/attack_results.pkl')
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    epsilons = [0.01, 0.05, 0.1, 0.2]
    
    # FGSM perturbations
    fgsm_l2 = [results['fgsm'][f'epsilon_{eps}']['l2_perturbation'] for eps in epsilons]
    fgsm_linf = [results['fgsm'][f'epsilon_{eps}']['linf_perturbation'] for eps in epsilons]
    
    # PGD perturbations
    pgd_l2 = [results['pgd'][f'epsilon_{eps}']['l2_perturbation'] for eps in epsilons]
    pgd_linf = [results['pgd'][f'epsilon_{eps}']['linf_perturbation'] for eps in epsilons]
    
    # Plot L2 norms
    ax1 = axes[0]
    ax1.plot(epsilons, fgsm_l2, marker='o', label='FGSM', linewidth=2, markersize=8)
    ax1.plot(epsilons, pgd_l2, marker='s', label='PGD', linewidth=2, markersize=8)
    ax1.set_xlabel('Perturbation Budget (ε)', fontweight='bold')
    ax1.set_ylabel('L2 Norm', fontweight='bold')
    ax1.set_title('L2 Perturbation Magnitude', fontweight='bold')
    ax1.legend(loc='best', frameon=True)
    ax1.grid(alpha=0.3)
    
    # Plot L∞ norms
    ax2 = axes[1]
    ax2.plot(epsilons, fgsm_linf, marker='o', label='FGSM', linewidth=2, markersize=8)
    ax2.plot(epsilons, pgd_linf, marker='s', label='PGD', linewidth=2, markersize=8)
    ax2.set_xlabel('Perturbation Budget (ε)', fontweight='bold')
    ax2.set_ylabel('L∞ Norm', fontweight='bold')
    ax2.set_title('L∞ Perturbation Magnitude', fontweight='bold')
    ax2.legend(loc='best', frameon=True)
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figures/fig5_perturbation_analysis.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/fig5_perturbation_analysis.pdf', bbox_inches='tight')
    print("✓ Saved Figure 5: Perturbation Analysis")
    plt.close()

def generate_summary_table():
    """
    Table 1: Baseline Defender Performance
    """
    summary = joblib.load('models/defenders/training_summary.pkl')
    
    df = pd.DataFrame(summary).T
    df = df.sort_values('accuracy', ascending=False)
    
    # Format for LaTeX
    latex_table = df[['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']].to_latex(
        float_format="%.4f",
        caption="Baseline Defender Performance on CICIDS2017 Dataset",
        label="tab:baseline_performance"
    )
    
    with open('figures/table1_baseline_performance.tex', 'w') as f:
        f.write(latex_table)
    
    # Also save as CSV
    df.to_csv('figures/table1_baseline_performance.csv')
    
    print("✓ Saved Table 1: Baseline Performance")

def main():
    print("\n" + "="*70)
    print("GENERATING PUBLICATION-READY VISUALIZATIONS")
    print("="*70)
    
    create_output_dir()
    
    print("\n[Generating Figures]")
    plot_transferability_heatmap()
    plot_evasion_vs_epsilon()
    plot_layered_defense_comparison()
    plot_autoencoder_detection_rates()
    plot_perturbation_analysis()
    
    print("\n[Generating Tables]")
    generate_summary_table()
    
    print("\n" + "="*70)
    print("✓ ALL VISUALIZATIONS COMPLETE!")
    print("="*70)
    print("\nGenerated files in 'figures/' directory:")
    print("  - fig1_transferability_heatmap.png/pdf")
    print("  - fig2_evasion_vs_epsilon.png/pdf")
    print("  - fig3_layered_defense.png/pdf")
    print("  - fig4_autoencoder_detection.png/pdf")
    print("  - fig5_perturbation_analysis.png/pdf")
    print("  - table1_baseline_performance.csv/tex")
    print("\nThese figures are ready for your research paper!")
    print("="*70)

if __name__ == "__main__":
    main()
