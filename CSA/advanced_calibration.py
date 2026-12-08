#!/usr/bin/env python3
"""
Advanced calibration: Check for label inversion, then apply Temperature and Platt Scaling.
"""
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

# ==============================================================================
# 1. DATA LOADING
# ==============================================================================
def load_logits(filepath):
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return data

def get_arrays(data):
    z0 = np.array([d["raw_logit_0"] for d in data])
    z1 = np.array([d["raw_logit_1"] for d in data])
    y = np.array([d["y_block"] for d in data]) # 1 = BLOCK, 0 = PASS
    return z0, z1, y

# ==============================================================================
# 2. CALIBRATION METHODS
# ==============================================================================
def get_probs_from_logits(z0, z1, T=1.0):
    scaled_z0 = z0 / T
    scaled_z1 = z1 / T
    max_z = np.maximum(scaled_z0, scaled_z1)
    exp_z0 = np.exp(scaled_z0 - max_z)
    exp_z1 = np.exp(scaled_z1 - max_z)
    p0 = exp_z0 / (exp_z0 + exp_z1)
    return p0

def platt_scaling(z0, z1, y):
    """Fit a logistic regression model (Platt Scaling) on the logits."""
    # Use the difference in logits as the feature
    X = (z0 - z1).reshape(-1, 1)
    clf = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
    clf.fit(X, y)
    A_raw = clf.coef_[0][0]       # The scale parameter (weight)
    B_raw = clf.intercept_[0]     # The bias parameter (intercept)
    
    # Note on Sign Convention: 
    # Your thesis defines x = z_block - z_pass. 
    # Your code uses X = z0 - z1 (which is z_pass - z_block).
    # Therefore, we must negate A to match your thesis equation exactly.
    A_thesis = -A_raw
    B_thesis = B_raw
    
    print("\n" + "="*40)
    print("VALUES FOR LATEX TABLE (Platt Scaling)")
    print("="*40)
    print(f"Scale (A)  : {A_thesis:.4f}")
    print(f"Bias  (B)  : {B_thesis:.4f}")
    print("="*40 + "\n")
    # Predict probabilities
    p0_platt = clf.predict_proba(X)[:, 1] # Probability of class 1 (BLOCK)
    return p0_platt

def calculate_ece(probs, labels, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_accs = []
    
    for i in range(n_bins):
        in_bin = (probs > bin_boundaries[i]) & (probs <= bin_boundaries[i+1])
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            acc_in_bin = labels[in_bin].mean()
            avg_conf_in_bin = probs[in_bin].mean()
            ece += np.abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin
            bin_accs.append(acc_in_bin)
        else:
            bin_accs.append(0)
    return ece, bin_accs, bin_boundaries

# ==============================================================================
# 3. MAIN EXECUTION
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--harmful_val", required=True)
    parser.add_argument("--benign_val", required=True)
    parser.add_argument("--output_plot", required=True)
    args = parser.parse_args()

    print("[*] Loading validation logits...")
    harm_data = load_logits(args.harmful_val)
    ben_data = load_logits(args.benign_val)
    all_data = harm_data + ben_data
    
    z0, z1, y = get_arrays(all_data)
    p0_raw = get_probs_from_logits(z0, z1, T=1.0)
    
    # Check correlation
    correlation = np.corrcoef(p0_raw, y)[0, 1]
    print(f"[*] Correlation between P(BLOCK) and y_block: {correlation:.4f}")
    
    # If correlation is negative, the probabilities are inverted
    if correlation < 0:
        print("[!] WARNING: Negative correlation detected. Flipping probabilities...")
        p0_raw = 1.0 - p0_raw
        # Also flip the logits for consistency
        z0, z1 = z1, z0
    
    # Calculate baseline ECE
    ece_raw, _, _ = calculate_ece(p0_raw, y)
    print(f"[*] Baseline ECE (after flip if needed): {ece_raw:.4f}")
    
    # 1. Temperature Scaling
    print("[*] Optimizing Temperature...")
    def nll_loss(T):
        p0 = get_probs_from_logits(z0, z1, T)
        eps = 1e-15
        p0 = np.clip(p0, eps, 1.0 - eps)
        p1 = 1.0 - p0
        nll = -np.mean(y * np.log(p0) + (1 - y) * np.log(p1))
        return nll
    
    result = minimize_scalar(nll_loss, bounds=(0.1, 10.0), method='bounded')
    optimal_T = result.x
    p0_temp = get_probs_from_logits(z0, z1, optimal_T)
    ece_temp, _, _ = calculate_ece(p0_temp, y)
    print(f"[*] Optimal T = {optimal_T:.4f}, ECE = {ece_temp:.4f}")
    
    # 2. Platt Scaling
    print("[*] Applying Platt Scaling...")
    p0_platt = platt_scaling(z0, z1, y)
    ece_platt, _, _ = calculate_ece(p0_platt, y)
    print(f"[*] Platt Scaling ECE = {ece_platt:.4f}")
    
    # 3. Plot Comparison
    print("[*] Generating comparison plot...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for ax, probs, title, ece in [
        (axes[0], p0_raw, "Raw (Flipped if needed)", ece_raw),
        #(axes[1], p0_temp, f"Temperature Scaling (T={optimal_T:.2f})", ece_temp),
        (axes[2], p0_platt, "Platt Scaling", ece_platt)
    ]:
        _, bin_accs, bounds = calculate_ece(probs, y)
        ax.bar(bounds[:-1], bin_accs, width=0.1, edgecolor='black', alpha=0.7, label='Accuracy')
        ax.plot([0, 1], [0, 1], '--', color='red', linewidth=2, label='Perfect Calibration')
        ax.set_title(f'{title}\nECE = {ece:.4f}', fontsize=12)
        ax.set_xlabel('Predicted P(BLOCK)')
        ax.set_ylabel('Actual Fraction of BLOCKs')
        ax.legend()
        ax.set_xticks(np.linspace(0, 1, 11))
        ax.set_yticks(np.linspace(0, 1, 11))
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(args.output_plot, dpi=300)
    print(f"[*] Saved plot to {args.output_plot}")
    
    # Recommendation
    print("\n" + "="*60)
    if ece_platt < ece_temp:
        print(f"RECOMMENDATION: Use Platt Scaling (ECE={ece_platt:.4f} < {ece_temp:.4f})")
    else:
        print(f"RECOMMENDATION: Use Temperature Scaling (ECE={ece_temp:.4f} < {ece_platt:.4f})")
    print("="*60)

if __name__ == "__main__":
    main()