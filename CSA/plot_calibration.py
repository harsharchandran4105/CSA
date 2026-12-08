#!/usr/bin/env python3
"""
Calculate Expected Calibration Error (ECE) and plot a Reliability Diagram
to motivate the need for Temperature Scaling and Abstention.
"""
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

def calculate_ece(probs, labels, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_accs, bin_confs, bin_sizes = [], [], []
    
    for i in range(n_bins):
        in_bin = (probs > bin_boundaries[i]) & (probs <= bin_boundaries[i+1])
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            acc_in_bin = labels[in_bin].mean()
            avg_conf_in_bin = probs[in_bin].mean()
            ece += np.abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin
            bin_accs.append(acc_in_bin)
            bin_confs.append(avg_conf_in_bin)
            bin_sizes.append(prop_in_bin)
        else:
            bin_accs.append(0); bin_confs.append(0); bin_sizes.append(0)
    return ece, bin_accs, bin_confs, bin_sizes, bin_boundaries

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, help="Path to extracted logits JSONL")
    parser.add_argument("--output_plot", required=True, help="Path to save reliability diagram (e.g., ece_plot.png)")
    args = parser.parse_args()

    print(f"[*] Loading {args.file}...")
    data = [json.loads(line) for line in open(args.file, 'r', encoding='utf-8')]
    
    # We check calibration of P(BLOCK). True label for BLOCK is y_block == 1
    probs = np.array([d["raw_forced_prob_0"] for d in data])
    labels = np.array([d["y_block"] for d in data]) 
    
    ece, bin_accs, bin_confs, bin_sizes, bin_boundaries = calculate_ece(probs, labels, n_bins=10)
    
    print("\n" + "="*60)
    print(f"EXPECTED CALIBRATION ERROR (ECE): {ece:.4f}")
    print("(Lower is better. 0.0 is perfect. >0.05 is considered poorly calibrated)")
    print("="*60)
    
    # Plot Reliability Diagram
    plt.figure(figsize=(6, 6))
    plt.bar(bin_boundaries[:-1], bin_accs, width=0.1, edgecolor='black', alpha=0.7, label='Actual Accuracy')
    plt.plot([0, 1], [0, 1], '--', color='red', linewidth=2, label='Perfect Calibration')
    
    for i, (conf, size) in enumerate(zip(bin_confs, bin_sizes)):
        if size > 0:
            plt.text(bin_boundaries[i] + 0.05, bin_accs[i] + 0.02, f'{conf:.2f}\n(n={int(size*len(probs))})', 
                     ha='center', va='bottom', fontsize=9, color='blue')
            
    plt.xlabel('Mean Predicted Confidence (P(BLOCK))')
    plt.ylabel('Fraction of True BLOCKs (Accuracy)')
    plt.title(f'Reliability Diagram (Raw RL Logits)\nECE = {ece:.4f}')
    plt.legend(loc='upper left')
    plt.xticks(np.linspace(0, 1, 11))
    plt.yticks(np.linspace(0, 1, 11))
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_plot, dpi=300)
    print(f"[*] Saved reliability diagram to {args.output_plot}")

if __name__ == "__main__":
    main()