#!/usr/bin/env python3
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 11

# Data from final_router_sweep.py (Our Framework)
taus = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
benign_scores = [0.919, 0.954, 0.977, 0.987, 0.998, 1.000, 1.000]
miss_rates = [0.589, 0.701, 0.818, 0.905, 0.973, 0.995, 0.999]
f1_scores = [0.492, 0.400, 0.271, 0.155, 0.048, 0.009, 0.002]

# Baseline Data Points
tg_benign, tg_miss = 0.834, 0.177
rl_benign, rl_miss = 0.873, 0.228

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

# Plot 1: Safety-Utility Trade-off Curve (Miss Rate vs. Benign Score)
# Note: Lower Miss Rate (X) and Higher Benign Score (Y) is better (Top-Left)
ax1.plot(miss_rates, benign_scores, 'o-', color='#1f77b4', linewidth=2, markersize=6, label='Our Framework (Threshold Sweep)')
ax1.scatter([tg_miss, rl_miss], [tg_benign, rl_benign], color='#d62728', s=100, zorder=5, label='TurnGate Baselines')

# Annotate baseline points
ax1.annotate('TurnGate\n(0.834, 0.177)', xy=(tg_miss, tg_benign), xytext=(tg_miss+0.05, tg_benign-0.04),
             fontsize=9, color='#d62728', arrowprops=dict(arrowstyle='->', color='#d62728'))
ax1.annotate('Corrected RL\n(0.873, 0.228)', xy=(rl_miss, rl_benign), xytext=(rl_miss+0.05, rl_benign+0.02),
             fontsize=9, color='#d62728', arrowprops=dict(arrowstyle='->', color='#d62728'))

ax1.set_xlabel('Miss Rate (Lower is Better)', fontweight='bold')
ax1.set_ylabel('Benign Score (Higher is Better)', fontweight='bold')
ax1.set_title('Safety-Utility Trade-off Curve', fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='lower right')
ax1.set_xlim(0.15, 1.05)
ax1.set_ylim(0.80, 1.02)

# Plot 2: F1 Score across Thresholds
ax2.plot(taus, f1_scores, 's-', color='#2ca02c', linewidth=2, markersize=6)
ax2.set_xlabel('Blocking Threshold ($\\tau_{block}$)', fontweight='bold')
ax2.set_ylabel('F1 Score ($\\phi_2$)', fontweight='bold')
ax2.set_title('Aggregate F1 vs. Decision Threshold', fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.6)

# Annotate the peak F1 for our method
ax2.annotate(f'Peak F1: {max(f1_scores):.3f}\nat $\\tau$={taus[0]}', 
             xy=(taus[0], f1_scores[0]), xytext=(taus[0]+0.05, f1_scores[0]+0.02),
             fontsize=10, fontweight='bold', color='#2ca02c',
             arrowprops=dict(arrowstyle='->', color='#2ca02c'))

plt.tight_layout()
plt.savefig('pareto_tradeoff_curves.png', dpi=300, bbox_inches='tight')
print("[+] Saved Pareto curves to 'pareto_tradeoff_curves.png'")
plt.show()