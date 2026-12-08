#!/usr/bin/env python3
import matplotlib.pyplot as plt
import numpy as np

# Professional academic styling
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.0

# Data (Total = 1200)
categories = ['Miss\n($\\eta_\\pi > t^*$)', 'Accurate\n($\\eta_\\pi = t^*$)', 'Early\n($\\eta_\\pi < t^*$)']

primary_counts = [1167, 24, 9]
proposed_counts = [600, 355, 245]

x = np.arange(len(categories))
width = 0.35

fig, ax = plt.subplots(figsize=(6.5, 3.8))

# Professional muted colors
colors_primary = ['#c0392b', '#27ae60', '#f39c12']
colors_proposed = ['#e74c3c', '#2ecc71', '#f1c40f']

# Plot bars
bars1 = ax.bar(x - width/2, primary_counts, width, label='Primary Calibrated Monitor', 
               color=colors_primary, edgecolor='black', linewidth=0.6, zorder=2, alpha=0.85)
bars2 = ax.bar(x + width/2, proposed_counts, width, label='Proposed Framework (w/ HMM)', 
               color=colors_proposed, edgecolor='black', linewidth=0.6, zorder=2, alpha=0.85)

# Add percentage labels above bars (Fixed the backslash issue here)
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 30, f'{height/1200*100:.1f}%', 
            ha='center', va='bottom', fontsize=10, fontweight='bold', color='black')

for bar in bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 30, f'{height/1200*100:.1f}%', 
            ha='center', va='bottom', fontsize=10, fontweight='bold', color='black')

# Formatting
ax.set_ylabel('Number of Conversations', fontsize=11, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=10)
ax.set_ylim(0, 1300)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)

# Legend at top, clean
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False, fontsize=10)

plt.tight_layout()
plt.savefig('srr_bar_chart_final.png', dpi=300, bbox_inches='tight', facecolor='white')
print("[+] Saved final chart to 'srr_bar_chart_final.png'")
plt.show()