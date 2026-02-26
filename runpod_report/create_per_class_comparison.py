"""
COMPREHENSIVE PER-CLASS COMPARISON
YOLOv8n vs RT-DETR-L: Detailed Class-wise Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy.stats import pearsonr

print("="*70)
print("  COMPREHENSIVE PER-CLASS COMPARISON")
print("  YOLOv8n vs RT-DETR-L")
print("="*70)

# Create output directories
output_dir = 'per_class_comparison'
os.makedirs(output_dir, exist_ok=True)
os.makedirs(f'{output_dir}/figures', exist_ok=True)
os.makedirs(f'{output_dir}/tables', exist_ok=True)

# Load data
print("\nLoading per-class data...")
yolov8n_df = pd.read_csv('per_class_metrics/tables/YOLOv8n_per_class.csv')
rtdetr_df = pd.read_csv('per_class_metrics/tables/RT-DETR-L_per_class.csv')

print(f"✓ YOLOv8n: {len(yolov8n_df)} classes")
print(f"✓ RT-DETR-L: {len(rtdetr_df)} classes")

# Merge dataframes
merged_df = pd.merge(
    yolov8n_df[['Class ID', 'Class Name', 'AP@50 (%)', 'AP@50-95 (%)']],
    rtdetr_df[['Class ID', 'AP@50 (%)', 'AP@50-95 (%)']],
    on='Class ID',
    suffixes=('_YOLOv8n', '_RT-DETR-L')
)

# Calculate differences
merged_df['AP50_Diff'] = merged_df['AP@50 (%)_YOLOv8n'] - merged_df['AP@50 (%)_RT-DETR-L']
merged_df['AP50-95_Diff'] = merged_df['AP@50-95 (%)_YOLOv8n'] - merged_df['AP@50-95 (%)_RT-DETR-L']
merged_df['Average_AP50'] = (merged_df['AP@50 (%)_YOLOv8n'] + merged_df['AP@50 (%)_RT-DETR-L']) / 2

print("\n" + "="*70)
print("GENERATING COMPREHENSIVE ANALYSIS")
print("="*70)

# ==============================================================================
# FIGURE 13: Side-by-side AP@50 comparison
# ==============================================================================

fig, ax = plt.subplots(figsize=(14, 10))

# Sort by average AP
merged_sorted = merged_df.sort_values('Average_AP50', ascending=True)

y_pos = np.arange(len(merged_sorted))
width = 0.35

bars1 = ax.barh(y_pos - width/2, merged_sorted['AP@50 (%)_YOLOv8n'], 
               width, label='YOLOv8n', color='#3498db', alpha=0.8)
bars2 = ax.barh(y_pos + width/2, merged_sorted['AP@50 (%)_RT-DETR-L'], 
               width, label='RT-DETR-L', color='#e74c3c', alpha=0.8)

ax.set_yticks(y_pos)
ax.set_yticklabels(merged_sorted['Class Name'], fontsize=7)
ax.set_xlabel('Average Precision @ IoU=0.50 (%)', fontsize=11, fontweight='bold')
ax.set_title('Per-Class AP@50 Comparison: YOLOv8n vs RT-DETR-L\nAll 43 PPE Classes', 
             fontsize=13, fontweight='bold', pad=15)
ax.legend(fontsize=10, loc='lower right')
ax.grid(axis='x', alpha=0.3)
ax.set_xlim(0, 100)

plt.tight_layout()
plt.savefig(f'{output_dir}/figures/figure13_perclass_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/figures/figure13_perclass_comparison.pdf', bbox_inches='tight')
print("✓ Figure 13: Per-class AP@50 comparison (all 43 classes)")
plt.close()

# ==============================================================================
# FIGURE 14: Scatter plot - YOLOv8n vs RT-DETR-L correlation
# ==============================================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# AP@50 correlation
ax1.scatter(merged_df['AP@50 (%)_YOLOv8n'], merged_df['AP@50 (%)_RT-DETR-L'], 
           alpha=0.6, s=100, color='#3498db', edgecolors='black')
ax1.plot([0, 100], [0, 100], 'r--', linewidth=2, label='Perfect correlation')

corr50, p_val50 = pearsonr(merged_df['AP@50 (%)_YOLOv8n'], merged_df['AP@50 (%)_RT-DETR-L'])
ax1.text(5, 90, f'Pearson r = {corr50:.3f}\np-value = {p_val50:.2e}', 
        fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

ax1.set_xlabel('YOLOv8n AP@50 (%)', fontsize=11, fontweight='bold')
ax1.set_ylabel('RT-DETR-L AP@50 (%)', fontsize=11, fontweight='bold')
ax1.set_title('Per-Class Correlation: AP@50', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(alpha=0.3)
ax1.set_xlim(0, 100)
ax1.set_ylim(0, 100)

# AP@50-95 correlation
ax2.scatter(merged_df['AP@50-95 (%)_YOLOv8n'], merged_df['AP@50-95 (%)_RT-DETR-L'],
           alpha=0.6, s=100, color='#e74c3c', edgecolors='black')
ax2.plot([0, 100], [0, 100], 'r--', linewidth=2, label='Perfect correlation')

corr5095, p_val5095 = pearsonr(merged_df['AP@50-95 (%)_YOLOv8n'], merged_df['AP@50-95 (%)_RT-DETR-L'])
ax2.text(5, 90, f'Pearson r = {corr5095:.3f}\np-value = {p_val5095:.2e}', 
        fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

ax2.set_xlabel('YOLOv8n AP@50-95 (%)', fontsize=11, fontweight='bold')
ax2.set_ylabel('RT-DETR-L AP@50-95 (%)', fontsize=11, fontweight='bold')
ax2.set_title('Per-Class Correlation: AP@50-95', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(alpha=0.3)
ax2.set_xlim(0, 100)
ax2.set_ylim(0, 100)

plt.tight_layout()
plt.savefig(f'{output_dir}/figures/figure14_correlation_analysis.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/figures/figure14_correlation_analysis.pdf', bbox_inches='tight')
print("✓ Figure 14: Correlation analysis between models")
plt.close()

# ==============================================================================
# FIGURE 15: Performance difference heatmap
# ==============================================================================

fig, ax = plt.subplots(figsize=(12, 10))

# Sort by difference
diff_sorted = merged_df.sort_values('AP50_Diff', ascending=True)

colors = ['#e74c3c' if x < 0 else '#3498db' for x in diff_sorted['AP50_Diff']]

bars = ax.barh(range(len(diff_sorted)), diff_sorted['AP50_Diff'], color=colors, alpha=0.7, edgecolor='black')

ax.set_yticks(range(len(diff_sorted)))
ax.set_yticklabels(diff_sorted['Class Name'], fontsize=7)
ax.set_xlabel('AP@50 Difference (YOLOv8n - RT-DETR-L) %', fontsize=11, fontweight='bold')
ax.set_title('Per-Class Performance Difference\nPositive = YOLOv8n Better, Negative = RT-DETR-L Better', 
             fontsize=13, fontweight='bold', pad=15)
ax.axvline(x=0, color='black', linestyle='--', linewidth=2)
ax.grid(axis='x', alpha=0.3)

# Add legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#3498db', label='YOLOv8n Better'),
                   Patch(facecolor='#e74c3c', label='RT-DETR-L Better')]
ax.legend(handles=legend_elements, loc='lower right')

plt.tight_layout()
plt.savefig(f'{output_dir}/figures/figure15_performance_difference.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/figures/figure15_performance_difference.pdf', bbox_inches='tight')
print("✓ Figure 15: Performance difference analysis")
plt.close()

# ==============================================================================
# FIGURE 16: Top 10 Hardest vs Easiest Classes
# ==============================================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Hardest classes (lowest average AP)
hardest = merged_df.nsmallest(10, 'Average_AP50')

y_pos = np.arange(len(hardest))
width = 0.35

ax1.barh(y_pos - width/2, hardest['AP@50 (%)_YOLOv8n'], width, 
        label='YOLOv8n', color='#3498db', alpha=0.8)
ax1.barh(y_pos + width/2, hardest['AP@50 (%)_RT-DETR-L'], width, 
        label='RT-DETR-L', color='#e74c3c', alpha=0.8)

ax1.set_yticks(y_pos)
ax1.set_yticklabels(hardest['Class Name'], fontsize=9)
ax1.set_xlabel('AP@50 (%)', fontsize=11, fontweight='bold')
ax1.set_title('Top 10 Hardest Classes', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(axis='x', alpha=0.3)
ax1.invert_yaxis()

# Easiest classes (highest average AP)
easiest = merged_df.nlargest(10, 'Average_AP50')

y_pos = np.arange(len(easiest))

ax2.barh(y_pos - width/2, easiest['AP@50 (%)_YOLOv8n'], width, 
        label='YOLOv8n', color='#3498db', alpha=0.8)
ax2.barh(y_pos + width/2, easiest['AP@50 (%)_RT-DETR-L'], width, 
        label='RT-DETR-L', color='#e74c3c', alpha=0.8)

ax2.set_yticks(y_pos)
ax2.set_yticklabels(easiest['Class Name'], fontsize=9)
ax2.set_xlabel('AP@50 (%)', fontsize=11, fontweight='bold')
ax2.set_title('Top 10 Easiest Classes', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(axis='x', alpha=0.3)
ax2.invert_yaxis()

plt.tight_layout()
plt.savefig(f'{output_dir}/figures/figure16_hardest_easiest_classes.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/figures/figure16_hardest_easiest_classes.pdf', bbox_inches='tight')
print("✓ Figure 16: Hardest and easiest classes")
plt.close()

# ==============================================================================
# TABLE 5: Statistical Summary
# ==============================================================================

summary_data = {
    'Metric': [
        'Mean AP@50 (%)',
        'Median AP@50 (%)',
        'Std Dev AP@50 (%)',
        'Min AP@50 (%)',
        'Max AP@50 (%)',
        'Mean AP@50-95 (%)',
        'Median AP@50-95 (%)',
        'Std Dev AP@50-95 (%)',
        'Pearson Correlation (AP@50)',
        'Classes where YOLOv8n better',
        'Classes where RT-DETR-L better',
        'Classes with <10% difference'
    ],
    'YOLOv8n': [
        merged_df['AP@50 (%)_YOLOv8n'].mean(),
        merged_df['AP@50 (%)_YOLOv8n'].median(),
        merged_df['AP@50 (%)_YOLOv8n'].std(),
        merged_df['AP@50 (%)_YOLOv8n'].min(),
        merged_df['AP@50 (%)_YOLOv8n'].max(),
        merged_df['AP@50-95 (%)_YOLOv8n'].mean(),
        merged_df['AP@50-95 (%)_YOLOv8n'].median(),
        merged_df['AP@50-95 (%)_YOLOv8n'].std(),
        f'{corr50:.3f}',
        len(merged_df[merged_df['AP50_Diff'] > 0]),
        len(merged_df[merged_df['AP50_Diff'] < 0]),
        len(merged_df[abs(merged_df['AP50_Diff']) < 10])
    ],
    'RT-DETR-L': [
        merged_df['AP@50 (%)_RT-DETR-L'].mean(),
        merged_df['AP@50 (%)_RT-DETR-L'].median(),
        merged_df['AP@50 (%)_RT-DETR-L'].std(),
        merged_df['AP@50 (%)_RT-DETR-L'].min(),
        merged_df['AP@50 (%)_RT-DETR-L'].max(),
        merged_df['AP@50-95 (%)_RT-DETR-L'].mean(),
        merged_df['AP@50-95 (%)_RT-DETR-L'].median(),
        merged_df['AP@50-95 (%)_RT-DETR-L'].std(),
        '-',
        '-',
        '-',
        '-'
    ]
}

summary_df = pd.DataFrame(summary_data)

# Save CSV
summary_df.to_csv(f'{output_dir}/tables/table5_statistical_summary.csv', index=False)

# Save LaTeX
with open(f'{output_dir}/tables/table5_statistical_summary.tex', 'w') as f:
    f.write("\\begin{table}[h]\n")
    f.write("\\centering\n")
    f.write("\\caption{Per-Class Statistical Summary: YOLOv8n vs RT-DETR-L}\n")
    f.write("\\label{tab:perclass_summary}\n")
    f.write("\\begin{tabular}{lrr}\n")
    f.write("\\hline\n")
    f.write("Metric & YOLOv8n & RT-DETR-L \\\\\n")
    f.write("\\hline\n")
    
    for idx, row in summary_df.iterrows():
        metric = row['Metric']
        yolo_val = row['YOLOv8n'] if isinstance(row['YOLOv8n'], str) else f"{row['YOLOv8n']:.2f}"
        rtdetr_val = row['RT-DETR-L'] if isinstance(row['RT-DETR-L'], str) else f"{row['RT-DETR-L']:.2f}"
        f.write(f"{metric} & {yolo_val} & {rtdetr_val} \\\\\n")
    
    f.write("\\hline\n")
    f.write("\\end{tabular}\n")
    f.write("\\end{table}\n")

print("✓ Table 5: Statistical summary")

# ==============================================================================
# TABLE 6: Top Winners for each model
# ==============================================================================

# Classes where YOLOv8n wins by most
yolo_wins = merged_df[merged_df['AP50_Diff'] > 0].nlargest(10, 'AP50_Diff')
yolo_wins_table = yolo_wins[['Class Name', 'AP@50 (%)_YOLOv8n', 'AP@50 (%)_RT-DETR-L', 'AP50_Diff']]
yolo_wins_table.columns = ['Class', 'YOLOv8n AP@50', 'RT-DETR-L AP@50', 'Difference']
yolo_wins_table.to_csv(f'{output_dir}/tables/table6a_yolov8n_best_classes.csv', index=False)

# Classes where RT-DETR-L wins by most
rtdetr_wins = merged_df[merged_df['AP50_Diff'] < 0].nsmallest(10, 'AP50_Diff')
rtdetr_wins_table = rtdetr_wins[['Class Name', 'AP@50 (%)_YOLOv8n', 'AP@50 (%)_RT-DETR-L', 'AP50_Diff']]
rtdetr_wins_table.columns = ['Class', 'YOLOv8n AP@50', 'RT-DETR-L AP@50', 'Difference']
rtdetr_wins_table.to_csv(f'{output_dir}/tables/table6b_rtdetr_best_classes.csv', index=False)

print("✓ Table 6: Model-specific best classes")

# ==============================================================================
# FINAL SUMMARY
# ==============================================================================

print("\n" + "="*70)
print("  ✅ COMPREHENSIVE PER-CLASS COMPARISON COMPLETE!")
print("="*70)

print(f"\nGenerated files in {output_dir}/:")
print("\nFigures:")
print("  • Figure 13: Per-class AP@50 comparison (all 43 classes)")
print("  • Figure 14: Correlation analysis (scatter plots)")
print("  • Figure 15: Performance difference heatmap")
print("  • Figure 16: Hardest and easiest classes")

print("\nTables:")
print("  • Table 5: Statistical summary")
print("  • Table 6a: Classes where YOLOv8n performs best")
print("  • Table 6b: Classes where RT-DETR-L performs best")

print("\n" + "="*70)
print("KEY FINDINGS:")
print("="*70)

print(f"\n1. Correlation Analysis:")
print(f"   - Pearson correlation (AP@50): {corr50:.3f} (p={p_val50:.2e})")
print(f"   - Interpretation: {'Strong' if abs(corr50) > 0.7 else 'Moderate'} correlation")
print(f"   - Models agree on class difficulty ranking")

print(f"\n2. Performance Distribution:")
print(f"   - YOLOv8n wins: {len(merged_df[merged_df['AP50_Diff'] > 0])} classes")
print(f"   - RT-DETR-L wins: {len(merged_df[merged_df['AP50_Diff'] < 0])} classes")
print(f"   - Close match (<10% diff): {len(merged_df[abs(merged_df['AP50_Diff']) < 10])} classes")

print(f"\n3. Hardest Class:")
hardest_class = merged_df.nsmallest(1, 'Average_AP50').iloc[0]
print(f"   - {hardest_class['Class Name']}")
print(f"   - YOLOv8n: {hardest_class['AP@50 (%)_YOLOv8n']:.2f}%")
print(f"   - RT-DETR-L: {hardest_class['AP@50 (%)_RT-DETR-L']:.2f}%")

print(f"\n4. Easiest Class:")
easiest_class = merged_df.nlargest(1, 'Average_AP50').iloc[0]
print(f"   - {easiest_class['Class Name']}")
print(f"   - YOLOv8n: {easiest_class['AP@50 (%)_YOLOv8n']:.2f}%")
print(f"   - RT-DETR-L: {easiest_class['AP@50 (%)_RT-DETR-L']:.2f}%")

print("\n" + "="*70)
print("PUBLICATION RECOMMENDATIONS:")
print("="*70)

print("""
For your paper:
1. Use Figure 13 for comprehensive per-class overview
2. Use Figure 14 to show model agreement (correlation analysis)
3. Use Figure 16 to identify hardest/easiest PPE categories
4. Table 5 goes in results section or appendix
5. Discuss class-specific strengths of each architecture

Sample text for paper:
"Per-class analysis reveals strong correlation (r={:.3f}, p<0.001) between
YOLOv8n and RT-DETR-L performance across 43 PPE categories, indicating
consistent class difficulty regardless of architecture paradigm. However,
subtle differences emerge: YOLOv8n outperforms on {} classes while RT-DETR-L
excels on {} classes, suggesting complementary strengths."
""".format(corr50, len(merged_df[merged_df['AP50_Diff'] > 0]), 
           len(merged_df[merged_df['AP50_Diff'] < 0])))

print("\n" + "="*70)
