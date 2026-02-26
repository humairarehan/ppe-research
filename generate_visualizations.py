"""
Generate Comprehensive Visualizations and Metrics for Model Comparison
Creates graphs, charts, and detailed metrics for all trained models
"""
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path
import seaborn as sns
from datetime import datetime

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_results(results_path):
    """Load comparison results from JSON"""
    with open(results_path, 'r') as f:
        data = json.load(f)
    return data

def filter_successful_models(models):
    """Filter only successful models"""
    return [m for m in models if m['status'] == 'success' and m.get('map50_95', 0) > 0]

def create_map_comparison(models, output_dir):
    """Create mAP comparison bar chart"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    model_names = [m['model'] for m in models]
    map50 = [m['map50'] for m in models]
    map50_95 = [m['map50_95'] for m in models]
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    # mAP@0.5
    bars1 = ax1.bar(model_names, map50, color=colors[:len(models)], alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('mAP@0.5', fontsize=12, fontweight='bold')
    ax1.set_title('Mean Average Precision @ IoU=0.5', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, max(map50) * 1.2)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # mAP@0.5:0.95
    bars2 = ax2.bar(model_names, map50_95, color=colors[:len(models)], alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('mAP@0.5:0.95', fontsize=12, fontweight='bold')
    ax2.set_title('Mean Average Precision @ IoU=0.5:0.95', fontsize=14, fontweight='bold')
    ax2.set_ylim(0, max(map50_95) * 1.2)
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'map_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'map_comparison.png'}")
    plt.close()

def create_training_time_comparison(models, output_dir):
    """Create training time comparison chart"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    model_names = [m['model'] for m in models]
    time_hours = [m['training_time_hours'] for m in models]
    time_minutes = [m['training_time_minutes'] for m in models]
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    # Hours
    bars1 = ax1.barh(model_names, time_hours, color=colors[:len(models)], alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_xlabel('Training Time (hours)', fontsize=12, fontweight='bold')
    ax1.set_title('Training Duration (Hours)', fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, hours) in enumerate(zip(bars1, time_hours)):
        ax1.text(hours, bar.get_y() + bar.get_height()/2.,
                f'  {hours:.1f}h',
                ha='left', va='center', fontweight='bold', fontsize=10)
    
    # Log scale for better visualization
    ax2.barh(model_names, time_minutes, color=colors[:len(models)], alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_xlabel('Training Time (minutes, log scale)', fontsize=12, fontweight='bold')
    ax2.set_title('Training Duration (Log Scale)', fontsize=14, fontweight='bold')
    ax2.set_xscale('log')
    ax2.grid(axis='x', alpha=0.3, which='both')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'training_time_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'training_time_comparison.png'}")
    plt.close()

def create_precision_recall_comparison(models, output_dir):
    """Create precision and recall comparison"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    model_names = [m['model'] for m in models]
    precision = [m['precision'] for m in models]
    recall = [m['recall'] for m in models]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, precision, width, label='Precision', 
                   color='#FF6B6B', alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, recall, width, label='Recall',
                   color='#4ECDC4', alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Precision vs Recall Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.legend(fontsize=11, frameon=True, shadow=True)
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'precision_recall_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'precision_recall_comparison.png'}")
    plt.close()

def create_f1_score_comparison(models, output_dir):
    """Create F1 score comparison"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    model_names = [m['model'] for m in models]
    f1_scores = []
    
    for m in models:
        p = m['precision']
        r = m['recall']
        f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
        f1_scores.append(f1)
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    bars = ax.bar(model_names, f1_scores, color=colors[:len(models)], 
                  alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax.set_ylabel('F1 Score', fontsize=12, fontweight='bold')
    ax.set_title('F1 Score Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(f1_scores) * 1.2)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.4f}',
               ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'f1_score_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'f1_score_comparison.png'}")
    plt.close()

def create_efficiency_comparison(models, output_dir):
    """Create efficiency comparison (mAP per hour)"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    model_names = [m['model'] for m in models]
    efficiency = [m['map50_95'] / m['training_time_hours'] for m in models]
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    bars = ax.bar(model_names, efficiency, color=colors[:len(models)], 
                  alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax.set_ylabel('mAP@0.5:0.95 per Hour', fontsize=12, fontweight='bold')
    ax.set_title('Training Efficiency (mAP per Training Hour)', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(efficiency) * 1.2)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.4f}',
               ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'efficiency_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'efficiency_comparison.png'}")
    plt.close()

def create_radar_chart(models, output_dir):
    """Create radar chart comparing all metrics"""
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # Metrics to compare (normalized)
    categories = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall', 'F1-Score', 'Efficiency']
    N = len(categories)
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    for idx, model in enumerate(models):
        p = model['precision']
        r = model['recall']
        f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
        efficiency = model['map50_95'] / model['training_time_hours']
        
        # Normalize values to 0-1 range
        max_map50 = max([m['map50'] for m in models])
        max_map50_95 = max([m['map50_95'] for m in models])
        max_eff = max([m['map50_95'] / m['training_time_hours'] for m in models])
        
        values = [
            model['map50'] / max_map50,
            model['map50_95'] / max_map50_95,
            p,
            r,
            f1,
            efficiency / max_eff
        ]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=model['model'], 
                color=colors[idx], alpha=0.8)
        ax.fill(angles, values, alpha=0.15, color=colors[idx])
    
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11, frameon=True, shadow=True)
    ax.set_title('Multi-Metric Model Comparison', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'radar_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'radar_comparison.png'}")
    plt.close()

def create_scatter_plot(models, output_dir):
    """Create scatter plot: mAP vs Training Time"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    for idx, model in enumerate(models):
        ax.scatter(model['training_time_hours'], model['map50_95'], 
                  s=500, alpha=0.6, color=colors[idx], edgecolors='black', linewidth=2,
                  label=model['model'])
        
        # Add model name annotation
        ax.annotate(model['model'], 
                   xy=(model['training_time_hours'], model['map50_95']),
                   xytext=(10, 10), textcoords='offset points',
                   fontsize=11, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor=colors[idx], alpha=0.3))
    
    ax.set_xlabel('Training Time (hours)', fontsize=12, fontweight='bold')
    ax.set_ylabel('mAP@0.5:0.95', fontsize=12, fontweight='bold')
    ax.set_title('Accuracy vs Training Time Trade-off', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11, frameon=True, shadow=True)
    
    # Add quadrant lines
    mean_time = np.mean([m['training_time_hours'] for m in models])
    mean_map = np.mean([m['map50_95'] for m in models])
    ax.axhline(y=mean_map, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(x=mean_time, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'accuracy_vs_time_scatter.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'accuracy_vs_time_scatter.png'}")
    plt.close()

def create_summary_table(models, output_dir):
    """Create a comprehensive summary table image"""
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare table data
    headers = ['Model', 'mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall', 'F1-Score', 'Time (h)', 'Efficiency']
    table_data = []
    
    for model in models:
        p = model['precision']
        r = model['recall']
        f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
        efficiency = model['map50_95'] / model['training_time_hours']
        
        row = [
            model['model'],
            f"{model['map50']:.4f}",
            f"{model['map50_95']:.4f}",
            f"{p:.4f}",
            f"{r:.4f}",
            f"{f1:.4f}",
            f"{model['training_time_hours']:.2f}",
            f"{efficiency:.4f}"
        ]
        table_data.append(row)
    
    # Create table
    table = ax.table(cellText=table_data, colLabels=headers, cellLoc='center',
                    loc='center', bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4ECDC4')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style rows with alternating colors
    colors = ['#FFE5E5', '#E5F7F7', '#E5EBF7']
    for i, row in enumerate(table_data):
        for j in range(len(headers)):
            table[(i+1, j)].set_facecolor(colors[i % len(colors)])
    
    # Highlight best values
    best_map50_95_idx = max(range(len(models)), key=lambda i: models[i]['map50_95'])
    table[(best_map50_95_idx + 1, 2)].set_facecolor('#90EE90')
    table[(best_map50_95_idx + 1, 2)].set_text_props(weight='bold')
    
    plt.title('Comprehensive Model Comparison Table', fontsize=16, fontweight='bold', pad=20)
    plt.savefig(output_dir / 'summary_table.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'summary_table.png'}")
    plt.close()

def create_metrics_dashboard(models, output_dir):
    """Create a comprehensive dashboard with multiple metrics"""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    model_names = [m['model'] for m in models]
    
    # 1. mAP@0.5:0.95
    ax1 = fig.add_subplot(gs[0, 0])
    map50_95 = [m['map50_95'] for m in models]
    ax1.bar(model_names, map50_95, color=colors[:len(models)], alpha=0.7)
    ax1.set_title('mAP@0.5:0.95', fontweight='bold')
    ax1.set_ylabel('Score')
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. Training Time
    ax2 = fig.add_subplot(gs[0, 1])
    time_hours = [m['training_time_hours'] for m in models]
    ax2.bar(model_names, time_hours, color=colors[:len(models)], alpha=0.7)
    ax2.set_title('Training Time', fontweight='bold')
    ax2.set_ylabel('Hours')
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Precision
    ax3 = fig.add_subplot(gs[0, 2])
    precision = [m['precision'] for m in models]
    ax3.bar(model_names, precision, color=colors[:len(models)], alpha=0.7)
    ax3.set_title('Precision', fontweight='bold')
    ax3.set_ylabel('Score')
    ax3.set_ylim(0, 1)
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. Recall
    ax4 = fig.add_subplot(gs[1, 0])
    recall = [m['recall'] for m in models]
    ax4.bar(model_names, recall, color=colors[:len(models)], alpha=0.7)
    ax4.set_title('Recall', fontweight='bold')
    ax4.set_ylabel('Score')
    ax4.set_ylim(0, 1)
    ax4.grid(axis='y', alpha=0.3)
    
    # 5. F1 Score
    ax5 = fig.add_subplot(gs[1, 1])
    f1_scores = []
    for m in models:
        p, r = m['precision'], m['recall']
        f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
        f1_scores.append(f1)
    ax5.bar(model_names, f1_scores, color=colors[:len(models)], alpha=0.7)
    ax5.set_title('F1 Score', fontweight='bold')
    ax5.set_ylabel('Score')
    ax5.set_ylim(0, 1)
    ax5.grid(axis='y', alpha=0.3)
    
    # 6. Efficiency
    ax6 = fig.add_subplot(gs[1, 2])
    efficiency = [m['map50_95'] / m['training_time_hours'] for m in models]
    ax6.bar(model_names, efficiency, color=colors[:len(models)], alpha=0.7)
    ax6.set_title('Efficiency (mAP/hour)', fontweight='bold')
    ax6.set_ylabel('Score')
    ax6.grid(axis='y', alpha=0.3)
    
    # 7. Batch Size
    ax7 = fig.add_subplot(gs[2, 0])
    batch_sizes = [m['batch_size'] for m in models]
    ax7.bar(model_names, batch_sizes, color=colors[:len(models)], alpha=0.7)
    ax7.set_title('Batch Size', fontweight='bold')
    ax7.set_ylabel('Batch Size')
    ax7.grid(axis='y', alpha=0.3)
    
    # 8. Comparison Text Summary
    ax8 = fig.add_subplot(gs[2, 1:])
    ax8.axis('off')
    
    best_model = max(models, key=lambda x: x['map50_95'])
    fastest_model = min(models, key=lambda x: x['training_time_hours'])
    most_efficient = max(models, key=lambda x: x['map50_95'] / x['training_time_hours'])
    
    summary_text = f"""
    🏆 BEST ACCURACY: {best_model['model']} (mAP@0.5:0.95: {best_model['map50_95']:.4f})
    
    ⚡ FASTEST TRAINING: {fastest_model['model']} ({fastest_model['training_time_hours']:.2f} hours)
    
    🎯 MOST EFFICIENT: {most_efficient['model']} 
       ({most_efficient['map50_95'] / most_efficient['training_time_hours']:.4f} mAP/hour)
    
    📊 Total Models Compared: {len(models)}
    📅 Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    """
    
    ax8.text(0.1, 0.5, summary_text, transform=ax8.transAxes, 
            fontsize=11, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3),
            family='monospace')
    
    fig.suptitle('Model Comparison Dashboard', fontsize=18, fontweight='bold')
    plt.savefig(output_dir / 'metrics_dashboard.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'metrics_dashboard.png'}")
    plt.close()

def generate_markdown_report(data, models, output_dir):
    """Generate a comprehensive markdown report with all metrics"""
    report = f"""# Object Detection Model Comparison Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Dataset:** {data['dataset']}  
**Dataset Size:** {data['dataset_size']}  
**Classes:** {data['classes']}  

---

## Executive Summary

"""
    
    # Find best models
    best_accuracy = max(models, key=lambda x: x['map50_95'])
    fastest = min(models, key=lambda x: x['training_time_hours'])
    most_efficient = max(models, key=lambda x: x['map50_95'] / x['training_time_hours'])
    
    report += f"""
### 🏆 Key Findings

- **Best Accuracy:** {best_accuracy['model']} with mAP@0.5:0.95 of {best_accuracy['map50_95']:.4f}
- **Fastest Training:** {fastest['model']} completed in {fastest['training_time_hours']:.2f} hours
- **Most Efficient:** {most_efficient['model']} achieved {most_efficient['map50_95'] / most_efficient['training_time_hours']:.4f} mAP per training hour

---

## Detailed Results

"""
    
    for model in models:
        p = model['precision']
        r = model['recall']
        f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
        efficiency = model['map50_95'] / model['training_time_hours']
        
        report += f"""
### {model['model']}

| Metric | Value |
|--------|-------|
| **Status** | ✅ {model['status'].upper()} |
| **mAP@0.5** | {model['map50']:.4f} |
| **mAP@0.5:0.95** | {model['map50_95']:.4f} |
| **Precision** | {p:.4f} |
| **Recall** | {r:.4f} |
| **F1 Score** | {f1:.4f} |
| **Training Time** | {model['training_time_hours']:.2f} hours ({model['training_time_minutes']:.1f} min) |
| **Epochs** | {model['epochs']} |
| **Image Size** | {model['imgsz']}x{model['imgsz']} |
| **Batch Size** | {model['batch_size']} |
| **Efficiency** | {efficiency:.4f} mAP/hour |
| **Best Weights** | `{model['best_weights']}` |

"""
    
    report += """
---

## Comparative Analysis

### Performance Metrics

"""
    
    # Create comparison table
    report += "| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 Score | Time (h) | Efficiency |\n"
    report += "|-------|---------|--------------|-----------|---------|----------|----------|------------|\n"
    
    for model in models:
        p = model['precision']
        r = model['recall']
        f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
        efficiency = model['map50_95'] / model['training_time_hours']
        
        report += f"| {model['model']} | {model['map50']:.4f} | {model['map50_95']:.4f} | "
        report += f"{p:.4f} | {r:.4f} | {f1:.4f} | {model['training_time_hours']:.2f} | {efficiency:.4f} |\n"
    
    report += """
---

## Visualizations

All comparison charts have been generated in the `outputs/model_comparison/visualizations/` directory:

1. **map_comparison.png** - Side-by-side mAP comparison
2. **training_time_comparison.png** - Training duration analysis
3. **precision_recall_comparison.png** - Precision vs Recall metrics
4. **f1_score_comparison.png** - F1 score comparison
5. **efficiency_comparison.png** - Training efficiency analysis
6. **radar_comparison.png** - Multi-metric radar chart
7. **accuracy_vs_time_scatter.png** - Trade-off analysis
8. **summary_table.png** - Comprehensive metrics table
9. **metrics_dashboard.png** - All-in-one dashboard

---

## Recommendations

"""
    
    # Add recommendations based on results
    if best_accuracy['model'] == fastest['model']:
        report += f"✅ **{best_accuracy['model']}** is the clear winner - achieving both the highest accuracy and fastest training time.\n\n"
    else:
        report += f"""
- Use **{best_accuracy['model']}** when accuracy is the primary concern
- Use **{fastest['model']}** when fast iteration and development speed are critical
- Use **{most_efficient['model']}** for the best balance of accuracy and training time

"""
    
    report += """
## Conclusion

This comprehensive comparison provides insights into model performance across multiple dimensions. 
Consider your specific requirements (accuracy vs speed vs resource constraints) when selecting a model for deployment.

---

*Report generated automatically by the model comparison framework*
"""
    
    # Save markdown report
    report_path = output_dir / 'DETAILED_COMPARISON_REPORT.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"✓ Saved: {report_path}")

def main():
    """Main execution"""
    print("\n" + "=" * 70)
    print("📊 GENERATING COMPREHENSIVE VISUALIZATIONS AND METRICS")
    print("=" * 70)
    
    # Paths
    results_path = Path("outputs/model_comparison/comparison_report.json")
    output_dir = Path("outputs/model_comparison/visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("\n📁 Loading results...")
    data = load_results(results_path)
    models = filter_successful_models(data['models'])
    
    print(f"✓ Found {len(models)} successful models: {', '.join([m['model'] for m in models])}")
    
    # Generate all visualizations
    print("\n🎨 Generating visualizations...\n")
    
    create_map_comparison(models, output_dir)
    create_training_time_comparison(models, output_dir)
    create_precision_recall_comparison(models, output_dir)
    create_f1_score_comparison(models, output_dir)
    create_efficiency_comparison(models, output_dir)
    create_radar_chart(models, output_dir)
    create_scatter_plot(models, output_dir)
    create_summary_table(models, output_dir)
    create_metrics_dashboard(models, output_dir)
    
    # Generate markdown report
    print("\n📝 Generating detailed markdown report...")
    generate_markdown_report(data, models, output_dir.parent)
    
    print("\n" + "=" * 70)
    print("✨ ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("=" * 70)
    print(f"\n📂 Output directory: {output_dir}")
    print(f"📄 Detailed report: {output_dir.parent / 'DETAILED_COMPARISON_REPORT.md'}")
    print("\n🎉 Complete!")

if __name__ == '__main__':
    main()
