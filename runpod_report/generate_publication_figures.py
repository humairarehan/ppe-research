"""
Publication-Quality Figure and Table Generator for PPE Detection Research Paper
Generates all visualizations and tables needed for academic publication
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
import json
import os

# Set base directory
BASE_DIR = Path(r'D:\vizura-research\object_detection_comparison\runpod_report')
os.chdir(BASE_DIR)

# Set publication-quality defaults
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 13

# Color scheme for different models (professional, colorblind-friendly)
COLORS = {
    'YOLOv8n': '#2E86AB',      # Blue
    'YOLOv13n': '#A23B72',     # Purple
    'RT-DETR-L': '#F18F01',    # Orange
    'Faster R-CNN': '#C73E1D'  # Red
}

# Load data
def load_data():
    """Load all experimental data from actual files"""
    print("Loading data from files...")
    
    # Load research results JSON
    with open('research_results_with_actual_data.json', 'r') as f:
        research_data = json.load(f)
    
    # Load CSV data
    csv_data = pd.read_csv('actual_training_comparison.csv')
    
    # Load Faster R-CNN specific data
    with open('faster_rcnn_15epoch_results.json', 'r') as f:
        frcnn_data = json.load(f)
    
    # Build comprehensive data structure
    data = {
        'models': {
            'YOLOv8n': {
                'epochs': 15,
                'mAP50': float(csv_data[csv_data['Model'] == 'YOLOv8n']['mAP50'].values[0]),
                'mAP50_95': float(csv_data[csv_data['Model'] == 'YOLOv8n']['mAP50-95'].values[0]),
                'precision': float(csv_data[csv_data['Model'] == 'YOLOv8n']['Precision'].values[0]),
                'recall': float(csv_data[csv_data['Model'] == 'YOLOv8n']['Recall'].values[0]),
                'training_time': float(csv_data[csv_data['Model'] == 'YOLOv8n']['Training Time (hrs)'].values[0]),
                'architecture': 'Single-stage',
                'backbone': research_data['models']['yolov8n']['model_config']['backbone'],
                'params_M': 3.2,
                'gflops': 8.7
            },
            'YOLOv13n': {
                'epochs': 15,
                'mAP50': float(csv_data[csv_data['Model'] == 'YOLOv13n']['mAP50'].values[0]),
                'mAP50_95': float(csv_data[csv_data['Model'] == 'YOLOv13n']['mAP50-95'].values[0]),
                'precision': float(csv_data[csv_data['Model'] == 'YOLOv13n']['Precision'].values[0]),
                'recall': float(csv_data[csv_data['Model'] == 'YOLOv13n']['Recall'].values[0]),
                'training_time': float(csv_data[csv_data['Model'] == 'YOLOv13n']['Training Time (hrs)'].values[0]),
                'architecture': 'Single-stage',
                'backbone': 'HyperACE + FullPAD',
                'params_M': 3.1,
                'gflops': 8.4,
                'mAP75': research_data['models']['yolov13n']['training_results']['final_metrics']['mAP75'] * 100
            },
            'RT-DETR-L': {
                'epochs': 15,
                'mAP50': float(csv_data[csv_data['Model'] == 'RT-DETR-L']['mAP50'].values[0]),
                'mAP50_95': float(csv_data[csv_data['Model'] == 'RT-DETR-L']['mAP50-95'].values[0]),
                'precision': float(csv_data[csv_data['Model'] == 'RT-DETR-L']['Precision'].values[0]),
                'recall': float(csv_data[csv_data['Model'] == 'RT-DETR-L']['Recall'].values[0]),
                'training_time': float(csv_data[csv_data['Model'] == 'RT-DETR-L']['Training Time (hrs)'].values[0]),
                'architecture': 'Transformer',
                'backbone': research_data['models']['rtdetr-l']['model_config']['backbone'],
                'params_M': 32.0,
                'gflops': 92.0
            },
            'Faster R-CNN': {
                'epochs': 15,
                'mAP50': frcnn_data['metrics']['mAP50'],
                'mAP50_95': frcnn_data['metrics']['mAP50-95'],
                'mAP75': frcnn_data['metrics']['mAP75'],
                'precision': None,
                'recall': None,
                'training_time': frcnn_data['results']['duration_hours'],
                'architecture': 'Two-stage',
                'backbone': 'ResNet50-FPN',
                'params_M': 41.8,
                'gflops': 134.0,
                'AP_small': frcnn_data['metrics']['AP_small'],
                'AP_medium': frcnn_data['metrics']['AP_medium'],
                'AP_large': frcnn_data['metrics']['AP_large']
            }
        },
        'dataset': research_data['dataset'],
        'hardware': {
            'device': research_data['hardware']['device'],
            'vram_gb': int(research_data['hardware']['vram_gb']),
            'cuda_version': research_data['hardware']['cuda_version'],
            'cost_per_hour': 1.89
        },
        'experiment': research_data['experiment']
    }
    
    print(f"✓ Loaded data for {len(data['models'])} models")
    return data

def create_output_dirs():
    """Create output directories"""
    dirs = [
        'publication_figures',
        'publication_tables',
        'publication_figures/high_res',
        'publication_figures/vector'
    ]
    for d in dirs:
        Path(d).mkdir(exist_ok=True)

# ============================================================================
# FIGURE 1: Main Performance Comparison (Multi-metric Bar Chart)
# ============================================================================
def figure1_performance_comparison(data):
    """Main performance comparison across all metrics"""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle('Performance Comparison Across Detection Architectures', fontweight='bold')
    
    models = list(data['models'].keys())
    x = np.arange(len(models))
    width = 0.6
    
    # Plot 1: mAP@50
    ax1 = axes[0, 0]
    map50_values = [data['models'][m]['mAP50'] for m in models]
    bars1 = ax1.bar(x, map50_values, width, color=[COLORS[m] for m in models], 
                    edgecolor='black', linewidth=0.8, alpha=0.85)
    ax1.set_ylabel('mAP@50 (%)', fontweight='bold')
    ax1.set_title('(a) Mean Average Precision @ IoU=0.5')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15, ha='right')
    ax1.set_ylim([0, 65])
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.axhline(y=55, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars1, map50_values)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{val:.2f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    # Plot 2: mAP@50-95
    ax2 = axes[0, 1]
    map50_95_values = [data['models'][m]['mAP50_95'] for m in models]
    bars2 = ax2.bar(x, map50_95_values, width, color=[COLORS[m] for m in models],
                    edgecolor='black', linewidth=0.8, alpha=0.85)
    ax2.set_ylabel('mAP@50-95 (%)', fontweight='bold')
    ax2.set_title('(b) Mean Average Precision @ IoU=0.5:0.95')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=15, ha='right')
    ax2.set_ylim([0, 45])
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    for i, (bar, val) in enumerate(zip(bars2, map50_95_values)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{val:.2f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    # Plot 3: Precision and Recall
    ax3 = axes[1, 0]
    precision_values = [data['models'][m]['precision'] if data['models'][m]['precision'] else 0 
                       for m in models]
    recall_values = [data['models'][m]['recall'] if data['models'][m]['recall'] else 0 
                    for m in models]
    
    x_pr = np.arange(len(models))
    width_pr = 0.35
    bars3a = ax3.bar(x_pr - width_pr/2, precision_values, width_pr, 
                     label='Precision', color='#3A86FF', edgecolor='black', 
                     linewidth=0.8, alpha=0.85)
    bars3b = ax3.bar(x_pr + width_pr/2, recall_values, width_pr,
                     label='Recall', color='#FF006E', edgecolor='black',
                     linewidth=0.8, alpha=0.85)
    
    ax3.set_ylabel('Percentage (%)', fontweight='bold')
    ax3.set_title('(c) Precision and Recall Comparison')
    ax3.set_xticks(x_pr)
    ax3.set_xticklabels(models, rotation=15, ha='right')
    ax3.set_ylim([0, 70])
    ax3.legend(loc='upper right')
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Plot 4: Training Time
    ax4 = axes[1, 1]
    time_values = [data['models'][m]['training_time'] for m in models]
    bars4 = ax4.bar(x, time_values, width, color=[COLORS[m] for m in models],
                   edgecolor='black', linewidth=0.8, alpha=0.85)
    ax4.set_ylabel('Training Time (hours)', fontweight='bold')
    ax4.set_title('(d) Total Training Time (15 epochs)')
    ax4.set_xticks(x)
    ax4.set_xticklabels(models, rotation=15, ha='right')
    ax4.set_ylim([0, 5])
    ax4.grid(axis='y', alpha=0.3, linestyle='--')
    
    for i, (bar, val) in enumerate(zip(bars4, time_values)):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{val:.2f}h', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('publication_figures/figure1_performance_comparison.png', bbox_inches='tight')
    plt.savefig('publication_figures/vector/figure1_performance_comparison.pdf', bbox_inches='tight')
    plt.savefig('publication_figures/high_res/figure1_performance_comparison.png', 
                dpi=600, bbox_inches='tight')
    print("✓ Figure 1: Performance Comparison saved")
    plt.close()

# ============================================================================
# FIGURE 2: Accuracy vs Efficiency Scatter Plot
# ============================================================================
def figure2_accuracy_efficiency(data):
    """Accuracy vs Training Efficiency scatter plot"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    models = list(data['models'].keys())
    map50_values = [data['models'][m]['mAP50'] for m in models]
    time_values = [data['models'][m]['training_time'] for m in models]
    
    # Calculate efficiency (mAP / hour)
    efficiency = [m / t for m, t in zip(map50_values, time_values)]
    
    # Scatter plot with different markers
    markers = ['o', 's', '^', 'D']
    for i, model in enumerate(models):
        ax.scatter(time_values[i], map50_values[i], 
                  s=300, marker=markers[i], color=COLORS[model],
                  edgecolors='black', linewidth=1.5, alpha=0.85,
                  label=f'{model} ({efficiency[i]:.1f} mAP/h)', zorder=3)
        
        # Add text labels
        ax.annotate(model, (time_values[i], map50_values[i]),
                   xytext=(10, 10), textcoords='offset points',
                   fontsize=9, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                            edgecolor='gray', alpha=0.8))
    
    ax.set_xlabel('Training Time (hours)', fontweight='bold', fontsize=12)
    ax.set_ylabel('mAP@50 (%)', fontweight='bold', fontsize=12)
    ax.set_title('Accuracy vs Training Efficiency Trade-off', fontweight='bold', fontsize=13)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(title='Model (Efficiency)', loc='lower right', framealpha=0.9)
    
    # Add diagonal lines for efficiency
    x_range = np.array([0, 5])
    for eff in [20, 30, 40, 50]:
        y_range = eff * x_range
        ax.plot(x_range, y_range, ':', color='gray', alpha=0.3, linewidth=1)
        ax.text(4.5, eff * 4.5, f'{eff} mAP/h', 
               rotation=35, alpha=0.5, fontsize=7)
    
    ax.set_xlim([0, 5])
    ax.set_ylim([53, 56])
    
    plt.tight_layout()
    plt.savefig('publication_figures/figure2_accuracy_efficiency.png', bbox_inches='tight')
    plt.savefig('publication_figures/vector/figure2_accuracy_efficiency.pdf', bbox_inches='tight')
    plt.savefig('publication_figures/high_res/figure2_accuracy_efficiency.png', 
                dpi=600, bbox_inches='tight')
    print("✓ Figure 2: Accuracy vs Efficiency saved")
    plt.close()

# ============================================================================
# FIGURE 3: Model Complexity Comparison
# ============================================================================
def figure3_model_complexity(data):
    """Model complexity: Parameters vs GFLOPs"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    models = list(data['models'].keys())
    params = [data['models'][m]['params_M'] for m in models]
    gflops = [data['models'][m]['gflops'] for m in models]
    map50_values = [data['models'][m]['mAP50'] for m in models]
    
    x = np.arange(len(models))
    width = 0.6
    
    # Plot 1: Parameters
    bars1 = ax1.bar(x, params, width, color=[COLORS[m] for m in models],
                   edgecolor='black', linewidth=0.8, alpha=0.85)
    ax1.set_ylabel('Parameters (Millions)', fontweight='bold')
    ax1.set_title('(a) Model Size (Parameters)', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15, ha='right')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, val in zip(bars1, params):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{val:.1f}M', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    # Plot 2: GFLOPs
    bars2 = ax2.bar(x, gflops, width, color=[COLORS[m] for m in models],
                   edgecolor='black', linewidth=0.8, alpha=0.85)
    ax2.set_ylabel('GFLOPs', fontweight='bold')
    ax2.set_title('(b) Computational Complexity (GFLOPs)', fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=15, ha='right')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, val in zip(bars2, gflops):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 3,
                f'{val:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('publication_figures/figure3_model_complexity.png', bbox_inches='tight')
    plt.savefig('publication_figures/vector/figure3_model_complexity.pdf', bbox_inches='tight')
    plt.savefig('publication_figures/high_res/figure3_model_complexity.png', 
                dpi=600, bbox_inches='tight')
    print("✓ Figure 3: Model Complexity saved")
    plt.close()

# ============================================================================
# FIGURE 4: Architecture Paradigm Comparison
# ============================================================================
def figure4_architecture_paradigm(data):
    """Compare different architecture paradigms"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    models = list(data['models'].keys())
    architectures = [data['models'][m]['architecture'] for m in models]
    map50_values = [data['models'][m]['mAP50'] for m in models]
    
    # Group by architecture
    arch_groups = {}
    for model, arch, map50 in zip(models, architectures, map50_values):
        if arch not in arch_groups:
            arch_groups[arch] = []
        arch_groups[arch].append((model, map50))
    
    # Create grouped bar chart
    arch_types = list(arch_groups.keys())
    x = np.arange(len(arch_types))
    width = 0.25
    
    max_models = max(len(models) for models in arch_groups.values())
    
    for i in range(max_models):
        values = []
        labels = []
        colors_list = []
        for arch in arch_types:
            if i < len(arch_groups[arch]):
                model, map50 = arch_groups[arch][i]
                values.append(map50)
                labels.append(model)
                colors_list.append(COLORS[model])
            else:
                values.append(0)
                labels.append('')
                colors_list.append('white')
        
        offset = width * (i - max_models/2 + 0.5)
        bars = ax.bar(x + offset, values, width, label=f'Model {i+1}',
                     color=colors_list, edgecolor='black', linewidth=0.8, alpha=0.85)
        
        # Add value labels
        for bar, val, label in zip(bars, values, labels):
            if val > 0:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.3,
                       f'{val:.2f}%\n({label})', ha='center', va='bottom', 
                       fontsize=7, fontweight='bold')
    
    ax.set_ylabel('mAP@50 (%)', fontweight='bold', fontsize=12)
    ax.set_title('Performance by Architecture Paradigm', fontweight='bold', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(arch_types)
    ax.set_ylim([0, 60])
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.axhline(y=55, color='red', linestyle='--', alpha=0.5, linewidth=1.5, 
              label='Convergence Line (55%)')
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig('publication_figures/figure4_architecture_paradigm.png', bbox_inches='tight')
    plt.savefig('publication_figures/vector/figure4_architecture_paradigm.pdf', bbox_inches='tight')
    plt.savefig('publication_figures/high_res/figure4_architecture_paradigm.png', 
                dpi=600, bbox_inches='tight')
    print("✓ Figure 4: Architecture Paradigm Comparison saved")
    plt.close()

# ============================================================================
# FIGURE 5: Radar Chart - Multi-metric Comparison
# ============================================================================
def figure5_radar_chart(data):
    """Radar chart showing all metrics"""
    from math import pi
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # Metrics to compare (normalize to 0-100 scale)
    categories = ['mAP@50', 'mAP@50-95', 'Precision', 'Recall', 
                  'Speed\n(inverse time)', 'Efficiency\n(inverse params)']
    N = len(categories)
    
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]
    
    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    
    # Plot each model
    for model_name in ['YOLOv8n', 'YOLOv13n', 'RT-DETR-L']:
        model = data['models'][model_name]
        values = [
            model['mAP50'] / 60 * 100,  # Normalize to 0-100
            model['mAP50_95'] / 40 * 100,
            model['precision'] / 60 * 100 if model['precision'] else 50,
            model['recall'] / 65 * 100 if model['recall'] else 50,
            (5 - model['training_time']) / 5 * 100,  # Inverse (faster is better)
            (50 - model['params_M']) / 50 * 100  # Inverse (smaller is better)
        ]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=model_name, 
               color=COLORS[model_name], markersize=6)
        ax.fill(angles, values, alpha=0.15, color=COLORS[model_name])
    
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.7)
    
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    plt.title('Multi-Metric Performance Profile', fontweight='bold', 
             fontsize=13, pad=20)
    
    plt.tight_layout()
    plt.savefig('publication_figures/figure5_radar_chart.png', bbox_inches='tight')
    plt.savefig('publication_figures/vector/figure5_radar_chart.pdf', bbox_inches='tight')
    plt.savefig('publication_figures/high_res/figure5_radar_chart.png', 
                dpi=600, bbox_inches='tight')
    print("✓ Figure 5: Radar Chart saved")
    plt.close()

# ============================================================================
# FIGURE 6: Cost-Benefit Analysis
# ============================================================================
def figure6_cost_benefit(data):
    """Cost analysis and ROI"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    models = list(data['models'].keys())
    time_values = [data['models'][m]['training_time'] for m in models]
    map50_values = [data['models'][m]['mAP50'] for m in models]
    
    cost_per_hour = data['hardware']['cost_per_hour']
    costs = [t * cost_per_hour for t in time_values]
    roi = [m / c for m, c in zip(map50_values, costs)]  # mAP per dollar
    
    x = np.arange(len(models))
    width = 0.6
    
    # Plot 1: Training Cost
    bars1 = ax1.bar(x, costs, width, color=[COLORS[m] for m in models],
                   edgecolor='black', linewidth=0.8, alpha=0.85)
    ax1.set_ylabel('Training Cost (USD)', fontweight='bold')
    ax1.set_title('(a) Total Training Cost (A100 @ $1.89/hr)', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15, ha='right')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, val in zip(bars1, costs):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'${val:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    # Plot 2: ROI (mAP per dollar)
    bars2 = ax2.bar(x, roi, width, color=[COLORS[m] for m in models],
                   edgecolor='black', linewidth=0.8, alpha=0.85)
    ax2.set_ylabel('mAP@50 per Dollar', fontweight='bold')
    ax2.set_title('(b) Return on Investment (Accuracy per USD)', fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=15, ha='right')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, val in zip(bars2, roi):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.3,
                f'{val:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('publication_figures/figure6_cost_benefit.png', bbox_inches='tight')
    plt.savefig('publication_figures/vector/figure6_cost_benefit.pdf', bbox_inches='tight')
    plt.savefig('publication_figures/high_res/figure6_cost_benefit.png', 
                dpi=600, bbox_inches='tight')
    print("✓ Figure 6: Cost-Benefit Analysis saved")
    plt.close()

# ============================================================================
# Generate all tables
# ============================================================================
def generate_tables(data):
    """Generate all publication tables in multiple formats"""
    
    # Table 1: Main Results (LaTeX)
    table1_latex = r"""\begin{table}[htbp]
\centering
\caption{Performance Comparison of Object Detection Architectures on PPE Dataset}
\label{tab:main_results}
\begin{tabular}{lcccccc}
\hline
\textbf{Model} & \textbf{Arch.} & \textbf{mAP@50} & \textbf{mAP@50-95} & \textbf{Precision} & \textbf{Recall} & \textbf{Time (h)} \\
\hline
"""
    
    models = data['models']
    for model_name in ['YOLOv8n', 'YOLOv13n', 'RT-DETR-L', 'Faster R-CNN']:
        m = models[model_name]
        arch_short = m['architecture'].split('-')[0]
        prec = f"{m['precision']:.2f}" if m['precision'] else "--"
        rec = f"{m['recall']:.2f}" if m['recall'] else "--"
        
        # Highlight best values
        map50_str = f"\\textbf{{{m['mAP50']:.2f}}}" if m['mAP50'] >= 55.1 else f"{m['mAP50']:.2f}"
        map50_95_str = f"\\textbf{{{m['mAP50_95']:.2f}}}" if m['mAP50_95'] >= 37.0 else f"{m['mAP50_95']:.2f}"
        
        table1_latex += f"{model_name} & {arch_short} & {map50_str} & {map50_95_str} & {prec} & {rec} & {m['training_time']:.2f} \\\\\n"
    
    table1_latex += r"""\hline
\end{tabular}
\end{table}
"""
    
    with open('publication_tables/table1_main_results.tex', 'w') as f:
        f.write(table1_latex)
    
    # Table 2: Model Specifications (LaTeX)
    table2_latex = r"""\begin{table}[htbp]
\centering
\caption{Model Architecture Specifications and Computational Requirements}
\label{tab:model_specs}
\begin{tabular}{lcccc}
\hline
\textbf{Model} & \textbf{Backbone} & \textbf{Parameters (M)} & \textbf{GFLOPs} & \textbf{Batch Size} \\
\hline
"""
    
    for model_name in ['YOLOv8n', 'YOLOv13n', 'RT-DETR-L', 'Faster R-CNN']:
        m = models[model_name]
        batch = 32 if model_name in ['YOLOv8n', 'YOLOv13n'] else 16
        table2_latex += f"{model_name} & {m['backbone']} & {m['params_M']:.1f} & {m['gflops']:.1f} & {batch} \\\\\n"
    
    table2_latex += r"""\hline
\end{tabular}
\end{table}
"""
    
    with open('publication_tables/table2_model_specs.tex', 'w') as f:
        f.write(table2_latex)
    
    # Table 3: Dataset Information (LaTeX)
    ds = data['dataset']
    img_size = ds.get('image_size', 640)
    table3_latex = r"""\begin{table}[htbp]
\centering
\caption{PPE Detection Dataset Characteristics}
\label{tab:dataset}
\begin{tabular}{lr}
\hline
\textbf{Characteristic} & \textbf{Value} \\
\hline
Total Images & """ + f"{ds['total_images']:,}" + r""" \\
Training Set & """ + f"{ds['train_images']:,}" + r""" \\
Validation Set & """ + f"{ds['val_images']:,}" + r""" \\
Test Set & """ + f"{ds['test_images']:,}" + r""" \\
Number of Classes & """ + f"{ds['num_classes']}" + r""" \\
Image Resolution & """ + f"{img_size} × {img_size}" + r""" \\
\hline
\end{tabular}
\end{table}
"""
    
    with open('publication_tables/table3_dataset.tex', 'w') as f:
        f.write(table3_latex)
    
    # CSV versions
    # Table 1 CSV
    df1 = pd.DataFrame({
        'Model': ['YOLOv8n', 'YOLOv13n', 'RT-DETR-L', 'Faster R-CNN'],
        'Architecture': [models[m]['architecture'] for m in ['YOLOv8n', 'YOLOv13n', 'RT-DETR-L', 'Faster R-CNN']],
        'mAP@50 (%)': [models[m]['mAP50'] for m in ['YOLOv8n', 'YOLOv13n', 'RT-DETR-L', 'Faster R-CNN']],
        'mAP@50-95 (%)': [models[m]['mAP50_95'] for m in ['YOLOv8n', 'YOLOv13n', 'RT-DETR-L', 'Faster R-CNN']],
        'Precision (%)': [models[m]['precision'] if models[m]['precision'] else None for m in ['YOLOv8n', 'YOLOv13n', 'RT-DETR-L', 'Faster R-CNN']],
        'Recall (%)': [models[m]['recall'] if models[m]['recall'] else None for m in ['YOLOv8n', 'YOLOv13n', 'RT-DETR-L', 'Faster R-CNN']],
        'Training Time (h)': [models[m]['training_time'] for m in ['YOLOv8n', 'YOLOv13n', 'RT-DETR-L', 'Faster R-CNN']]
    })
    df1.to_csv('publication_tables/table1_main_results.csv', index=False)
    
    # Markdown version
    md_table = df1.to_markdown(index=False)
    with open('publication_tables/table1_main_results.md', 'w') as f:
        f.write("# Table 1: Main Performance Results\n\n")
        f.write(md_table)
    
    print("✓ All tables generated (LaTeX, CSV, Markdown)")

# ============================================================================
# Main execution
# ============================================================================
def main():
    """Generate all publication figures and tables"""
    print("\n" + "="*70)
    print("  PUBLICATION FIGURE AND TABLE GENERATOR")
    print("  PPE Detection Comparative Study")
    print("="*70 + "\n")
    
    # Create output directories
    create_output_dirs()
    print("✓ Output directories created\n")
    
    # Load data
    data = load_data()
    print("✓ Data loaded\n")
    
    # Generate all figures
    print("Generating publication-quality figures...")
    print("-" * 70)
    figure1_performance_comparison(data)
    figure2_accuracy_efficiency(data)
    figure3_model_complexity(data)
    figure4_architecture_paradigm(data)
    figure5_radar_chart(data)
    figure6_cost_benefit(data)
    
    print("\n" + "-" * 70)
    print("Generating publication tables...")
    print("-" * 70)
    generate_tables(data)
    
    print("\n" + "="*70)
    print("  ✅ ALL FIGURES AND TABLES GENERATED SUCCESSFULLY!")
    print("="*70)
    print("\nOutput locations:")
    print("  • Figures (PNG, 300 DPI): publication_figures/")
    print("  • High-res (600 DPI):     publication_figures/high_res/")
    print("  • Vector (PDF):           publication_figures/vector/")
    print("  • Tables:                 publication_tables/")
    print("\nFormats available:")
    print("  • LaTeX (.tex)")
    print("  • CSV (.csv)")
    print("  • Markdown (.md)")
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    main()
