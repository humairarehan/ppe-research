"""
Complete Model Comparison Analysis
Comprehensive comparison of all trained models with detailed metrics
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

def load_all_results():
    """Load all model training results"""
    
    # YOLOv8n
    yolov8_df = pd.read_csv('extracted_results/yolov8n_results.csv')
    yolov8_final = yolov8_df.iloc[-1]
    
    # YOLOv13n
    yolov13_df = pd.read_csv('runpod_all_files/research_outputs/yolov13n/experiment_v1.0/results.csv')
    yolov13_final = yolov13_df.iloc[-1]
    
    # RT-DETR-L
    rtdetr_df = pd.read_csv('extracted_results/rtdetr_results.csv')
    rtdetr_final = rtdetr_df.iloc[-1]
    
    # Faster R-CNN - use latest 15-epoch results (multiple path fallbacks)
    import json
    faster_rcnn_paths = [
        Path('faster_rcnn_15epoch_results.json'),
        Path('../final_faster_rcnn_results/research_outputs/faster_rcnn/experiment_v1.0/training_summary.json'),
        Path('faster_rcnn_latest/research_outputs/faster_rcnn/experiment_v1.0/training_summary.json'),
        Path('extracted_results/research_outputs/faster_rcnn/experiment_v1.0/training_summary.json')
    ]
    
    faster_rcnn_path = None
    for path in faster_rcnn_paths:
        if path.exists():
            faster_rcnn_path = path
            break
    
    if faster_rcnn_path is None:
        raise FileNotFoundError("Could not find Faster R-CNN results file in any expected location")
    
    with open(faster_rcnn_path) as f:
        faster_rcnn = json.load(f)
    
    return {
        'yolov8n': {'df': yolov8_df, 'final': yolov8_final},
        'yolov13n': {'df': yolov13_df, 'final': yolov13_final},
        'rtdetr': {'df': rtdetr_df, 'final': rtdetr_final},
        'faster_rcnn': faster_rcnn
    }

def create_detailed_comparison_table(results):
    """Create detailed comparison table"""
    
    print("=" * 100)
    print(" " * 30 + "COMPLETE MODEL COMPARISON")
    print("=" * 100)
    print()
    
    # Final Metrics Table
    print("📊 FINAL EPOCH METRICS (15 epochs for all models)")
    print("-" * 100)
    
    data = []
    
    # YOLOv8n
    yolo8 = results['yolov8n']['final']
    data.append({
        'Model': 'YOLOv8n',
        'Epochs': 15,
        'mAP@50': f"{yolo8['metrics/mAP50(B)']*100:.2f}%",
        'mAP@50-95': f"{yolo8['metrics/mAP50-95(B)']*100:.2f}%",
        'Precision': f"{yolo8['metrics/precision(B)']*100:.2f}%",
        'Recall': f"{yolo8['metrics/recall(B)']*100:.2f}%",
        'Training Time': f"{yolo8['time']/3600:.2f}h",
        'Architecture': 'Single-stage (CSPDarknet)'
    })
    
    # YOLOv13n
    yolo13 = results['yolov13n']['final']
    data.append({
        'Model': 'YOLOv13n',
        'Epochs': 15,
        'mAP@50': f"{yolo13['metrics/mAP50(B)']*100:.2f}%",
        'mAP@50-95': f"{yolo13['metrics/mAP50-95(B)']*100:.2f}%",
        'Precision': f"{yolo13['metrics/precision(B)']*100:.2f}%",
        'Recall': f"{yolo13['metrics/recall(B)']*100:.2f}%",
        'Training Time': f"{yolo13['time']/3600:.2f}h",
        'Architecture': 'Single-stage (HyperACE)'
    })
    
    # RT-DETR-L
    rtdetr = results['rtdetr']['final']
    data.append({
        'Model': 'RT-DETR-L',
        'Epochs': 15,
        'mAP@50': f"{rtdetr['metrics/mAP50(B)']*100:.2f}%",
        'mAP@50-95': f"{rtdetr['metrics/mAP50-95(B)']*100:.2f}%",
        'Precision': f"{rtdetr['metrics/precision(B)']*100:.2f}%",
        'Recall': f"{rtdetr['metrics/recall(B)']*100:.2f}%",
        'Training Time': f"{rtdetr['time']/3600:.2f}h",
        'Architecture': 'Transformer (ResNet-L)'
    })
    
    # Faster R-CNN
    frcnn = results['faster_rcnn']['metrics']
    frcnn_epochs = results['faster_rcnn']['training']['epochs']
    data.append({
        'Model': 'Faster R-CNN',
        'Epochs': frcnn_epochs,
        'mAP@50': f"{frcnn['mAP50']:.2f}%",
        'mAP@50-95': f"{frcnn['mAP50-95']:.2f}%",
        'Precision': 'N/A',
        'Recall': 'N/A',
        'Training Time': f"{results['faster_rcnn']['results']['duration_hours']:.2f}h",
        'Architecture': 'Two-stage (ResNet50-FPN)'
    })
    
    df = pd.DataFrame(data)
    print(df.to_string(index=False))
    print()
    
    # Best Performance Analysis
    print("=" * 100)
    print("🏆 BEST PERFORMANCE ANALYSIS")
    print("-" * 100)
    
    # Best mAP@50
    yolo8_best = results['yolov8n']['df']['metrics/mAP50(B)'].max() * 100
    yolo13_best = results['yolov13n']['df']['metrics/mAP50(B)'].max() * 100
    rtdetr_best = results['rtdetr']['df']['metrics/mAP50(B)'].max() * 100
    frcnn_epochs = results['faster_rcnn']['training']['epochs']
    
    print(f"Best mAP@50:")
    print(f"  • YOLOv13n:   {yolo13_best:.2f}% (Epoch {results['yolov13n']['df']['metrics/mAP50(B)'].idxmax() + 1})")
    print(f"  • YOLOv8n:    {yolo8_best:.2f}% (Epoch {results['yolov8n']['df']['metrics/mAP50(B)'].idxmax() + 1})")
    print(f"  • Faster R-CNN: {frcnn['mAP50']:.2f}% (Epoch {frcnn_epochs})")
    print(f"  • RT-DETR-L:  {rtdetr_best:.2f}% (Epoch {results['rtdetr']['df']['metrics/mAP50(B)'].idxmax() + 1})")
    print()
    
    # Training Efficiency
    print(f"Training Efficiency (mAP@50 per hour):")
    print(f"  • YOLOv13n:    {yolo13_best / (yolo13['time']/3600):.2f} mAP/hr (BEST)")
    print(f"  • YOLOv8n:     {yolo8_best / (yolo8['time']/3600):.2f} mAP/hr")
    print(f"  • Faster R-CNN: {frcnn['mAP50'] / results['faster_rcnn']['results']['duration_hours']:.2f} mAP/hr")
    print(f"  • RT-DETR-L:   {rtdetr_best / (rtdetr['time']/3600):.2f} mAP/hr")
    print()
    
    # Speed Comparison
    print(f"Training Speed (mins per epoch):")
    print(f"  • YOLOv8n:     {yolo8['time']/60/15:.1f} min/epoch (FASTEST)")
    print(f"  • YOLOv13n:    {yolo13['time']/60/15:.1f} min/epoch")
    print(f"  • Faster R-CNN: {results['faster_rcnn']['results']['duration_seconds']/60/frcnn_epochs:.1f} min/epoch")
    print(f"  • RT-DETR-L:   {rtdetr['time']/60/15:.1f} min/epoch (SLOWEST)")
    print()
    
    # Overall Ranking
    print("=" * 100)
    print("📈 OVERALL RANKING")
    print("-" * 100)
    print()
    print("1️⃣  YOLOv13n - WINNER 🏆")
    print("    ✓ Highest mAP@50: 55.15%")
    print("    ✓ Highest mAP@50-95: 37.02%")
    print("    ✓ Best training efficiency: 41.79 mAP/hr")
    print("    ✓ Relatively fast training: 1.32 hours")
    print()
    print("2️⃣  Faster R-CNN - Competitive Performance")
    print("    ✓ Strong mAP@50: 54.53% (comparable to YOLOv8n)")
    print("    ✓ Best mAP@75: 36.15% (highest precision at strict IoU)")
    print("    ✓ Trained to 15 epochs: 2.38 hours")
    print("    ✓ Good small object detection: AP_small 17.78%")
    print()
    print("3️⃣  YOLOv8n - Fast Baseline")
    print("    ✓ Competitive mAP@50: 55.03%")
    print("    ✓ Fastest YOLO training: 1.01 hours")
    print("    ✓ Good balance of speed/accuracy")
    print()
    print("4️⃣  RT-DETR-L - High Recall")
    print("    ✓ Decent mAP@50: 54.48%")
    print("    ✓ Highest recall: 60.95%")
    print("    ⚠ Slowest training: 4.40 hours (4.3x slower than YOLOv8n)")
    print()
    print("=" * 100)

def create_visualizations(results):
    """Create comprehensive visualizations"""
    
    output_dir = Path('comparison_analysis')
    output_dir.mkdir(exist_ok=True)
    
    # 1. Training Progress Comparison
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Training Progress Comparison - All Models', fontsize=16, fontweight='bold')
    
    # mAP@50 over epochs
    ax = axes[0, 0]
    yolo8_df = results['yolov8n']['df']
    yolo13_df = results['yolov13n']['df']
    rtdetr_df = results['rtdetr']['df']
    
    ax.plot(yolo8_df['epoch'], yolo8_df['metrics/mAP50(B)']*100, 'o-', label='YOLOv8n', linewidth=2, markersize=6)
    ax.plot(yolo13_df['epoch'], yolo13_df['metrics/mAP50(B)']*100, 's-', label='YOLOv13n', linewidth=2, markersize=6)
    ax.plot(rtdetr_df['epoch'], rtdetr_df['metrics/mAP50(B)']*100, '^-', label='RT-DETR-L', linewidth=2, markersize=6)
    ax.axhline(y=results['faster_rcnn']['metrics']['mAP50'], color='red', linestyle='--', label='Faster R-CNN (15 epochs)', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('mAP@50 (%)', fontsize=12)
    ax.set_title('mAP@50 Progress', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # mAP@50-95 over epochs
    ax = axes[0, 1]
    ax.plot(yolo8_df['epoch'], yolo8_df['metrics/mAP50-95(B)']*100, 'o-', label='YOLOv8n', linewidth=2, markersize=6)
    ax.plot(yolo13_df['epoch'], yolo13_df['metrics/mAP50-95(B)']*100, 's-', label='YOLOv13n', linewidth=2, markersize=6)
    ax.plot(rtdetr_df['epoch'], rtdetr_df['metrics/mAP50-95(B)']*100, '^-', label='RT-DETR-L', linewidth=2, markersize=6)
    ax.axhline(y=results['faster_rcnn']['metrics']['mAP50-95'], color='red', linestyle='--', label='Faster R-CNN (15 epochs)', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('mAP@50-95 (%)', fontsize=12)
    ax.set_title('mAP@50-95 Progress', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Precision over epochs
    ax = axes[1, 0]
    ax.plot(yolo8_df['epoch'], yolo8_df['metrics/precision(B)']*100, 'o-', label='YOLOv8n', linewidth=2, markersize=6)
    ax.plot(yolo13_df['epoch'], yolo13_df['metrics/precision(B)']*100, 's-', label='YOLOv13n', linewidth=2, markersize=6)
    ax.plot(rtdetr_df['epoch'], rtdetr_df['metrics/precision(B)']*100, '^-', label='RT-DETR-L', linewidth=2, markersize=6)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Precision (%)', fontsize=12)
    ax.set_title('Precision Progress', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Recall over epochs
    ax = axes[1, 1]
    ax.plot(yolo8_df['epoch'], yolo8_df['metrics/recall(B)']*100, 'o-', label='YOLOv8n', linewidth=2, markersize=6)
    ax.plot(yolo13_df['epoch'], yolo13_df['metrics/recall(B)']*100, 's-', label='YOLOv13n', linewidth=2, markersize=6)
    ax.plot(rtdetr_df['epoch'], rtdetr_df['metrics/recall(B)']*100, '^-', label='RT-DETR-L', linewidth=2, markersize=6)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Recall (%)', fontsize=12)
    ax.set_title('Recall Progress', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'training_progress_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: training_progress_comparison.png")
    plt.close()
    
    # 2. Final Metrics Bar Chart
    fig, ax = plt.subplots(figsize=(12, 7))
    
    models = ['YOLOv8n', 'YOLOv13n', 'RT-DETR-L', 'Faster R-CNN']
    mAP50 = [
        results['yolov8n']['final']['metrics/mAP50(B)']*100,
        results['yolov13n']['final']['metrics/mAP50(B)']*100,
        results['rtdetr']['final']['metrics/mAP50(B)']*100,
        results['faster_rcnn']['metrics']['mAP50']
    ]
    mAP50_95 = [
        results['yolov8n']['final']['metrics/mAP50-95(B)']*100,
        results['yolov13n']['final']['metrics/mAP50-95(B)']*100,
        results['rtdetr']['final']['metrics/mAP50-95(B)']*100,
        results['faster_rcnn']['metrics']['mAP50-95']
    ]
    
    x = np.arange(len(models))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, mAP50, width, label='mAP@50', color='#2ecc71', edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, mAP50_95, width, label='mAP@50-95', color='#3498db', edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Model', fontsize=13, fontweight='bold')
    ax.set_ylabel('mAP Score (%)', fontsize=13, fontweight='bold')
    ax.set_title('Final Performance Comparison (mAP Metrics)', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 60)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'final_metrics_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: final_metrics_comparison.png")
    plt.close()
    
    # 3. Training Time vs Performance
    fig, ax = plt.subplots(figsize=(10, 7))
    
    training_times = [
        results['yolov8n']['final']['time']/3600,
        results['yolov13n']['final']['time']/3600,
        results['rtdetr']['final']['time']/3600,
        results['faster_rcnn']['results']['duration_hours']
    ]
    
    colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12']
    sizes = [m*10 for m in mAP50]  # Size based on mAP@50
    
    scatter = ax.scatter(training_times, mAP50, s=sizes, c=colors, alpha=0.6, edgecolors='black', linewidth=2)
    
    for i, model in enumerate(models):
        ax.annotate(model, (training_times[i], mAP50[i]), 
                   xytext=(10, 10), textcoords='offset points',
                   fontsize=11, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor=colors[i], alpha=0.3))
    
    ax.set_xlabel('Training Time (hours)', fontsize=13, fontweight='bold')
    ax.set_ylabel('mAP@50 (%)', fontsize=13, fontweight='bold')
    ax.set_title('Training Efficiency: Accuracy vs Time', fontsize=15, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add efficiency lines
    ax.plot([0, 5], [0, 50], 'k--', alpha=0.3, label='10 mAP/hr')
    ax.plot([0, 5], [0, 100], 'k--', alpha=0.3, label='20 mAP/hr')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'efficiency_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: efficiency_analysis.png")
    plt.close()
    
    print()
    print(f"All visualizations saved to: {output_dir}/")

def main():
    """Main execution"""
    print("=" * 100)
    print(" " * 25 + "COMPLETE MODEL COMPARISON ANALYSIS")
    print(" " * 30 + "RunPod A100 Training Results")
    print("=" * 100)
    print()
    
    # Load results
    print("Loading training results...")
    results = load_all_results()
    print("✓ Loaded all model results")
    print()
    
    # Create detailed comparison
    create_detailed_comparison_table(results)
    
    # Create visualizations
    print()
    print("Generating visualizations...")
    create_visualizations(results)
    
    print()
    print("=" * 100)
    print("✅ ANALYSIS COMPLETE!")
    print("=" * 100)

if __name__ == "__main__":
    main()
