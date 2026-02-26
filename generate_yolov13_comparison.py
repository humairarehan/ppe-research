"""
YOLOv13 vs YOLOv8n Comprehensive Metrics Comparison
===================================================
Analyzes and compares all metrics from YOLOv13 and YOLOv8n training
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

def main():
    print("=" * 70)
    print("YOLOv13 vs YOLOv8n Comprehensive Comparison")
    print("=" * 70)
    print()
    
    # Load YOLOv13 results
    yolov13_csv = "outputs/yolov13_official/train/results.csv"
    yolov13_df = pd.read_csv(yolov13_csv)
    
    # Load YOLOv8n results
    with open("outputs/yolo_ppe/results.json", "r") as f:
        yolov8_data = json.load(f)
    
    # Get final epoch metrics for YOLOv13
    final_epoch = yolov13_df.iloc[-1]
    
    # Extract YOLOv13 metrics
    yolov13_metrics = {
        "Model": "YOLOv13-N",
        "Epochs": 20,
        "Image Size": "512x512",
        "Parameters": "2.47M",
        "GFLOPs": 6.4,
        "Training Time (hours)": final_epoch['time'] / 3600,
        "mAP@0.5": final_epoch['metrics/mAP50(B)'],
        "mAP@0.5:0.95": final_epoch['metrics/mAP50-95(B)'],
        "Precision": final_epoch['metrics/precision(B)'],
        "Recall": final_epoch['metrics/recall(B)'],
        "Box Loss (final)": final_epoch['val/box_loss'],
        "Class Loss (final)": final_epoch['val/cls_loss'],
        "DFL Loss (final)": final_epoch['val/dfl_loss'],
    }
    
    # Extract YOLOv8n metrics
    yolov8_metrics = {
        "Model": "YOLOv8n",
        "Epochs": 50,
        "Image Size": "640x640",
        "Parameters": "3.0M",
        "GFLOPs": 8.7,
        "Training Time (hours)": yolov8_data['training_time_hours'],
        "mAP@0.5": yolov8_data['eval']['mAP50'],
        "mAP@0.5:0.95": yolov8_data['eval']['mAP50-95'],
        "Precision": yolov8_data['eval']['precision'],
        "Recall": yolov8_data['eval']['recall'],
        "FPS": yolov8_data['speed']['fps'],
        "Inference Time (ms)": yolov8_data['speed']['avg_inference_time_ms'],
    }
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame([yolov8_metrics, yolov13_metrics])
    
    # Create output directory
    output_dir = Path("outputs/yolov13_comparison")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save comparison table
    comparison_df.to_csv(output_dir / "comparison_table.csv", index=False)
    
    # Print comparison
    print("\n" + "=" * 70)
    print("COMPREHENSIVE METRICS COMPARISON")
    print("=" * 70)
    print()
    print(comparison_df.to_string(index=False))
    print()
    
    # Detailed analysis
    print("\n" + "=" * 70)
    print("DETAILED ANALYSIS")
    print("=" * 70)
    print()
    
    print("Performance Metrics:")
    print(f"  YOLOv8n mAP@0.5: {yolov8_metrics['mAP@0.5']:.4f} ({yolov8_metrics['mAP@0.5']*100:.2f}%)")
    print(f"  YOLOv13 mAP@0.5: {yolov13_metrics['mAP@0.5']:.4f} ({yolov13_metrics['mAP@0.5']*100:.2f}%)")
    diff_map50 = (yolov8_metrics['mAP@0.5'] - yolov13_metrics['mAP@0.5']) * 100
    print(f"  Difference: {diff_map50:+.2f}% (YOLOv8n {'better' if diff_map50 > 0 else 'worse'})")
    print()
    
    print(f"  YOLOv8n mAP@0.5:0.95: {yolov8_metrics['mAP@0.5:0.95']:.4f} ({yolov8_metrics['mAP@0.5:0.95']*100:.2f}%)")
    print(f"  YOLOv13 mAP@0.5:0.95: {yolov13_metrics['mAP@0.5:0.95']:.4f} ({yolov13_metrics['mAP@0.5:0.95']*100:.2f}%)")
    diff_map5095 = (yolov8_metrics['mAP@0.5:0.95'] - yolov13_metrics['mAP@0.5:0.95']) * 100
    print(f"  Difference: {diff_map5095:+.2f}% (YOLOv8n {'better' if diff_map5095 > 0 else 'worse'})")
    print()
    
    print(f"  YOLOv8n Precision: {yolov8_metrics['Precision']:.4f} ({yolov8_metrics['Precision']*100:.2f}%)")
    print(f"  YOLOv13 Precision: {yolov13_metrics['Precision']:.4f} ({yolov13_metrics['Precision']*100:.2f}%)")
    diff_precision = (yolov8_metrics['Precision'] - yolov13_metrics['Precision']) * 100
    print(f"  Difference: {diff_precision:+.2f}% (YOLOv8n {'better' if diff_precision > 0 else 'worse'})")
    print()
    
    print(f"  YOLOv8n Recall: {yolov8_metrics['Recall']:.4f} ({yolov8_metrics['Recall']*100:.2f}%)")
    print(f"  YOLOv13 Recall: {yolov13_metrics['Recall']:.4f} ({yolov13_metrics['Recall']*100:.2f}%)")
    diff_recall = (yolov8_metrics['Recall'] - yolov13_metrics['Recall']) * 100
    print(f"  Difference: {diff_recall:+.2f}% (YOLOv8n {'better' if diff_recall > 0 else 'worse'})")
    print()
    
    print("Training Efficiency:")
    print(f"  YOLOv8n: {yolov8_metrics['Training Time (hours)']:.2f} hours (50 epochs, 640x640)")
    print(f"  YOLOv13: {yolov13_metrics['Training Time (hours)']:.2f} hours (20 epochs, 512x512)")
    print(f"  YOLOv8n: {yolov8_metrics['Training Time (hours)']/50:.2f} hours/epoch")
    print(f"  YOLOv13: {yolov13_metrics['Training Time (hours)']/20:.2f} hours/epoch")
    print()
    
    print("Model Complexity:")
    print(f"  YOLOv8n: {yolov8_metrics['Parameters']} parameters, {yolov8_metrics['GFLOPs']} GFLOPs")
    print(f"  YOLOv13: {yolov13_metrics['Parameters']} parameters, {yolov13_metrics['GFLOPs']} GFLOPs")
    print(f"  YOLOv13 has {((2.47-3.0)/3.0)*100:.1f}% fewer parameters")
    print()
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('YOLOv8n vs YOLOv13-N Comprehensive Comparison', fontsize=16, fontweight='bold')
    
    # 1. mAP Comparison
    ax = axes[0, 0]
    models = ['YOLOv8n\n(640x640, 50 epochs)', 'YOLOv13-N\n(512x512, 20 epochs)']
    map50_values = [yolov8_metrics['mAP@0.5']*100, yolov13_metrics['mAP@0.5']*100]
    map5095_values = [yolov8_metrics['mAP@0.5:0.95']*100, yolov13_metrics['mAP@0.5:0.95']*100]
    
    x = np.arange(len(models))
    width = 0.35
    bars1 = ax.bar(x - width/2, map50_values, width, label='mAP@0.5', color='#2ecc71')
    bars2 = ax.bar(x + width/2, map5095_values, width, label='mAP@0.5:0.95', color='#3498db')
    
    ax.set_ylabel('mAP (%)', fontweight='bold')
    ax.set_title('Mean Average Precision (mAP)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}%', ha='center', va='bottom', fontsize=9)
    
    # 2. Precision & Recall
    ax = axes[0, 1]
    precision_values = [yolov8_metrics['Precision']*100, yolov13_metrics['Precision']*100]
    recall_values = [yolov8_metrics['Recall']*100, yolov13_metrics['Recall']*100]
    
    bars1 = ax.bar(x - width/2, precision_values, width, label='Precision', color='#e74c3c')
    bars2 = ax.bar(x + width/2, recall_values, width, label='Recall', color='#f39c12')
    
    ax.set_ylabel('Score (%)', fontweight='bold')
    ax.set_title('Precision & Recall', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}%', ha='center', va='bottom', fontsize=9)
    
    # 3. Training Time
    ax = axes[0, 2]
    training_times = [yolov8_metrics['Training Time (hours)'], yolov13_metrics['Training Time (hours)']]
    colors = ['#9b59b6', '#1abc9c']
    bars = ax.bar(models, training_times, color=colors)
    ax.set_ylabel('Hours', fontweight='bold')
    ax.set_title('Training Time', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.1f}h', ha='center', va='bottom', fontsize=9)
    
    # 4. Model Size (Parameters)
    ax = axes[1, 0]
    params = [3.0, 2.47]
    gflops = [8.7, 6.4]
    
    bars1 = ax.bar(x - width/2, params, width, label='Parameters (M)', color='#34495e')
    bars2 = ax.bar(x + width/2, gflops, width, label='GFLOPs', color='#95a5a6')
    
    ax.set_ylabel('Value', fontweight='bold')
    ax.set_title('Model Complexity', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom', fontsize=9)
    
    # 5. YOLOv13 Training Progress
    ax = axes[1, 1]
    ax.plot(yolov13_df['epoch'], yolov13_df['metrics/mAP50(B)'], label='mAP@0.5', marker='o', linewidth=2)
    ax.plot(yolov13_df['epoch'], yolov13_df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95', marker='s', linewidth=2)
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('mAP', fontweight='bold')
    ax.set_title('YOLOv13 Training Progress', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. Loss Comparison
    ax = axes[1, 2]
    yolov13_total_loss = final_epoch['val/box_loss'] + final_epoch['val/cls_loss'] + final_epoch['val/dfl_loss']
    
    losses_v13 = [final_epoch['val/box_loss'], final_epoch['val/cls_loss'], final_epoch['val/dfl_loss']]
    loss_types = ['Box Loss', 'Class Loss', 'DFL Loss']
    
    bars = ax.bar(loss_types, losses_v13, color=['#e74c3c', '#3498db', '#f39c12'])
    ax.set_ylabel('Loss Value', fontweight='bold')
    ax.set_title('YOLOv13 Final Validation Losses', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'yolov13_vs_yolov8_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved comparison chart: {output_dir / 'yolov13_vs_yolov8_comparison.png'}")
    
    # Generate markdown report
    report = f"""# YOLOv13 vs YOLOv8n Comprehensive Comparison Report

## Dataset
- **Name**: PPE Safety Equipment (Reached PPE Data set)
- **Training Images**: 46,388
- **Validation Images**: 18,479
- **Test Images**: 13,617
- **Total Images**: 78,484
- **Number of Classes**: 43

## Models Compared

### YOLOv8n
- **Configuration**: 640x640 images, 50 epochs
- **Parameters**: 3.0M
- **Computational Cost**: 8.7 GFLOPs
- **Training Time**: {yolov8_metrics['Training Time (hours)']:.2f} hours ({yolov8_metrics['Training Time (hours)']/50:.2f} hours/epoch)

### YOLOv13-N (Official iMoonLab Implementation)
- **Configuration**: 512x512 images, 20 epochs
- **Parameters**: 2.47M (-17.7% vs YOLOv8n)
- **Computational Cost**: 6.4 GFLOPs (-26.4% vs YOLOv8n)
- **Training Time**: {yolov13_metrics['Training Time (hours)']:.2f} hours ({yolov13_metrics['Training Time (hours)']/20:.2f} hours/epoch)
- **Architecture**: HyperACE, FullPAD, DS-based blocks

## Performance Metrics

### Mean Average Precision (mAP)

| Metric | YOLOv8n | YOLOv13-N | Difference |
|--------|---------|-----------|------------|
| **mAP@0.5** | {yolov8_metrics['mAP@0.5']*100:.2f}% | {yolov13_metrics['mAP@0.5']*100:.2f}% | {diff_map50:+.2f}% |
| **mAP@0.5:0.95** | {yolov8_metrics['mAP@0.5:0.95']*100:.2f}% | {yolov13_metrics['mAP@0.5:0.95']*100:.2f}% | {diff_map5095:+.2f}% |

### Detection Metrics

| Metric | YOLOv8n | YOLOv13-N | Difference |
|--------|---------|-----------|------------|
| **Precision** | {yolov8_metrics['Precision']*100:.2f}% | {yolov13_metrics['Precision']*100:.2f}% | {diff_precision:+.2f}% |
| **Recall** | {yolov8_metrics['Recall']*100:.2f}% | {yolov13_metrics['Recall']*100:.2f}% | {diff_recall:+.2f}% |

### Speed (YOLOv8n only - YOLOv13 not benchmarked)
- **FPS**: {yolov8_metrics['FPS']:.2f}
- **Inference Time**: {yolov8_metrics['Inference Time (ms)']:.2f} ms

## Key Findings

### Winner: {"YOLOv8n" if yolov8_metrics['mAP@0.5'] > yolov13_metrics['mAP@0.5'] else "YOLOv13-N"}

**Performance:**
- YOLOv8n achieved **{diff_map50:+.2f}%** {"higher" if diff_map50 > 0 else "lower"} mAP@0.5 than YOLOv13-N
- YOLOv8n achieved **{diff_map5095:+.2f}%** {"higher" if diff_map5095 > 0 else "lower"} mAP@0.5:0.95 than YOLOv13-N

**Important Considerations:**
1. **Training Configuration Differences:**
   - YOLOv8n: 640x640 images, 50 epochs = {yolov8_metrics['Training Time (hours)']:.1f} hours
   - YOLOv13: 512x512 images, 20 epochs = {yolov13_metrics['Training Time (hours)']:.1f} hours
   - Smaller image size and fewer epochs may have limited YOLOv13's performance

2. **Model Efficiency:**
   - YOLOv13 has 17.7% fewer parameters
   - YOLOv13 has 26.4% lower computational cost (GFLOPs)
   - YOLOv13 uses advanced HyperACE and FullPAD architecture

3. **Training Time:**
   - YOLOv13 trained **{((yolov8_metrics['Training Time (hours)'] - yolov13_metrics['Training Time (hours)'])/yolov8_metrics['Training Time (hours)']*100):.1f}%** faster
   - Faster training makes YOLOv13 more practical for experimentation

## Conclusion

YOLOv8n demonstrated superior detection performance with higher mAP scores across all metrics, likely due to:
- Higher resolution training (640x640 vs 512x512)
- More training epochs (50 vs 20)
- Mature, well-optimized architecture

However, YOLOv13-N shows promise with:
- More efficient architecture (fewer parameters and FLOPs)
- Advanced features (HyperACE, FullPAD)
- Significantly faster training time

**Recommendation**: For this PPE detection task, YOLOv8n is the better choice given current results. YOLOv13 might perform better with:
- Full 640x640 resolution training
- Extended training (40-50 epochs)
- Fine-tuning of HyperACE hyperparameters

## Files Generated
- Comparison table: `outputs/yolov13_comparison/comparison_table.csv`
- Visualization: `outputs/yolov13_comparison/yolov13_vs_yolov8_comparison.png`
- This report: `outputs/yolov13_comparison/comparison_report.md`
"""
    
    with open(output_dir / 'comparison_report.md', 'w') as f:
        f.write(report)
    
    print(f"✓ Saved markdown report: {output_dir / 'comparison_report.md'}")
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print()
    print(f"Winner: {'YOLOv8n' if yolov8_metrics['mAP@0.5'] > yolov13_metrics['mAP@0.5'] else 'YOLOv13-N'}")
    print(f"  - YOLOv8n mAP@0.5: {yolov8_metrics['mAP@0.5']*100:.2f}%")
    print(f"  - YOLOv13 mAP@0.5: {yolov13_metrics['mAP@0.5']*100:.2f}%")
    print(f"  - Difference: {diff_map50:+.2f}%")
    print()
    print("All comparison files saved to: outputs/yolov13_comparison/")
    print()

if __name__ == '__main__':
    main()
