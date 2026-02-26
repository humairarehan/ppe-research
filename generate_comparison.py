"""
Generate comprehensive comparison report for object detection models
Compares YOLOv8, RT-DETR, and other models trained on PPE dataset
"""
import os
import json
from datetime import datetime

def load_results(output_dir):
    """Load results from model output directory"""
    results_file = os.path.join(output_dir, 'results.json')
    if os.path.exists(results_file):
        with open(results_file, 'r') as f:
            return json.load(f)
    return None

def create_comparison_report():
    # Import here to avoid multiprocessing issues on Windows
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    print("="*70)
    print("Object Detection Models Comparison Report")
    print("="*70)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70 + "\n")
    
    # Model directories
    model_outputs = {
        'YOLOv8n': './outputs/yolo_ppe',
        'RT-DETR-l': './outputs/rtdetr_ppe',
        'Faster R-CNN': './outputs/faster_rcnn_ppe'
    }
    
    # Load all results
    all_results = {}
    for model_name, output_dir in model_outputs.items():
        results = load_results(output_dir)
        if results:
            all_results[model_name] = results
            print(f"✓ Loaded results for {model_name}")
        else:
            print(f"⚠ No results found for {model_name}")
    
    if not all_results:
        print("\n❌ No model results found. Train models first!")
        return
    
    print(f"\n✓ Found results for {len(all_results)} model(s)")
    print("="*70 + "\n")
    
    # Create comparison DataFrame
    comparison_data = []
    for model_name, results in all_results.items():
        if 'eval' in results and 'speed' in results:
            row = {
                'Model': model_name,
                'mAP@0.5': results['eval'].get('mAP50', 0) * 100,
                'mAP@0.5:0.95': results['eval'].get('mAP50-95', 0) * 100,
                'Precision': results['eval'].get('precision', 0) * 100,
                'Recall': results['eval'].get('recall', 0) * 100,
                'FPS': results['speed'].get('fps', 0),
                'Inference (ms)': results['speed'].get('avg_inference_time_ms', 0),
                'Training Time (h)': results.get('training_time_hours', 0)
            }
            comparison_data.append(row)
    
    if not comparison_data:
        print("❌ No valid comparison data available")
        return
    
    df = pd.DataFrame(comparison_data)
    
    # Print text report
    print("PERFORMANCE METRICS COMPARISON")
    print("="*70)
    print(df.to_string(index=False))
    print("\n" + "="*70 + "\n")
    
    # Generate visualizations
    output_dir = './outputs/comparison'
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (14, 10)
    
    # Create subplot figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Object Detection Models Comparison - PPE Safety Equipment Dataset', 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: mAP@0.5
    ax1 = axes[0, 0]
    df.plot(x='Model', y='mAP@0.5', kind='bar', ax=ax1, color='skyblue', legend=False)
    ax1.set_title('mAP@0.5 (%)', fontweight='bold')
    ax1.set_ylabel('mAP@0.5 (%)')
    ax1.set_xlabel('')
    ax1.tick_params(axis='x', rotation=45)
    
    # Plot 2: mAP@0.5:0.95
    ax2 = axes[0, 1]
    df.plot(x='Model', y='mAP@0.5:0.95', kind='bar', ax=ax2, color='lightcoral', legend=False)
    ax2.set_title('mAP@0.5:0.95 (%)', fontweight='bold')
    ax2.set_ylabel('mAP@0.5:0.95 (%)')
    ax2.set_xlabel('')
    ax2.tick_params(axis='x', rotation=45)
    
    # Plot 3: Precision vs Recall
    ax3 = axes[0, 2]
    x_pos = range(len(df))
    width = 0.35
    ax3.bar([p - width/2 for p in x_pos], df['Precision'], width, label='Precision', color='green', alpha=0.7)
    ax3.bar([p + width/2 for p in x_pos], df['Recall'], width, label='Recall', color='orange', alpha=0.7)
    ax3.set_title('Precision vs Recall (%)', fontweight='bold')
    ax3.set_ylabel('Percentage (%)')
    ax3.set_xlabel('')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(df['Model'], rotation=45)
    ax3.legend()
    
    # Plot 4: FPS (Speed)
    ax4 = axes[1, 0]
    df.plot(x='Model', y='FPS', kind='bar', ax=ax4, color='gold', legend=False)
    ax4.set_title('Inference Speed (FPS)', fontweight='bold')
    ax4.set_ylabel('Frames Per Second')
    ax4.set_xlabel('')
    ax4.tick_params(axis='x', rotation=45)
    
    # Plot 5: Inference Time
    ax5 = axes[1, 1]
    df.plot(x='Model', y='Inference (ms)', kind='bar', ax=ax5, color='mediumpurple', legend=False)
    ax5.set_title('Inference Time (ms/image)', fontweight='bold')
    ax5.set_ylabel('Milliseconds')
    ax5.set_xlabel('')
    ax5.tick_params(axis='x', rotation=45)
    
    # Plot 6: Training Time
    ax6 = axes[1, 2]
    df.plot(x='Model', y='Training Time (h)', kind='bar', ax=ax6, color='salmon', legend=False)
    ax6.set_title('Training Time (hours)', fontweight='bold')
    ax6.set_ylabel('Hours')
    ax6.set_xlabel('')
    ax6.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Save figure
    comparison_plot_path = os.path.join(output_dir, 'comparison_charts.png')
    plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved comparison charts to: {comparison_plot_path}")
    
    # Create detailed radar chart for first model vs others
    if len(df) >= 2:
        fig2, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        categories = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall', 'FPS']
        N = len(categories)
        
        angles = [n / float(N) * 2 * 3.14159 for n in range(N)]
        angles += angles[:1]
        
        ax.set_theta_offset(3.14159 / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        
        for idx, row in df.iterrows():
            # Normalize values for radar chart (0-100 scale)
            values = [
                row['mAP@0.5'],
                row['mAP@0.5:0.95'],
                row['Precision'],
                row['Recall'],
                min(row['FPS'] / 30 * 100, 100)  # Normalize FPS to 100 scale
            ]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=row['Model'])
            ax.fill(angles, values, alpha=0.15)
        
        ax.set_ylim(0, 100)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.set_title('Model Performance Radar Chart', fontweight='bold', pad=20)
        ax.grid(True)
        
        radar_plot_path = os.path.join(output_dir, 'radar_chart.png')
        plt.savefig(radar_plot_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved radar chart to: {radar_plot_path}")
    
    # Save comparison data to CSV
    csv_path = os.path.join(output_dir, 'comparison_table.csv')
    df.to_csv(csv_path, index=False)
    print(f"✓ Saved comparison table to: {csv_path}")
    
    # Generate markdown report
    md_report = generate_markdown_report(df, all_results)
    md_path = os.path.join(output_dir, 'COMPARISON_REPORT.md')
    with open(md_path, 'w') as f:
        f.write(md_report)
    print(f"✓ Saved markdown report to: {md_path}")
    
    print("\n" + "="*70)
    print("REPORT GENERATION COMPLETE")
    print("="*70)
    print(f"\nAll reports saved to: {os.path.abspath(output_dir)}")
    print("\nFiles generated:")
    print(f"  - comparison_charts.png")
    print(f"  - radar_chart.png")
    print(f"  - comparison_table.csv")
    print(f"  - COMPARISON_REPORT.md")
    print("="*70)

def generate_markdown_report(df, all_results):
    """Generate markdown formatted report"""
    report = f"""# Object Detection Models Comparison Report

**Dataset:** PPE Safety Equipment (Reached PPE Data set)  
**Total Images:** 78,484 (46,388 train / 18,479 valid / 13,617 test)  
**Classes:** 43 PPE categories  
**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Performance Metrics Comparison

| Model | mAP@0.5 (%) | mAP@0.5:0.95 (%) | Precision (%) | Recall (%) | FPS | Inference (ms) | Training Time (h) |
|-------|-------------|------------------|---------------|------------|-----|----------------|-------------------|
"""
    
    for _, row in df.iterrows():
        report += f"| {row['Model']} | {row['mAP@0.5']:.2f} | {row['mAP@0.5:0.95']:.2f} | {row['Precision']:.2f} | {row['Recall']:.2f} | {row['FPS']:.2f} | {row['Inference (ms)']:.2f} | {row['Training Time (h)']:.2f} |\n"
    
    report += "\n---\n\n## Key Findings\n\n"
    
    # Best model for accuracy
    best_map = df.loc[df['mAP@0.5:0.95'].idxmax()]
    report += f"### Best Accuracy\n**{best_map['Model']}** - {best_map['mAP@0.5:0.95']:.2f}% mAP@0.5:0.95\n\n"
    
    # Best model for speed
    best_speed = df.loc[df['FPS'].idxmax()]
    report += f"### Fastest Inference\n**{best_speed['Model']}** - {best_speed['FPS']:.2f} FPS ({best_speed['Inference (ms)']:.2f} ms/image)\n\n"
    
    # Best balance
    df['score'] = (df['mAP@0.5:0.95'] / 100) * 0.6 + (df['FPS'] / df['FPS'].max()) * 0.4
    best_balance = df.loc[df['score'].idxmax()]
    report += f"### Best Balance (Accuracy + Speed)\n**{best_balance['Model']}** - Balanced performance for production use\n\n"
    
    report += "---\n\n## Detailed Analysis\n\n"
    
    for model_name, results in all_results.items():
        report += f"### {model_name}\n\n"
        if 'eval' in results:
            report += f"**Performance:**\n"
            report += f"- mAP@0.5: {results['eval'].get('mAP50', 0)*100:.2f}%\n"
            report += f"- mAP@0.5:0.95: {results['eval'].get('mAP50-95', 0)*100:.2f}%\n"
            report += f"- Precision: {results['eval'].get('precision', 0)*100:.2f}%\n"
            report += f"- Recall: {results['eval'].get('recall', 0)*100:.2f}%\n\n"
        
        if 'speed' in results:
            report += f"**Speed:**\n"
            report += f"- FPS: {results['speed'].get('fps', 0):.2f}\n"
            report += f"- Inference Time: {results['speed'].get('avg_inference_time_ms', 0):.2f} ms/image\n\n"
        
        if 'training_time_hours' in results:
            report += f"**Training:**\n"
            report += f"- Total Time: {results['training_time_hours']:.2f} hours\n\n"
    
    report += "---\n\n## Recommendations\n\n"
    report += "1. **For Production Deployment:** Choose model with best balance of accuracy and speed\n"
    report += "2. **For High Accuracy Needs:** Use model with highest mAP@0.5:0.95\n"
    report += "3. **For Real-time Applications:** Use model with highest FPS\n"
    report += "4. **For Edge Devices:** Consider model size and inference speed\n\n"
    
    return report

if __name__ == '__main__':
    create_comparison_report()
