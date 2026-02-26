"""
Evaluation and Comparison Framework
Compares all models using standard metrics: mAP, FPS, inference time, etc.
"""
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


class ModelEvaluator:
    def __init__(self, results_dir="./results"):
        """
        Initialize Model Evaluator
        
        Args:
            results_dir: Directory to save results and reports
        """
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        self.results = {}
    
    def add_model_results(self, model_name, metrics):
        """
        Add results for a model
        
        Args:
            model_name: Name of the model
            metrics: Dictionary containing evaluation metrics
        """
        self.results[model_name] = metrics
        print(f"Added results for {model_name}")
    
    def create_comparison_table(self):
        """Create comparison table of all models"""
        if not self.results:
            print("No results to compare!")
            return None
        
        # Prepare data for DataFrame
        data = []
        for model_name, metrics in self.results.items():
            row = {
                'Model': model_name,
                'mAP@0.5': metrics.get('mAP50', metrics.get('eval', {}).get('mAP50', 0.0)),
                'mAP@0.5:0.95': metrics.get('mAP50-95', metrics.get('eval', {}).get('mAP50-95', 0.0)),
                'FPS': metrics.get('fps', metrics.get('speed', {}).get('fps', 0.0)),
                'Inference Time (ms)': metrics.get('avg_inference_time_ms', 
                                                  metrics.get('speed', {}).get('avg_inference_time_ms', 0.0)),
                'Precision': metrics.get('precision', metrics.get('eval', {}).get('precision', 0.0)),
                'Recall': metrics.get('recall', metrics.get('eval', {}).get('recall', 0.0)),
                'Training Time (s)': metrics.get('training_time', 
                                                metrics.get('train', {}).get('training_time', 0.0))
            }
            data.append(row)
        
        df = pd.DataFrame(data)
        
        # Sort by mAP@0.5:0.95
        df = df.sort_values('mAP@0.5:0.95', ascending=False)
        
        return df
    
    def generate_visualizations(self, df):
        """
        Generate visualization plots
        
        Args:
            df: DataFrame with comparison results
        """
        if df is None or df.empty:
            print("No data to visualize!")
            return
        
        # Set style
        sns.set_style("whitegrid")
        
        # 1. mAP Comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # mAP@0.5:0.95 comparison
        axes[0, 0].barh(df['Model'], df['mAP@0.5:0.95'], color='steelblue')
        axes[0, 0].set_xlabel('mAP@0.5:0.95')
        axes[0, 0].set_title('mAP@0.5:0.95 Comparison')
        axes[0, 0].set_xlim(0, 1.0)
        
        # FPS comparison
        axes[0, 1].barh(df['Model'], df['FPS'], color='coral')
        axes[0, 1].set_xlabel('FPS (Frames Per Second)')
        axes[0, 1].set_title('Inference Speed Comparison (Higher is Better)')
        
        # Precision vs Recall
        axes[1, 0].scatter(df['Recall'], df['Precision'], s=200, alpha=0.6)
        for idx, row in df.iterrows():
            axes[1, 0].annotate(row['Model'], (row['Recall'], row['Precision']),
                              xytext=(5, 5), textcoords='offset points')
        axes[1, 0].set_xlabel('Recall')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].set_title('Precision vs Recall')
        axes[1, 0].set_xlim(0, 1.0)
        axes[1, 0].set_ylim(0, 1.0)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Accuracy vs Speed (mAP vs FPS)
        axes[1, 1].scatter(df['FPS'], df['mAP@0.5:0.95'], s=200, alpha=0.6, color='green')
        for idx, row in df.iterrows():
            axes[1, 1].annotate(row['Model'], (row['FPS'], row['mAP@0.5:0.95']),
                              xytext=(5, 5), textcoords='offset points')
        axes[1, 1].set_xlabel('FPS (Frames Per Second)')
        axes[1, 1].set_ylabel('mAP@0.5:0.95')
        axes[1, 1].set_title('Accuracy vs Speed Trade-off')
        axes[1, 1].set_ylim(0, 1.0)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        plot_path = os.path.join(self.results_dir, 'model_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison plot to: {plot_path}")
        
        plt.close()
        
        # 2. Create inference time comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(df['Model'], df['Inference Time (ms)'], color='purple')
        ax.set_xlabel('Inference Time (ms)')
        ax.set_title('Average Inference Time Comparison (Lower is Better)')
        plt.tight_layout()
        
        inference_plot_path = os.path.join(self.results_dir, 'inference_time_comparison.png')
        plt.savefig(inference_plot_path, dpi=300, bbox_inches='tight')
        print(f"Saved inference time plot to: {inference_plot_path}")
        
        plt.close()
    
    def generate_report(self):
        """Generate comprehensive comparison report"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Create comparison table
        df = self.create_comparison_table()
        
        if df is None:
            print("No results to generate report!")
            return
        
        # Generate visualizations
        self.generate_visualizations(df)
        
        # Save table as CSV
        csv_path = os.path.join(self.results_dir, 'comparison_results.csv')
        df.to_csv(csv_path, index=False)
        print(f"Saved results table to: {csv_path}")
        
        # Generate markdown report
        report_path = os.path.join(self.results_dir, 'comparison_report.md')
        
        with open(report_path, 'w') as f:
            f.write("# Object Detection Model Comparison Report\n\n")
            f.write(f"**Generated:** {timestamp}\n\n")
            f.write("## Models Evaluated\n\n")
            f.write("- Faster R-CNN\n")
            f.write("- YOLOv8/v11 (Note: YOLOv13 doesn't exist yet)\n")
            f.write("- DETR (Detection Transformer)\n")
            f.write("- RT-DETR (Real-Time Detection Transformer)\n\n")
            
            f.write("## Dataset\n\n")
            f.write("Safety datasets including PPE (Personal Protective Equipment) detection:\n")
            f.write("- Hard Hat Detection\n")
            f.write("- Safety Vest Detection\n")
            f.write("- PPE Equipment Detection\n\n")
            
            f.write("## Comparison Results\n\n")
            f.write(df.to_markdown(index=False))
            f.write("\n\n")
            
            f.write("## Key Findings\n\n")
            
            # Find best models for different criteria
            best_map = df.loc[df['mAP@0.5:0.95'].idxmax()]
            best_fps = df.loc[df['FPS'].idxmax()]
            best_precision = df.loc[df['Precision'].idxmax()]
            
            f.write(f"### Best Overall Accuracy (mAP@0.5:0.95)\n")
            f.write(f"**{best_map['Model']}**: {best_map['mAP@0.5:0.95']:.4f}\n\n")
            
            f.write(f"### Fastest Inference Speed (FPS)\n")
            f.write(f"**{best_fps['Model']}**: {best_fps['FPS']:.2f} FPS\n\n")
            
            f.write(f"### Highest Precision\n")
            f.write(f"**{best_precision['Model']}**: {best_precision['Precision']:.4f}\n\n")
            
            f.write("## Metrics Explanation\n\n")
            f.write("- **mAP@0.5**: Mean Average Precision at IoU threshold 0.5\n")
            f.write("- **mAP@0.5:0.95**: Mean Average Precision averaged over IoU thresholds 0.5 to 0.95\n")
            f.write("- **FPS**: Frames Per Second (inference speed)\n")
            f.write("- **Precision**: True Positives / (True Positives + False Positives)\n")
            f.write("- **Recall**: True Positives / (True Positives + False Negatives)\n\n")
            
            f.write("## Visualizations\n\n")
            f.write("![Model Comparison](model_comparison.png)\n\n")
            f.write("![Inference Time Comparison](inference_time_comparison.png)\n\n")
            
            f.write("## Recommendations\n\n")
            f.write("### For Real-Time Applications (e.g., video surveillance)\n")
            f.write(f"- **Recommended**: {best_fps['Model']} with {best_fps['FPS']:.2f} FPS\n")
            f.write("- Prioritizes speed for real-time processing\n\n")
            
            f.write("### For High-Accuracy Applications (e.g., safety compliance auditing)\n")
            f.write(f"- **Recommended**: {best_map['Model']} with mAP@0.5:0.95 of {best_map['mAP@0.5:0.95']:.4f}\n")
            f.write("- Prioritizes detection accuracy\n\n")
            
            f.write("### Balanced Approach\n")
            # Find model with best balance (normalize and combine mAP and FPS)
            df['normalized_map'] = df['mAP@0.5:0.95'] / df['mAP@0.5:0.95'].max()
            df['normalized_fps'] = df['FPS'] / df['FPS'].max()
            df['balance_score'] = (df['normalized_map'] + df['normalized_fps']) / 2
            balanced = df.loc[df['balance_score'].idxmax()]
            f.write(f"- **Recommended**: {balanced['Model']}\n")
            f.write(f"- Good balance between accuracy ({balanced['mAP@0.5:0.95']:.4f}) and speed ({balanced['FPS']:.2f} FPS)\n\n")
        
        print(f"Saved comparison report to: {report_path}")
        
        # Save results as JSON
        json_path = os.path.join(self.results_dir, 'comparison_results.json')
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        print(f"Saved results JSON to: {json_path}")
        
        return df, report_path
    
    def print_summary(self):
        """Print summary to console"""
        df = self.create_comparison_table()
        
        if df is None:
            return
        
        print("\n" + "="*80)
        print("OBJECT DETECTION MODEL COMPARISON SUMMARY")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80)
        
        # Print best performers
        print("\nBEST PERFORMERS:")
        print(f"  Highest mAP@0.5:0.95: {df.loc[df['mAP@0.5:0.95'].idxmax(), 'Model']} "
              f"({df['mAP@0.5:0.95'].max():.4f})")
        print(f"  Fastest FPS: {df.loc[df['FPS'].idxmax(), 'Model']} "
              f"({df['FPS'].max():.2f} FPS)")
        print(f"  Lowest Inference Time: {df.loc[df['Inference Time (ms)'].idxmin(), 'Model']} "
              f"({df['Inference Time (ms)'].min():.2f} ms)")
        print("="*80 + "\n")


def load_results_from_files(results_dir="./outputs"):
    """
    Load results from individual model output directories
    
    Args:
        results_dir: Base directory containing model outputs
    """
    evaluator = ModelEvaluator()
    
    # Expected model directories
    models = {
        'Faster R-CNN': 'faster_rcnn',
        'YOLOv8': 'yolo',
        'DETR': 'detr',
        'RT-DETR': 'rtdetr'
    }
    
    for model_name, dir_name in models.items():
        results_file = os.path.join(results_dir, dir_name, 'results.json')
        if os.path.exists(results_file):
            with open(results_file, 'r') as f:
                results = json.load(f)
            evaluator.add_model_results(model_name, results)
        else:
            print(f"Warning: Results file not found for {model_name}: {results_file}")
    
    return evaluator


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        results_dir = sys.argv[1]
    else:
        results_dir = "./outputs"
    
    print("Loading results from model outputs...")
    evaluator = load_results_from_files(results_dir)
    
    if evaluator.results:
        evaluator.print_summary()
        print("\nGenerating comprehensive report...")
        evaluator.generate_report()
        print("\n✓ Evaluation complete!")
    else:
        print("No results found. Please train models first.")
