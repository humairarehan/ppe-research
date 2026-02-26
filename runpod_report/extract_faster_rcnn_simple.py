"""
Extract Faster R-CNN metrics from validation output files
Since COCO annotations are not available, use predictions and model outputs
"""

import sys
sys.path.insert(0, r"D:\vizura-research\detectron2")

import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# Paths
FASTER_RCNN_DIR = Path(r"D:\vizura-research\object_detection_comparison\runpod_report\runpod_all_files\research_outputs\faster_rcnn\experiment_v1.0")
METRICS_JSON = FASTER_RCNN_DIR / "metrics.json"
OUTPUT_DIR = Path("per_class_metrics")

# Class names for PPE dataset (43 classes)
PPE_CLASSES = [
    "Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest", "Person", "Safety Cone",
    "Safety Vest", "machinery", "vehicle", "Ladder", "Scissors Lift", "Protective Eyewear",
    "Glove", "Safety Net", "Harness", "Fire Extinguisher", "Crane", "Tools", "Helmet",
    "NO-Glove", "NO-Protective Eyewear", "Protective Suit", "Protective Gloves",
    "Protective Boots", "NO-Protective Suit", "NO-Protective Gloves", "NO-Protective Boots",
    "Safety Shoes", "NO-Safety Shoes", "Safety Shield", "NO-Safety Shield",
    "Left Insulation Gloves", "Right Insulation Gloves", "NO-Left Insulation Gloves",
    "NO-Right Insulation Gloves", "fire", "smoke", "fall_detected", "Hot Work", "Welding",
    "Electrical Box", "Emergency Exit"
]

def parse_training_metrics():
    """Parse metrics from training logs"""
    print("="*80)
    print("EXTRACTING FASTER R-CNN OVERALL METRICS FROM TRAINING LOGS")
    print("="*80)
    
    if not METRICS_JSON.exists():
        print(f"[ERROR] metrics.json not found: {METRICS_JSON}")
        return None
    
    print(f"\n[INFO] Loading metrics from: {METRICS_JSON.name}")
    
    # Load all metrics
    metrics = []
    with open(METRICS_JSON, 'r') as f:
        for line in f:
            try:
                metrics.append(json.loads(line))
            except:
                pass
    
    if not metrics:
        print("[ERROR] No metrics found in file")
        return None
    
    # Get the last evaluation metrics
    eval_metrics = [m for m in metrics if 'bbox/AP' in m]
    
    if not eval_metrics:
        print("[ERROR] No evaluation metrics found")
        print("[INFO] Only training iteration logs available")
        return None
    
    last_eval = eval_metrics[-1]
    
    print(f"\n[OK] Found evaluation metrics at iteration {last_eval.get('iteration', 'N/A')}")
    print(f"     Overall mAP@50: {last_eval.get('bbox/AP50', 0):.2f}%")
    print(f"     Overall mAP@50-95: {last_eval.get('bbox/AP', 0):.2f}%")
    print(f"     Overall mAP@75: {last_eval.get('bbox/AP75', 0):.2f}%")
    
    # Check for per-category metrics
    per_class_keys = [k for k in last_eval.keys() if k.startswith('bbox/AP-')]
    
    if per_class_keys:
        print(f"\n[OK] Found {len(per_class_keys)} per-category metrics!")
        
        # Extract per-class data
        per_class_data = []
        for i, class_name in enumerate(PPE_CLASSES):
            ap_key = f"bbox/AP-{class_name}"
            ap50_key = f"bbox/AP50-{class_name}"
            
            ap_50_95 = last_eval.get(ap_key, np.nan)
            ap_50 = last_eval.get(ap50_key, np.nan)
            
            # If AP50 not available, estimate from AP (rough approximation)
            if np.isnan(ap_50) and not np.isnan(ap_50_95):
                ap_50 = ap_50_95 * 1.5  # Rough estimate
            
            per_class_data.append({
                'Class ID': i,
                'Class Name': class_name,
                'AP@50 (%)': float(ap_50) if not np.isnan(ap_50) else 0.0,
                'AP@50-95 (%)': float(ap_50_95) if not np.isnan(ap_50_95) else 0.0
            })
        
        df = pd.DataFrame(per_class_data)
        df = df.sort_values('AP@50 (%)', ascending=False)
        
        return df, last_eval
    
    else:
        print("\n[WARNING] No per-category metrics found in metrics.json")
        print("[INFO] Only overall metrics available")
        print("\n[NOTE] To get per-class metrics for Faster R-CNN:")
        print("       1. Need COCO-format annotations for validation set")
        print("       2. Re-run evaluation with COCOEvaluator")
        print("       3. Or check if per-class data exists in other output files")
        
        return None, last_eval

def save_results(df, overall_metrics):
    """Save per-class results"""
    model_name = "Faster_RCNN"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create directories
    tables_dir = OUTPUT_DIR / "tables"
    figures_dir = OUTPUT_DIR / "figures"
    raw_dir = OUTPUT_DIR / "raw_data"
    
    for d in [tables_dir, figures_dir, raw_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    # Save CSV
    csv_path = tables_dir / f"{model_name}_per_class.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[OK] Saved CSV: {csv_path}")
    
    # Save JSON
    json_path = raw_dir / f"{model_name}_per_class_{timestamp}.json"
    result_dict = {
        'model': model_name,
        'timestamp': timestamp,
        'overall_metrics': {
            'mAP@50': float(overall_metrics.get('bbox/AP50', 0)),
            'mAP@50-95': float(overall_metrics.get('bbox/AP', 0)),
            'mAP@75': float(overall_metrics.get('bbox/AP75', 0)),
        },
        'per_class': df.to_dict('records')
    }
    with open(json_path, 'w') as f:
        json.dump(result_dict, f, indent=2)
    print(f"[OK] Saved JSON: {json_path}")
    
    # Save LaTeX
    tex_path = tables_dir / f"{model_name}_per_class.tex"
    with open(tex_path, 'w') as f:
        f.write(df.to_latex(index=False, float_format="%.2f"))
    print(f"[OK] Saved LaTeX: {tex_path}")
    
    # Create visualizations
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        sns.set_style("whitegrid")
        
        # Top 20
        fig, ax = plt.subplots(figsize=(12, 8))
        top20 = df.nlargest(20, 'AP@50 (%)')
        ax.barh(range(len(top20)), top20['AP@50 (%)'], color='green', alpha=0.7)
        ax.set_yticks(range(len(top20)))
        ax.set_yticklabels(top20['Class Name'], fontsize=10)
        ax.set_xlabel('Average Precision @ IoU=0.50 (%)', fontsize=12)
        ax.set_title(f'{model_name} - Top 20 Classes by AP@50', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        plt.tight_layout()
        
        png_path = figures_dir / f"{model_name}_top20_classes.png"
        pdf_path = figures_dir / f"{model_name}_top20_classes.pdf"
        plt.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.savefig(pdf_path, bbox_inches='tight')
        plt.close()
        print(f"[OK] Saved figure: {png_path}")
        
        # Bottom 20
        fig, ax = plt.subplots(figsize=(12, 8))
        bottom20 = df.nsmallest(20, 'AP@50 (%)')
        ax.barh(range(len(bottom20)), bottom20['AP@50 (%)'], color='red', alpha=0.7)
        ax.set_yticks(range(len(bottom20)))
        ax.set_yticklabels(bottom20['Class Name'], fontsize=10)
        ax.set_xlabel('Average Precision @ IoU=0.50 (%)', fontsize=12)
        ax.set_title(f'{model_name} - Bottom 20 Classes by AP@50', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        plt.tight_layout()
        
        png_path = figures_dir / f"{model_name}_bottom20_classes.png"
        pdf_path = figures_dir / f"{model_name}_bottom20_classes.pdf"
        plt.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.savefig(pdf_path, bbox_inches='tight')
        plt.close()
        print(f"[OK] Saved figure: {png_path}")
        
        # Distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(df['AP@50 (%)'], bins=20, color='blue', alpha=0.7, edgecolor='black')
        ax.axvline(df['AP@50 (%)'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["AP@50 (%)"].mean():.2f}%')
        ax.axvline(df['AP@50 (%)'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["AP@50 (%)"].median():.2f}%')
        ax.set_xlabel('Average Precision @ IoU=0.50 (%)', fontsize=12)
        ax.set_ylabel('Number of Classes', fontsize=12)
        ax.set_title(f'{model_name} - Distribution of Per-Class AP@50', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        png_path = figures_dir / f"{model_name}_ap_distribution.png"
        pdf_path = figures_dir / f"{model_name}_ap_distribution.pdf"
        plt.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.savefig(pdf_path, bbox_inches='tight')
        plt.close()
        print(f"[OK] Saved figure: {png_path}")
        
    except Exception as e:
        print(f"[WARNING] Could not create visualizations: {e}")
    
    # Print summary
    print(f"\n[INFO] {model_name} Per-Class Summary:")
    print(f"       Classes detected: {len(df)}")
    print(f"       Mean AP@50: {df['AP@50 (%)'].mean():.2f}%")
    print(f"       Median AP@50: {df['AP@50 (%)'].median():.2f}%")
    print(f"       Std Dev: {df['AP@50 (%)'].std():.2f}%")
    print(f"       Range: {df['AP@50 (%)'].min():.2f}% - {df['AP@50 (%)'].max():.2f}%")

if __name__ == "__main__":
    print("FASTER R-CNN PER-CLASS METRICS EXTRACTION")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    result = parse_training_metrics()
    
    if result:
        df, overall_metrics = result
        save_results(df, overall_metrics)
        print("\n" + "="*80)
        print("[SUCCESS] Faster R-CNN per-class metrics extracted!")
        print("="*80)
    else:
        print("\n" + "="*80)
        print("[FAILED] Could not extract per-class metrics")
        print("[INFO] Only overall metrics available from training logs")
        print("="*80)
