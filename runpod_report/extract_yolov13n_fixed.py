"""
Extract YOLOv13n per-class metrics using direct torch loading
Bypasses module conflicts by loading weights directly
"""

import sys
import os
from pathlib import Path
import json
import pandas as pd
import numpy as np
from datetime import datetime
import torch

# First, temporarily add YOLOv13 path
YOLOV13_PATH = Path(r"d:\vizura-research\yolov13_official")
sys.path.insert(0, str(YOLOV13_PATH))

# Import only what we need
print("Loading YOLOv13 custom modules...")
from ultralytics.nn.modules.block import DSC3k2
from ultralytics.nn.tasks import DetectionModel

# Remove from path to avoid conflicts
sys.path.remove(str(YOLOV13_PATH))

# Now import standard ultralytics for validation
print("Loading standard ultralytics for validation...")
from ultralytics import YOLO

# Model paths
YOLOV13N_MODEL = Path(r"d:\vizura-research\object_detection_comparison\runpod_report\runpod_all_files\research_outputs\yolov13n\experiment_v1.0\weights\best.pt")
DATASET_YAML = Path(r"d:\vizura-research\object_detection_comparison\datasets\ppe_dataset\data.yaml")
OUTPUT_DIR = Path("per_class_metrics")

def extract_yolov13n_per_class():
    """Extract per-class metrics for YOLOv13n"""
    print("\n" + "="*80)
    print("EXTRACTING YOLOv13n PER-CLASS METRICS")
    print("="*80)
    
    if not YOLOV13N_MODEL.exists():
        print(f"❌ Model not found: {YOLOV13N_MODEL}")
        return None
    
    if not DATASET_YAML.exists():
        print(f"❌ Dataset not found: {DATASET_YAML}")
        return None
    
    try:
        print(f"\n📦 Loading model: {YOLOV13N_MODEL.name}")
        
        # Load the checkpoint
        checkpoint = torch.load(str(YOLOV13N_MODEL), map_location='cpu')
        print(f"✅ Loaded checkpoint with keys: {list(checkpoint.keys())}")
        
        # Try to load with YOLO class (it should handle custom modules if they're registered)
        model = YOLO(str(YOLOV13N_MODEL))
        
        print(f"📊 Running validation on: {DATASET_YAML}")
        print("⏳ This may take 1-2 hours on CPU...")
        
        # Run validation with COCO evaluation
        results = model.val(
            data=str(DATASET_YAML),
            split='val',
            save_json=True,
            conf=0.001,
            iou=0.6,
            max_det=300,
            verbose=True
        )
        
        # Extract per-class metrics
        if hasattr(results, 'ap_class_index') and hasattr(results, 'ap50'):
            class_indices = results.ap_class_index
            ap50_values = results.ap50
            
            # Load class names from dataset
            import yaml
            with open(DATASET_YAML, 'r') as f:
                data = yaml.safe_load(f)
            class_names = data['names']
            
            # Create DataFrame
            per_class_data = []
            for idx, ap50 in zip(class_indices, ap50_values):
                ap_50_95 = float(results.ap[class_indices == idx][0]) if hasattr(results, 'ap') else np.nan
                per_class_data.append({
                    'Class ID': int(idx),
                    'Class Name': class_names[int(idx)],
                    'AP@50 (%)': float(ap50) * 100,
                    'AP@50-95 (%)': ap_50_95 * 100 if not np.isnan(ap_50_95) else np.nan
                })
            
            df = pd.DataFrame(per_class_data)
            df = df.sort_values('AP@50 (%)', ascending=False)
            
            # Save results
            model_name = "YOLOv13n"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Create subdirectories
            tables_dir = OUTPUT_DIR / "tables"
            figures_dir = OUTPUT_DIR / "figures"
            raw_dir = OUTPUT_DIR / "raw_data"
            
            for d in [tables_dir, figures_dir, raw_dir]:
                d.mkdir(exist_ok=True)
            
            # Save CSV
            csv_path = tables_dir / f"{model_name}_per_class.csv"
            df.to_csv(csv_path, index=False)
            print(f"\n✅ Saved CSV: {csv_path}")
            
            # Save JSON
            json_path = raw_dir / f"{model_name}_per_class_{timestamp}.json"
            result_dict = {
                'model': model_name,
                'timestamp': timestamp,
                'overall_metrics': {
                    'mAP@50': float(results.box.map50) * 100,
                    'mAP@50-95': float(results.box.map) * 100,
                },
                'per_class': df.to_dict('records')
            }
            with open(json_path, 'w') as f:
                json.dump(result_dict, f, indent=2)
            print(f"✅ Saved JSON: {json_path}")
            
            # Save LaTeX table
            tex_path = tables_dir / f"{model_name}_per_class.tex"
            with open(tex_path, 'w') as f:
                f.write(df.to_latex(index=False, float_format="%.2f"))
            print(f"✅ Saved LaTeX: {tex_path}")
            
            # Create visualizations
            create_visualizations(df, model_name, figures_dir)
            
            print(f"\n📊 {model_name} Per-Class Summary:")
            print(f"   Classes detected: {len(df)}")
            print(f"   Mean AP@50: {df['AP@50 (%)'].mean():.2f}%")
            print(f"   Median AP@50: {df['AP@50 (%)'].median():.2f}%")
            print(f"   Std Dev: {df['AP@50 (%)'].std():.2f}%")
            print(f"   Range: {df['AP@50 (%)'].min():.2f}% - {df['AP@50 (%)'].max():.2f}%")
            
            return df
            
        else:
            print("❌ Could not extract per-class metrics from validation results")
            return None
            
    except Exception as e:
        print(f"❌ Error extracting YOLOv13n metrics: {e}")
        import traceback
        traceback.print_exc()
        return None

def create_visualizations(df, model_name, figures_dir):
    """Create visualization plots"""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        sns.set_style("whitegrid")
        
        # 1. Top 20 classes
        fig, ax = plt.subplots(figsize=(12, 8))
        top20 = df.nlargest(20, 'AP@50 (%)')
        bars = ax.barh(range(len(top20)), top20['AP@50 (%)'], color='green', alpha=0.7)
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
        print(f"✅ Saved figure: {png_path}")
        
        # 2. Bottom 20 classes
        fig, ax = plt.subplots(figsize=(12, 8))
        bottom20 = df.nsmallest(20, 'AP@50 (%)')
        bars = ax.barh(range(len(bottom20)), bottom20['AP@50 (%)'], color='red', alpha=0.7)
        ax.set_yticks(range(len(bottom20)))
        ax.set_yticklabels(bottom20['Class Name'], fontsize=10)
        ax.set_xlabel('Average Precision @ IoU=0.50 (%)', fontsize=12)
        ax.set_title(f'{model_name} - Bottom 20 Classes by AP@50 (Most Challenging)', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        plt.tight_layout()
        
        png_path = figures_dir / f"{model_name}_bottom20_classes.png"
        pdf_path = figures_dir / f"{model_name}_bottom20_classes.pdf"
        plt.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.savefig(pdf_path, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved figure: {png_path}")
        
        # 3. Distribution histogram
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
        print(f"✅ Saved figure: {png_path}")
        
    except Exception as e:
        print(f"⚠️ Warning: Could not create visualizations: {e}")

if __name__ == "__main__":
    print("="*80)
    print("YOLOv13n PER-CLASS METRICS EXTRACTION")
    print("="*80)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    df = extract_yolov13n_per_class()
    
    if df is not None:
        print("\n" + "="*80)
        print("✅ SUCCESS - YOLOv13n per-class metrics extracted!")
        print("="*80)
    else:
        print("\n" + "="*80)
        print("❌ FAILED - Could not extract YOLOv13n per-class metrics")
        print("="*80)
