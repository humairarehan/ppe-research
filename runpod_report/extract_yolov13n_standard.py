"""
Extract YOLOv13n per-class metrics using standard ultralytics
Try loading with standard YOLO first (may work if architecture is compatible)
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np
from datetime import datetime

# Use standard ultralytics (not custom YOLOv13)
from ultralytics import YOLO

# Model paths
YOLOV13N_MODEL = Path(r"D:\vizura-research\object_detection_comparison\runpod_report\runpod_all_files\research_outputs\yolov13n\experiment_v1.0\weights\best.pt")
DATASET_YAML = Path(r"D:\vizura-research\object_detection_comparison\datasets\ppe_dataset\data.yaml")
OUTPUT_DIR = Path("per_class_metrics")

def extract_yolov13n_per_class():
    """Extract per-class metrics for YOLOv13n"""
    print("="*80)
    print("YOLOv13n PER-CLASS METRICS EXTRACTION (Standard Ultralytics)")
    print("="*80)
    
    if not YOLOV13N_MODEL.exists():
        print(f"[ERROR] Model not found: {YOLOV13N_MODEL}")
        return None
    
    if not DATASET_YAML.exists():
        print(f"[ERROR] Dataset not found: {DATASET_YAML}")
        return None
    
    try:
        import torch
        print(f"\n[INFO] PyTorch: {torch.__version__}")
        print(f"[INFO] CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        
        print(f"\n[INFO] Attempting to load model with standard ultralytics...")
        print(f"[INFO] Model: {YOLOV13N_MODEL.name}")
        
        try:
            model = YOLO(str(YOLOV13N_MODEL))
            print("[OK] Model loaded successfully with standard ultralytics!")
        except Exception as e:
            print(f"[ERROR] Cannot load with standard ultralytics: {e}")
            print("[INFO] YOLOv13 uses custom architecture modules not in standard ultralytics")
            print("[INFO] Would need custom YOLOv13 environment to extract per-class metrics")
            return None
        
        print(f"\n[INFO] Running validation on: {DATASET_YAML.name}")
        if torch.cuda.is_available():
            print("[INFO] Using GPU - estimated time: 2-5 minutes")
        else:
            print("[INFO] Using CPU - estimated time: 25-30 minutes")
        
        # Run validation with COCO evaluation
        results = model.val(
            data=str(DATASET_YAML),
            split='val',
            save_json=True,
            conf=0.001,
            iou=0.6,
            max_det=300,
            verbose=True,
            device='0' if torch.cuda.is_available() else 'cpu'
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
                    'mAP@50': float(results.box.map50) * 100,
                    'mAP@50-95': float(results.box.map) * 100,
                },
                'per_class': df.to_dict('records')
            }
            with open(json_path, 'w') as f:
                json.dump(result_dict, f, indent=2)
            print(f"[OK] Saved JSON: {json_path}")
            
            # Save LaTeX table
            tex_path = tables_dir / f"{model_name}_per_class.tex"
            with open(tex_path, 'w') as f:
                f.write(df.to_latex(index=False, float_format="%.2f"))
            print(f"[OK] Saved LaTeX: {tex_path}")
            
            # Create visualizations
            create_visualizations(df, model_name, figures_dir)
            
            print(f"\n[INFO] {model_name} Per-Class Summary:")
            print(f"       Classes detected: {len(df)}")
            print(f"       Mean AP@50: {df['AP@50 (%)'].mean():.2f}%")
            print(f"       Median AP@50: {df['AP@50 (%)'].median():.2f}%")
            print(f"       Std Dev: {df['AP@50 (%)'].std():.2f}%")
            print(f"       Range: {df['AP@50 (%)'].min():.2f}% - {df['AP@50 (%)'].max():.2f}%")
            
            return df
            
        else:
            print("[ERROR] Could not extract per-class metrics from validation results")
            return None
            
    except Exception as e:
        print(f"[ERROR] Error extracting YOLOv13n metrics: {e}")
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
        print(f"[OK] Saved figure: {png_path}")
        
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
        print(f"[OK] Saved figure: {png_path}")
        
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
        print(f"[OK] Saved figure: {png_path}")
        
    except Exception as e:
        print(f"[WARNING] Could not create visualizations: {e}")

if __name__ == "__main__":
    print("YOLOv13n PER-CLASS METRICS EXTRACTION")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    df = extract_yolov13n_per_class()
    
    if df is not None:
        print("\n" + "="*80)
        print("[SUCCESS] YOLOv13n per-class metrics extracted!")
        print("="*80)
    else:
        print("\n" + "="*80)
        print("[FAILED] YOLOv13n requires custom architecture modules")
        print("[INFO] Continuing with 2/4 models (YOLOv8n, RT-DETR-L)")
        print("="*80)
