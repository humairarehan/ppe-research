"""
Extract per-class metrics for Faster R-CNN using Detectron2
Uses the trained model from runpod_all_files/research_outputs/faster_rcnn
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# Add detectron2 to path
sys.path.insert(0, r"D:\vizura-research\detectron2")

# Paths
FASTER_RCNN_DIR = Path(r"D:\vizura-research\object_detection_comparison\runpod_report\runpod_all_files\research_outputs\faster_rcnn\experiment_v1.0")
MODEL_PATH = FASTER_RCNN_DIR / "model_0002897.pth"
CONFIG_PATH = FASTER_RCNN_DIR / "config.yaml"
DATASET_ROOT = Path(r"D:\vizura-research\object_detection_comparison\datasets\ppe_dataset")
OUTPUT_DIR = Path("per_class_metrics")

def check_detectron2():
    """Check if Detectron2 is installed"""
    try:
        import detectron2
        print("[OK] Detectron2 available")
        return True
    except ImportError:
        print("[ERROR] Detectron2 not installed")
        print("\n[INFO] To install Detectron2:")
        print("   pip install 'git+https://github.com/facebookresearch/detectron2.git'")
        print("\n   Or for Windows with pre-built wheels:")
        print("   pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu121/torch2.1/index.html")
        return False

def register_ppe_dataset():
    """Register PPE dataset in Detectron2 format"""
    from detectron2.data.datasets import register_coco_instances
    from detectron2.data import DatasetCatalog, MetadataCatalog
    
    # Check if already registered
    if "ppe_train" in DatasetCatalog.list():
        print("✅ Dataset already registered")
        return
    
    # Register train and validation sets
    train_json = DATASET_ROOT / "annotations" / "train_coco.json"
    val_json = DATASET_ROOT / "annotations" / "valid_coco.json"
    train_img_dir = DATASET_ROOT / "images" / "train"
    val_img_dir = DATASET_ROOT / "images" / "valid"
    
    # Check if files exist
    if not train_json.exists():
        # Try alternative paths
        train_json = DATASET_ROOT / "train" / "_annotations.coco.json"
        val_json = DATASET_ROOT / "valid" / "_annotations.coco.json"
        train_img_dir = DATASET_ROOT / "train"
        val_img_dir = DATASET_ROOT / "valid"
    
    print(f"📁 Train JSON: {train_json}")
    print(f"📁 Val JSON: {val_json}")
    
    if train_json.exists() and val_json.exists():
        register_coco_instances("ppe_train", {}, str(train_json), str(train_img_dir))
        register_coco_instances("ppe_valid", {}, str(val_json), str(val_img_dir))
        print("✅ Dataset registered successfully")
    else:
        print("❌ Could not find COCO annotation files")
        print(f"   Looking for: {train_json}")
        raise FileNotFoundError("COCO annotations not found")

def extract_faster_rcnn_per_class():
    """Extract per-class metrics for Faster R-CNN"""
    print("\n" + "="*80)
    print("EXTRACTING FASTER R-CNN PER-CLASS METRICS")
    print("="*80)
    
    if not check_detectron2():
        return None
    
    try:
        # Import Detectron2 components
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
        from detectron2.evaluation import COCOEvaluator, inference_on_dataset
        from detectron2.data import build_detection_test_loader
        from detectron2 import model_zoo
        import torch
        
        print(f"\n📦 Loading configuration from: {CONFIG_PATH}")
        
        # Load config
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
        
        # Load custom config but skip incompatible keys
        import yaml
        with open(CONFIG_PATH, 'r') as f:
            custom_cfg = yaml.safe_load(f)
        
        # Only merge compatible settings
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = custom_cfg['MODEL']['ROI_HEADS']['NUM_CLASSES']
        cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Set model weights
        cfg.MODEL.WEIGHTS = str(MODEL_PATH)
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.001  # Lower threshold for evaluation
        cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.5
        cfg.TEST.DETECTIONS_PER_IMAGE = 300
        
        # Set device
        cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        device = cfg.MODEL.DEVICE
        print(f"🖥️  Using device: {device}")
        
        if device == "cpu":
            print("⚠️  Running on CPU - this will take 10-15 minutes")
        
        # Register dataset
        register_ppe_dataset()
        
        print(f"\n📊 Running COCO evaluation on validation set...")
        print("⏳ This may take 10-15 minutes...")
        
        # Create evaluator with per-category metrics
        evaluator = COCOEvaluator(
            "ppe_valid",
            output_dir=str(OUTPUT_DIR / "faster_rcnn_eval"),
            max_dets_per_image=300,
            tasks=("bbox",)
        )
        
        # Build test loader
        val_loader = build_detection_test_loader(cfg, "ppe_valid")
        
        # Create predictor
        predictor = DefaultPredictor(cfg)
        
        # Run inference
        results = inference_on_dataset(predictor.model, val_loader, evaluator)
        
        # Extract per-class metrics
        print("\n📈 Extracting per-class metrics...")
        
        # Get COCO API results
        coco_eval = evaluator._coco_eval["bbox"]
        
        if coco_eval is None:
            print("❌ COCO evaluation failed")
            return None
        
        # Get per-category AP
        category_ids = coco_eval.params.catIds
        precisions = coco_eval.eval['precision']  # [T, R, K, A, M]
        
        # Load class names
        from detectron2.data import MetadataCatalog
        metadata = MetadataCatalog.get("ppe_valid")
        class_names = metadata.thing_classes
        
        # Calculate per-class metrics
        per_class_data = []
        
        for idx, cat_id in enumerate(category_ids):
            # AP@50 is the first IoU threshold (index 0)
            # AP@50-95 is mean over all IoU thresholds
            ap_50 = precisions[0, :, idx, 0, 2].mean() * 100  # IoU=0.5
            ap_50_95 = precisions[:, :, idx, 0, 2].mean() * 100  # Mean over all IoUs
            
            class_name = class_names[cat_id] if cat_id < len(class_names) else f"class_{cat_id}"
            
            per_class_data.append({
                'Class ID': cat_id,
                'Class Name': class_name,
                'AP@50 (%)': float(ap_50),
                'AP@50-95 (%)': float(ap_50_95)
            })
        
        # Create DataFrame
        df = pd.DataFrame(per_class_data)
        df = df.sort_values('AP@50 (%)', ascending=False)
        
        # Save results
        model_name = "Faster_RCNN"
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
        print(f"\n✅ Saved CSV: {csv_path}")
        
        # Save JSON
        json_path = raw_dir / f"{model_name}_per_class_{timestamp}.json"
        result_dict = {
            'model': model_name,
            'timestamp': timestamp,
            'overall_metrics': {
                'mAP@50': float(results['bbox']['AP50']),
                'mAP@50-95': float(results['bbox']['AP']),
                'mAP@75': float(results['bbox']['AP75']),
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
        
        # Print overall metrics
        print(f"\n📊 Overall Metrics:")
        print(f"   mAP@50: {results['bbox']['AP50']:.2f}%")
        print(f"   mAP@50-95: {results['bbox']['AP']:.2f}%")
        print(f"   mAP@75: {results['bbox']['AP75']:.2f}%")
        
        return df
        
    except Exception as e:
        print(f"❌ Error extracting Faster R-CNN metrics: {e}")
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
    print("FASTER R-CNN PER-CLASS METRICS EXTRACTION")
    print("="*80)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model: {MODEL_PATH}")
    print(f"Config: {CONFIG_PATH}")
    
    df = extract_faster_rcnn_per_class()
    
    if df is not None:
        print("\n" + "="*80)
        print("✅ SUCCESS - Faster R-CNN per-class metrics extracted!")
        print("="*80)
    else:
        print("\n" + "="*80)
        print("❌ FAILED - Could not extract Faster R-CNN per-class metrics")
        print("="*80)
