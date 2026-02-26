"""
Extract per-class metrics for YOLOv13n and Faster R-CNN
Uses custom YOLOv13 code and Detectron2
"""

import sys
import os
from pathlib import Path
import json
import pandas as pd
import numpy as np
from datetime import datetime

# Add YOLOv13 official path to sys.path to use custom modules
YOLOV13_PATH = Path(r"d:\vizura-research\yolov13_official")
if str(YOLOV13_PATH) not in sys.path:
    sys.path.insert(0, str(YOLOV13_PATH))

print(f"Added YOLOv13 path: {YOLOV13_PATH}")

# Now import from custom YOLOv13
try:
    from ultralytics import YOLO
    print("✅ Successfully imported custom YOLOv13 ultralytics")
except Exception as e:
    print(f"❌ Error importing custom YOLOv13: {e}")

# Model paths
YOLOV13N_MODEL = Path(r"d:\vizura-research\object_detection_comparison\runpod_report\runpod_all_files\research_outputs\yolov13n\experiment_v1.0\weights\best.pt")
FASTER_RCNN_MODEL = Path(r"d:\vizura-research\object_detection_comparison\runpod_report\faster_rcnn_latest\research_outputs\faster_rcnn\experiment_v1.0\model_0001448.pth")

# Dataset path
DATASET_YAML = Path(r"d:\vizura-research\object_detection_comparison\datasets\ppe_dataset\data.yaml")

# Output directory
OUTPUT_DIR = Path("per_class_metrics")
OUTPUT_DIR.mkdir(exist_ok=True)

def extract_yolov13n_per_class():
    """Extract per-class metrics for YOLOv13n using custom ultralytics"""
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
                per_class_data.append({
                    'Class ID': int(idx),
                    'Class Name': class_names[int(idx)],
                    'AP@50 (%)': float(ap50) * 100,
                    'AP@50-95 (%)': float(results.ap[class_indices == idx][0]) * 100 if hasattr(results, 'ap') else np.nan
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
            
            print(f"\n📊 {model_name} Per-Class Summary:")
            print(f"   Classes detected: {len(df)}")
            print(f"   Mean AP@50: {df['AP@50 (%)'].mean():.2f}%")
            print(f"   Median AP@50: {df['AP@50 (%)'].median():.2f}%")
            print(f"   Std Dev: {df['AP@50 (%)'].std():.2f}%")
            
            return df
            
        else:
            print("❌ Could not extract per-class metrics from validation results")
            return None
            
    except Exception as e:
        print(f"❌ Error extracting YOLOv13n metrics: {e}")
        import traceback
        traceback.print_exc()
        return None

def install_detectron2():
    """Check if Detectron2 is installed, offer to install if not"""
    try:
        import detectron2
        print("✅ Detectron2 already installed")
        return True
    except ImportError:
        print("\n❌ Detectron2 not installed")
        print("\nTo install Detectron2, run:")
        print("  pip install 'git+https://github.com/facebookresearch/detectron2.git'")
        print("\nThis requires compilation and may take 5-10 minutes.")
        return False

def extract_faster_rcnn_per_class():
    """Extract per-class metrics for Faster R-CNN using Detectron2"""
    print("\n" + "="*80)
    print("EXTRACTING FASTER R-CNN PER-CLASS METRICS")
    print("="*80)
    
    if not install_detectron2():
        print("\n⚠️ Skipping Faster R-CNN - Detectron2 not available")
        print("Run: pip install 'git+https://github.com/facebookresearch/detectron2.git'")
        return None
    
    try:
        from detectron2.engine import DefaultPredictor
        from detectron2.config import get_cfg
        from detectron2.data import MetadataCatalog
        from detectron2.evaluation import COCOEvaluator, inference_on_dataset
        from detectron2.data import build_detection_test_loader
        from detectron2 import model_zoo
        import torch
        
        print("\n📦 Setting up Detectron2 configuration...")
        
        # Create config
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
        cfg.MODEL.WEIGHTS = str(FASTER_RCNN_MODEL)
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = 43  # PPE dataset has 43 classes
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.001
        cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Register dataset (simplified - adjust paths as needed)
        # This is a placeholder - you'd need to properly register your COCO-format dataset
        print("⚠️ Note: Dataset registration may need adjustment for your setup")
        
        # For now, just show what would need to be done
        print("\n📋 To extract Faster R-CNN per-class metrics:")
        print("1. Register PPE dataset in COCO format")
        print("2. Create COCOEvaluator with per-category metrics enabled")
        print("3. Run inference_on_dataset()")
        print("4. Extract per-category AP from evaluator results")
        
        print("\n⚠️ This requires:")
        print("   - COCO-format annotations for validation set")
        print("   - Properly registered dataset in Detectron2")
        print("   - ~10-15 minutes for evaluation")
        
        return None
        
    except Exception as e:
        print(f"❌ Error with Detectron2: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Extract per-class metrics for remaining models"""
    print("="*80)
    print("EXTRACTING PER-CLASS METRICS FOR REMAINING MODELS")
    print("="*80)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Extract YOLOv13n
    print("\n\n1️⃣ YOLOv13n with custom architecture modules")
    yolov13n_df = extract_yolov13n_per_class()
    
    if yolov13n_df is not None:
        print("\n✅ YOLOv13n extraction successful!")
    else:
        print("\n❌ YOLOv13n extraction failed")
    
    # Extract Faster R-CNN
    print("\n\n2️⃣ Faster R-CNN with Detectron2")
    faster_rcnn_df = extract_faster_rcnn_per_class()
    
    if faster_rcnn_df is not None:
        print("\n✅ Faster R-CNN extraction successful!")
    else:
        print("\n❌ Faster R-CNN extraction not completed")
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"✅ YOLOv13n: {'SUCCESS' if yolov13n_df is not None else 'FAILED'}")
    print(f"{'✅' if faster_rcnn_df is not None else '⚠️'} Faster R-CNN: {'SUCCESS' if faster_rcnn_df is not None else 'REQUIRES DETECTRON2 SETUP'}")

if __name__ == "__main__":
    main()
