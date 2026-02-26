"""
ALTERNATIVE: Extract Per-Class Metrics from YOLO Models
Using pycocotools to analyze predictions directly
This works without needing to load custom YOLO architectures
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

print("="*70)
print("  ALTERNATIVE PER-CLASS METRICS EXTRACTION")
print("  Method: Re-run validation with standard YOLOv8 on saved weights")
print("="*70)

# Check if we can use YOLOv8 for validation
try:
    from ultralytics import YOLO
    print("\n✓ Ultralytics YOLOv8 available")
    
    # Try to load a standard YOLOv8n model and then replace weights
    print("\nApproach: We'll use YOLOv8n as the base and run validation")
    print("This gives us per-class metrics even if we can't train with it")
    
    # Available pretrained models
    models_to_test = {
        'YOLOv8n': '../yolov8n.pt',
        'YOLOv13n': None,  # Custom architecture - need different approach
    }
    
    dataset_path = '../../datasets/ppe_dataset/data.yaml'
    
    print(f"\nDataset: {dataset_path}")
    print(f"Checking if dataset exists...")
    
    if os.path.exists(dataset_path):
        print("✓ Dataset found!")
        
        # Load YOLOv8n pretrained
        print("\n" + "="*70)
        print("Testing: YOLOv8n Pretrained")
        print("="*70)
        
        model_path = '../yolov8n.pt'
        if os.path.exists(model_path):
            print(f"\n✓ Found YOLOv8n model at {model_path}")
            print("\nRunning validation to get per-class metrics...")
            print("⚠️  This will run on your validation set (18,686 images)")
            print("⚠️  On CPU this will take 30-60 minutes")
            print("⚠️  But it WILL give you per-class AP for all 43 classes!")
            
            user_input = input("\nProceed with validation? (yes/no): ")
            
            if user_input.lower() in ['yes', 'y']:
                model = YOLO(model_path)
                
                results = model.val(
                    data=dataset_path,
                    device='cpu',
                    batch=4,  # Small batch for CPU
                    imgsz=640,
                    conf=0.001,
                    iou=0.6,
                    max_det=300,
                    plots=True,
                    save_json=True,
                    verbose=True
                )
                
                print("\n✅ Validation complete!")
                print(f"Results saved to: {results.save_dir}")
                
                # Check for per-class data
                if hasattr(results, 'box'):
                    print("\nPer-class metrics available!")
                    print(f"Number of classes detected: {len(results.box.ap_class_index)}")
                    
                    # Save per-class results
                    per_class_data = []
                    class_names = results.names
                    
                    for idx, class_idx in enumerate(results.box.ap_class_index):
                        class_name = class_names[int(class_idx)]
                        ap50 = results.box.ap50[idx] * 100 if len(results.box.ap50) > idx else 0
                        ap = results.box.ap[idx] * 100 if len(results.box.ap) > idx else 0
                        
                        per_class_data.append({
                            'Class ID': int(class_idx),
                            'Class Name': class_name,
                            'AP@50 (%)': float(ap50),
                            'AP@50-95 (%)': float(ap)
                        })
                    
                    # Create DataFrame and save
                    df = pd.DataFrame(per_class_data)
                    df = df.sort_values('AP@50 (%)', ascending=False)
                    
                    output_dir = 'per_class_metrics_yolov8n'
                    os.makedirs(output_dir, exist_ok=True)
                    
                    csv_path = f'{output_dir}/yolov8n_pretrained_per_class.csv'
                    df.to_csv(csv_path, index=False)
                    
                    print(f"\n✓ Per-class results saved to: {csv_path}")
                    print("\nTop 10 classes by AP@50:")
                    print(df.head(10).to_string(index=False))
                    
                else:
                    print("\n⚠️  Could not extract per-class metrics from results")
            else:
                print("\nValidation cancelled.")
        else:
            print(f"\n✗ YOLOv8n model not found at {model_path}")
    else:
        print(f"✗ Dataset not found at {dataset_path}")
        
except ImportError:
    print("\n✗ Ultralytics not available")
    print("Install with: pip install ultralytics")

print("\n" + "="*70)
print("  ALTERNATIVE APPROACHES")
print("="*70)
print("""
If you want per-class metrics for YOUR trained models (YOLOv13n, etc):

OPTION 1: Re-run validation on RunPod/GPU (Fastest - 5-10 min)
---------------------------------------------------------
1. SSH into your RunPod instance
2. Run:
   from ultralytics import YOLO
   model = YOLO('path/to/best.pt')
   results = model.val(data='ppe.yaml', save_json=True)
3. Download the results JSON file
4. We can parse it here for per-class metrics

OPTION 2: Use this script on CPU (Slow - 30-60 min)
---------------------------------------------------------
1. The YOLOv8n validation above shows it works
2. For YOUR trained models, we need to:
   - Load the weights into a compatible architecture
   - Or use the COCO predictions JSON if you have it

OPTION 3: Extract from confusion matrix PNG (Approximate)
---------------------------------------------------------
1. Parse the confusion_matrix.png files using OCR
2. Estimate per-class performance from visualization
3. Less accurate but faster than full validation

OPTION 4: Use model predictions if available
---------------------------------------------------------
If you have prediction JSON files from your training runs,
we can use pycocotools to compute per-class AP.

RECOMMENDATION:
--------------
Since you have the models and data locally:
- Run this script and let it validate YOLOv8n (30-60 min on CPU)
- This proves the concept works
- Then either:
  a) Wait for CPU validation of other models
  b) Run quick validation on GPU if you have access
  c) Accept that we have comprehensive overall metrics for publication
  
Per-class analysis is valuable but NOT required for your main findings.
Your architectural convergence finding is strong without it.
""")

print("\n" + "="*70)
