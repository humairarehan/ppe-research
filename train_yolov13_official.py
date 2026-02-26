"""
YOLOv13 (iMoonLab Official) Training Script for PPE Dataset
=============================================================
This script trains the official YOLOv13 model with HyperACE technology
on the PPE Safety Equipment dataset.

Model: YOLOv13-N (Nano)
Source: https://github.com/iMoonLab/yolov13
Features: Hypergraph-based Adaptive Correlation Enhancement
"""

import os
from pathlib import Path

def main():
    print("=" * 70)
    print("YOLOv13 Official (iMoonLab) - PPE Safety Equipment Detection")
    print("=" * 70)
    print("Model: YOLOv13-N (Nano)")
    print("Features: HyperACE, FullPAD, DS-based Blocks")
    print("=" * 70)
    print()
    
    # Set paths
    data_yaml = "d:/vizura-research/object_detection_comparison/datasets/ppe_dataset/data.yaml"
    output_dir = "./outputs/yolov13_official"
    model_config = "d:/vizura-research/yolov13_official/ultralytics/cfg/models/v13/yolov13.yaml"
    
    # Check dataset
    if not os.path.exists(data_yaml):
        print(f"❌ Error: Dataset not found at {data_yaml}")
        return
    print(f"✓ Dataset found: {data_yaml}")
    print()
    
    # Import ultralytics from YOLOv13
    print("Step 1: Loading YOLOv13-N model configuration...")
    from ultralytics import YOLO
    
    # Check if config exists
    if not os.path.exists(model_config):
        print(f"❌ Error: Model config not found at {model_config}")
        return
    
    model = YOLO(model_config)
    print(f"✓ Model loaded from: {model_config}")
    print()
    
    # Training configuration
    print("Step 2: Starting training with optimized configuration...")
    print()
    print("Training Configuration:")
    print("  - Epochs: 20 (reduced for faster training)")
    print("  - Batch size: 16")
    print("  - Image size: 512x512 (reduced for speed)")
    print("  - Device: cuda (GPU)")
    print("  - Workers: 0 (Windows compatibility)")
    print("  - Scale: 0.5 (data augmentation)")
    print("  - Mosaic: 1.0")
    print("  - Estimated time: ~3-4 days")
    print("=" * 70)
    print()
    
    try:
        results = model.train(
            data=data_yaml,
            epochs=20,
            batch=16,
            imgsz=512,
            device='cuda',
            project=output_dir,
            name='train',
            save=True,
            save_period=10,
            patience=15,
            exist_ok=True,
            plots=True,
            verbose=True,
            workers=0,  # Windows compatibility
            scale=0.5,  # Data augmentation scale
            mosaic=1.0,  # Mosaic augmentation
            mixup=0.0,  # No mixup for nano model
            copy_paste=0.1,  # Light copy-paste augmentation
        )
        
        print()
        print("=" * 70)
        print("✅ Training completed successfully!")
        print("=" * 70)
        print()
        print("Results saved to:", output_dir)
        print("Best model:", os.path.join(output_dir, 'train', 'weights', 'best.pt'))
        print()
        
        # Save results summary
        results_file = os.path.join(output_dir, 'results.json')
        print(f"Results summary: {results_file}")
        
    except Exception as e:
        print()
        print("=" * 70)
        print("❌ Training Error")
        print("=" * 70)
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
