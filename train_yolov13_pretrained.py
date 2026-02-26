"""
Train YOLOv13-N with Pre-trained Weights (Transfer Learning)
=============================================================
This script fine-tunes the official YOLOv13 model using COCO pre-trained weights
on the PPE Safety Equipment dataset.

Model: YOLOv13-N (Nano)
Source: https://github.com/iMoonLab/yolov13
Pre-trained: COCO weights (yolov13n.pt)
Features: Hypergraph-based Adaptive Correlation Enhancement (HyperACE)
"""

import os
import sys
import json
import time
from pathlib import Path

def main():
    print("=" * 70)
    print("YOLOv13-N PPE Training - TRANSFER LEARNING (Pre-trained Weights)")
    print("=" * 70)
    print("Model: YOLOv13-N (Nano)")
    print("Pre-trained: COCO weights")
    print("Features: HyperACE, FullPAD, DS-based Blocks")
    print("=" * 70)
    print()
    
    # Set paths
    data_yaml = "d:/vizura-research/object_detection_comparison/datasets/ppe_dataset/data.yaml"
    output_dir = "./outputs/yolov13_pretrained"
    pretrained_weights = "d:/vizura-research/object_detection_comparison/yolov13n.pt"
    
    # Check dataset
    if not os.path.exists(data_yaml):
        print(f"❌ Error: Dataset not found at {data_yaml}")
        sys.exit(1)
    print(f"✓ Dataset found: {data_yaml}")
    
    # Check pre-trained weights
    if not os.path.exists(pretrained_weights):
        print(f"❌ Error: Pre-trained weights not found at {pretrained_weights}")
        print("\nDownload weights first:")
        print("  Invoke-WebRequest -Uri 'https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13n.pt' -OutFile 'yolov13n.pt'")
        sys.exit(1)
    
    file_size_mb = os.path.getsize(pretrained_weights) / (1024 * 1024)
    print(f"✓ Pre-trained weights found: {pretrained_weights} ({file_size_mb:.1f} MB)")
    print()
    
    # Import from yolov13_official directory
    sys.path.insert(0, 'd:/vizura-research/yolov13_official')
    from ultralytics import YOLO
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("Step 1: Loading YOLOv13-N with COCO pre-trained weights...")
    model = YOLO(pretrained_weights)
    print(f"✓ Model loaded with pre-trained weights (TRANSFER LEARNING)")
    print()
    
    # Training configuration
    print("Step 2: Training Configuration:")
    print("  - Model: YOLOv13-N (Nano)")
    print("  - Pre-trained: COCO weights ✓")
    print("  - Dataset: PPE Safety Equipment (43 classes)")
    print("  - Train images: 46,388")
    print("  - Valid images: 18,479")
    print("  - Test images: 13,617")
    print("  - Epochs: 50")
    print("  - Batch size: 16")
    print("  - Image size: 640x640")
    print("  - Device: GPU (CUDA)")
    print("  - Early stopping: Patience 20 epochs")
    print("  - Checkpoint interval: Every 10 epochs")
    print()
    print("Expected: MUCH BETTER performance than training from scratch!")
    print("Estimated time: ~4-6 days on GPU")
    print("=" * 70)
    print()
    
    try:
        start_time = time.time()
        
        print("=" * 70)
        print("Starting Fine-Tuning...")
        print("=" * 70)
        print()
        
        results = model.train(
            data=data_yaml,
            epochs=50,
            batch=16,
            imgsz=640,
            device='cuda',
            project=output_dir,
            name='train',
            save=True,
            save_period=10,
            patience=20,
            exist_ok=True,
            plots=True,
            verbose=True,
            workers=0
        )
        
        end_time = time.time()
        training_time = end_time - start_time
        training_hours = training_time / 3600
        
        print()
        print("=" * 70)
        print("✅ Training completed successfully!")
        print("=" * 70)
        print()
        print(f"Total training time: {training_hours:.2f} hours ({training_time/60:.1f} minutes)")
        print()
        print("Results saved to:", output_dir)
        print("Best model:", os.path.join(output_dir, 'train', 'weights', 'best.pt'))
        print()
        
        # Save training summary
        summary = {
            'model': 'YOLOv13-N',
            'method': 'Transfer Learning (COCO pre-trained)',
            'dataset': 'PPE Safety Equipment (Reached PPE Data set)',
            'dataset_stats': {
                'train_images': 46388,
                'valid_images': 18479,
                'test_images': 13617,
                'num_classes': 43
            },
            'training_config': {
                'epochs': 50,
                'batch_size': 16,
                'image_size': 640,
                'device': 'cuda',
                'patience': 20,
                'pretrained_weights': 'yolov13n.pt (COCO)'
            },
            'training_time': {
                'total_seconds': training_time,
                'total_hours': training_hours,
                'total_minutes': training_time / 60
            },
            'output_dir': output_dir,
            'best_model': os.path.join(output_dir, 'train', 'weights', 'best.pt')
        }
        
        summary_file = os.path.join(output_dir, 'training_summary.json')
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Training summary: {summary_file}")
        print()
        print("=" * 70)
        print("Compare with previous results:")
        print("  - YOLOv13 from scratch: mAP50 = 45.5%")
        print("  - YOLOv11n pretrained:  mAP50 = 72.0%")
        print("  - Expected improvement: 50-100% better than from-scratch!")
        print("=" * 70)
        
    except KeyboardInterrupt:
        print("\n\n❌ Training interrupted by user")
        print("Partial results saved to:", output_dir)
        sys.exit(1)
        
    except Exception as e:
        print()
        print("=" * 70)
        print("❌ Training failed!")
        print("=" * 70)
        print(f"Error: {str(e)}")
        print()
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
