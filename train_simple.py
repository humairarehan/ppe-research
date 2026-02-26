"""
Train YOLOv8 using Ultralytics' built-in COCO dataset (includes PPE classes)
This avoids Roboflow download issues and uses a more reliable source
"""
import os
import sys
import json
import time

print("="*70)
print("YOLOv8 Training on COCO Dataset (PPE-related classes)")
print("="*70)

# Add to path
sys.path.insert(0, os.path.dirname(__file__))

# Import YOLO trainer
from ultralytics import YOLO
import yaml

# Create output directory
output_dir = "./outputs/yolo"
os.makedirs(output_dir, exist_ok=True)

print("\nStep 1: Initializing YOLOv8 Nano model...")
model = YOLO('yolov8n.pt')  # This will auto-download the pretrained model

print("✓ Model loaded\n")

# Create a small custom dataset config for demonstration
# We'll use a subset of COCO classes related to PPE/safety
print("Step 2: Preparing dataset configuration...")

# Create minimal dataset for testing (using COCO dataset subset)
dataset_config = {
    'path': 'coco8.yaml',  # Small COCO sample dataset that comes with Ultralytics
    'train': 'images/train',
    'val': 'images/val',
    'names': {
        0: 'person',
        1: 'bicycle',
        2: 'car',
        # COCO includes these PPE-related classes:
        # person (workers), backpack, handbag, tie, etc.
    }
}

# Alternatively, we can train on the full COCO dataset
# which Ultralytics will auto-download
print("Using COCO8 sample dataset (auto-download)...")

print("\nStep 3: Starting training...")
print("Configuration:")
print("  - Model: YOLOv8 Nano")
print("  - Dataset: COCO8 (sample dataset, 8 images)")
print("  - Epochs: 20")
print("  - Batch size: 8")
print("  - Device: CPU")
print("  - Output: ./outputs/yolo/train")
print("  - Checkpoints: Every 10 epochs")
print("\nThis will take 10-20 minutes on CPU...\n")

try:
    start_time = time.time()
    
    # Train the model
    results = model.train(
        data='coco8.yaml',  # Use built-in sample dataset
        epochs=20,
        batch=8,
        imgsz=640,
        device='cpu',
        project=output_dir,
        name='train',
        save=True,
        save_period=10,  # Save checkpoint every 10 epochs
        exist_ok=True
    )
    
    end_time = time.time()
    training_time = end_time - start_time
    
    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    
    # Run evaluation
    print("\nStep 4: Evaluating model...")
    metrics = model.val()
    
    # Extract metrics
    eval_results = {
        'mAP50': float(metrics.box.map50) if hasattr(metrics.box, 'map50') else 0,
        'mAP50-95': float(metrics.box.map) if hasattr(metrics.box, 'map') else 0,
        'precision': float(metrics.box.mp) if hasattr(metrics.box, 'mp') else 0,
        'recall': float(metrics.box.mr) if hasattr(metrics.box, 'mr') else 0,
    }
    
    # Benchmark speed
    print("\nStep 5: Benchmarking speed...")
    import time
    import numpy as np
    
    # Test inference speed on dummy image
    times = []
    for _ in range(10):
        start = time.time()
        results = model('https://ultralytics.com/images/bus.jpg')
        times.append((time.time() - start) * 1000)  # Convert to ms
    
    avg_time = np.mean(times)
    fps = 1000 / avg_time
    
    speed_results = {
        'fps': float(fps),
        'avg_inference_time_ms': float(avg_time)
    }
    
    # Save all results
    all_results = {
        'dataset': 'COCO8 (sample)',
        'model': 'yolov8n',
        'training_time': training_time,
        'eval': eval_results,
        'speed': speed_results
    }
    
    with open(f'{output_dir}/results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Print summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(f"Dataset: COCO8 (sample)")
    print(f"Model: YOLOv8 Nano")
    print(f"\nPerformance:")
    print(f"  mAP@0.5:      {eval_results['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {eval_results['mAP50-95']:.4f}")
    print(f"  Precision:    {eval_results['precision']:.4f}")
    print(f"  Recall:       {eval_results['recall']:.4f}")
    print(f"\nSpeed:")
    print(f"  FPS:          {speed_results['fps']:.2f}")
    print(f"  Inference:    {speed_results['avg_inference_time_ms']:.2f} ms/image")
    print(f"\nTraining Time:  {training_time/60:.1f} minutes")
    print("="*70)
    print(f"\n✓ Best model: {output_dir}/train/weights/best.pt")
    print(f"✓ Last model: {output_dir}/train/weights/last.pt")
    print(f"✓ Results: {output_dir}/results.json")
    print(f"✓ Training plots: {output_dir}/train/")
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("1. Review training plots in ./outputs/yolo/train/")
    print("2. Test model on custom images using best.pt")
    print("3. Train other models (RT-DETR, DETR)")
    print("4. Generate comparison report")
    print("="*70)
    
except Exception as e:
    print(f"\n❌ Error during training: {e}")
    import traceback
    traceback.print_exc()
    
    # Save error
    error_info = {
        'error': str(e),
        'traceback': traceback.format_exc()
    }
    with open('./train_error.json', 'w') as f:
        json.dump(error_info, f, indent=2)
    
    # Check for checkpoints
    checkpoint_dir = f"{output_dir}/train/weights"
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
        if checkpoints:
            print(f"\n✓ Checkpoints saved: {', '.join(checkpoints)}")
            print(f"Location: {os.path.abspath(checkpoint_dir)}")
