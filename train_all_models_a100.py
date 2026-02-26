"""
Train All Models on RunPod A100 GPU
Optimized batch sizes and configurations for A100
"""
import os
import sys
import time
import json
from pathlib import Path
from datetime import datetime

def check_gpu():
    """Verify GPU availability"""
    import torch
    
    print("="*70)
    print("GPU Check")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("❌ CUDA not available!")
        return False
    
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    
    print(f"✓ GPU: {gpu_name}")
    print(f"✓ Memory: {gpu_memory:.1f} GB")
    print(f"✓ CUDA Version: {torch.version.cuda}")
    print()
    
    return True


def find_dataset():
    """Find dataset location"""
    possible_paths = [
        "datasets/ppe_dataset/data.yaml",
        "datasets/ppe_optimized/data.yaml",
        "/workspace/ppe_detection/datasets/ppe_dataset/data.yaml",
        "../datasets/ppe_dataset/data.yaml",
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            print(f"✓ Found dataset: {path}")
            return path
    
    print("❌ Dataset not found!")
    print("\nPlease run: python3 runpod_download_dataset.py")
    return None


def train_yolo_model(model_name, data_yaml, epochs=50, batch=64, imgsz=640):
    """Train YOLO model (YOLOv8/v11/v13)"""
    from ultralytics import YOLO
    
    print("\n" + "="*70)
    print(f"Training {model_name.upper()}")
    print("="*70)
    print(f"Epochs: {epochs} | Batch: {batch} | Image Size: {imgsz}")
    print()
    
    start_time = time.time()
    
    try:
        # Load model
        model = YOLO(f'{model_name}.pt')
        
        # Train
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=0,
            project=f'outputs/{model_name}',
            name='train',
            save=True,
            save_period=10,
            patience=20,
            exist_ok=True,
            plots=True,
            verbose=True,
            workers=8,  # A100 can handle more workers
            cache=False,  # Don't cache to save memory for larger batches
        )
        
        # Evaluate
        metrics = model.val()
        
        training_time = time.time() - start_time
        
        return {
            'model': model_name,
            'status': 'success',
            'training_time_seconds': training_time,
            'training_time_hours': training_time / 3600,
            'epochs': epochs,
            'batch_size': batch,
            'imgsz': imgsz,
            'map50': float(metrics.box.map50),
            'map50_95': float(metrics.box.map),
            'precision': float(metrics.box.mp),
            'recall': float(metrics.box.mr),
            'best_weights': str(Path(f'outputs/{model_name}/train/weights/best.pt').absolute())
        }
        
    except Exception as e:
        print(f"❌ Error training {model_name}: {e}")
        return {
            'model': model_name,
            'status': 'failed',
            'error': str(e)
        }


def train_rtdetr_model(data_yaml, epochs=50, batch=32, imgsz=640):
    """Train RT-DETR model"""
    from ultralytics import RTDETR
    
    print("\n" + "="*70)
    print("Training RT-DETR-L")
    print("="*70)
    print(f"Epochs: {epochs} | Batch: {batch} | Image Size: {imgsz}")
    print()
    
    start_time = time.time()
    
    try:
        # Load model
        model = RTDETR('rtdetr-l.pt')
        
        # Train
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=0,
            project='outputs/rtdetr',
            name='train',
            save=True,
            save_period=10,
            patience=20,
            exist_ok=True,
            plots=True,
            verbose=True,
            workers=8,
            cache=False,
        )
        
        # Evaluate
        metrics = model.val()
        
        training_time = time.time() - start_time
        
        return {
            'model': 'rtdetr-l',
            'status': 'success',
            'training_time_seconds': training_time,
            'training_time_hours': training_time / 3600,
            'epochs': epochs,
            'batch_size': batch,
            'imgsz': imgsz,
            'map50': float(metrics.box.map50),
            'map50_95': float(metrics.box.map),
            'precision': float(metrics.box.mp),
            'recall': float(metrics.box.mr),
            'best_weights': str(Path('outputs/rtdetr/train/weights/best.pt').absolute())
        }
        
    except Exception as e:
        print(f"❌ Error training RT-DETR: {e}")
        return {
            'model': 'rtdetr-l',
            'status': 'failed',
            'error': str(e)
        }


def save_results(results):
    """Save training results"""
    os.makedirs('results', exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'results/training_results_a100_{timestamp}.json'
    
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved: {filename}")
    
    # Print summary
    print("\n" + "="*70)
    print("Training Summary")
    print("="*70)
    
    for result in results['models']:
        print(f"\n{result['model'].upper()}")
        print("-" * 70)
        
        if result['status'] == 'success':
            print(f"✅ Status: Success")
            print(f"⏱️  Time: {result['training_time_hours']:.2f} hours")
            print(f"📊 mAP@0.5: {result['map50']:.4f}")
            print(f"📊 mAP@0.5:0.95: {result['map50_95']:.4f}")
            print(f"🎯 Precision: {result['precision']:.4f} | Recall: {result['recall']:.4f}")
            print(f"📁 Weights: {result['best_weights']}")
        else:
            print(f"❌ Status: Failed")
            print(f"Error: {result.get('error', 'Unknown error')}")


def main():
    print("\n" + "="*70)
    print("Train All Models on A100 GPU")
    print("Optimized for RunPod A100 40GB/80GB")
    print("="*70)
    print()
    
    # Check GPU
    if not check_gpu():
        sys.exit(1)
    
    # Find dataset
    data_yaml = find_dataset()
    if not data_yaml:
        sys.exit(1)
    
    # Training configuration
    print("\nTraining Configuration:")
    print("-" * 70)
    print("Models: YOLOv8n, YOLOv11n, YOLOv13n, RT-DETR-l")
    print("Epochs: 50 (YOLO), 50 (RT-DETR)")
    print("Batch Sizes: 64 (YOLO), 32 (RT-DETR)")
    print("Image Size: 640x640")
    print("Estimated Total Time: 12-16 hours")
    print()
    
    response = input("Start training? (y/N): ").strip().lower()
    if response != 'y':
        print("Training cancelled.")
        return
    
    # Train models
    results = {
        'timestamp': datetime.now().isoformat(),
        'gpu': 'A100',
        'dataset': data_yaml,
        'models': []
    }
    
    total_start = time.time()
    
    # 1. YOLOv8n
    print("\n" + "="*70)
    print("1/3: Training YOLOv8n")
    print("="*70)
    result = train_yolo_model('yolov8n', data_yaml, epochs=50, batch=64)
    results['models'].append(result)
    
    # 2. YOLOv13n (Removed YOLOv11n to save time)
    print("\n" + "="*70)
    print("2/3: Training YOLOv13n")
    print("="*70)
    result = train_yolo_model('yolov13n', data_yaml, epochs=50, batch=64)
    results['models'].append(result)
    
    # 3. RT-DETR
    print("\n" + "="*70)
    print("3/4: Training RT-DETR-l")
    print("="*70)
    result = train_rtdetr_model(data_yaml, epochs=50, batch=32)
    results['models'].append(result)
    
    # 4. Faster R-CNN (optional, comment out if not needed)
    # print("\n" + "="*70)
    # print("4/4: Training Faster R-CNN")
    # print("="*70)
    # result = train_faster_rcnn_model(data_yaml, epochs=50, batch=16)
    # results['models'].append(result)
    
    total_time = time.time() - total_start
    results['total_training_time_hours'] = total_time / 3600
    
    # Save and display results
    save_results(results)
    
    print("\n" + "="*70)
    print("All Training Complete!")
    print("="*70)
    print(f"Total Time: {total_time / 3600:.2f} hours")
    print()
    print("Training Summary:")
    print("✓ YOLOv8n: 50 epochs, batch=64")
    print("✓ YOLOv13n: 50 epochs, batch=64")
    print("✓ RT-DETR-l: 50 epochs, batch=32")
    print("(YOLOv11n removed to save ~3 hours)")
    print()
    print("Expected Time: 11-13 hours (vs 14-16h with YOLOv11n)")
    print("Expected Cost: $15-20 (vs $20-30 with YOLOv11n)")
    print()
    print("Next Steps:")
    print("1. Download results: tar -czf results.tar.gz outputs/ results/")
    print("2. Transfer to local: scp -P XXXXX results.tar.gz user@local:~/")
    print("3. Stop RunPod pod to save costs")
    print()


if __name__ == "__main__":
    main()
