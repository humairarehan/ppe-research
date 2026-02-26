"""
Quick Prototype Training Script
Optimized for rapid experimentation with reduced dataset and fast training.

Settings:
- Image size: 512x512
- Epochs: 10
- Optimized dataset (5-10k images, simplified classes)
"""

import os
import time
import json
from pathlib import Path
from ultralytics import YOLO
import torch


def train_yolo_model(
    model_name='yolov8n',
    data_yaml='datasets/ppe_optimized/data.yaml',
    epochs=10,
    imgsz=512,
    batch=16,
    device='0',  # '0' for GPU, 'cpu' for CPU
    project='outputs/quick_prototype',
    name='experiment'
):
    """
    Train a YOLO model with optimized settings for rapid prototyping.
    
    Args:
        model_name: Model variant (yolov8n, yolov11n, yolov13n, etc.)
        data_yaml: Path to dataset configuration
        epochs: Number of training epochs
        imgsz: Image size for training
        batch: Batch size
        device: Device to use ('0' for GPU, 'cpu' for CPU)
        project: Project directory
        name: Experiment name
    """
    
    print("=" * 70)
    print(f"🚀 Quick Prototype Training: {model_name}")
    print("=" * 70)
    
    # Check if GPU is available
    if device == '0' and not torch.cuda.is_available():
        print("⚠️  GPU not available, switching to CPU")
        device = 'cpu'
    
    print(f"\n📊 Configuration:")
    print(f"  Model: {model_name}")
    print(f"  Dataset: {data_yaml}")
    print(f"  Image Size: {imgsz}x{imgsz}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch}")
    print(f"  Device: {device}")
    
    # Initialize model
    model_path = f"{model_name}.pt"
    if not os.path.exists(model_path):
        print(f"\n⚠️  Pre-trained weights not found: {model_path}")
        print("Using default initialization...")
        model = YOLO(f"{model_name}.yaml")
    else:
        print(f"\n✓ Loading pre-trained weights: {model_path}")
        model = YOLO(model_path)
    
    # Start training
    print(f"\n🏋️  Starting training...")
    start_time = time.time()
    
    try:
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=project,
            name=name,
            patience=5,  # Early stopping patience
            save=True,
            save_period=5,  # Save checkpoint every 5 epochs
            cache=False,  # Don't cache images (saves memory)
            workers=4,
            verbose=True,
            plots=True
        )
        
        training_time = time.time() - start_time
        
        # Get metrics
        metrics = {
            'model': model_name,
            'epochs_completed': epochs,
            'training_time_hours': training_time / 3600,
            'training_time_minutes': training_time / 60,
            'imgsz': imgsz,
            'batch_size': batch,
            'device': device,
            'status': 'success'
        }
        
        # Add results if available
        if hasattr(results, 'results_dict'):
            metrics.update(results.results_dict)
        
        # Save training info
        output_dir = Path(project) / name
        with open(output_dir / 'training_info.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print("\n" + "=" * 70)
        print("✅ Training Complete!")
        print("=" * 70)
        print(f"⏱️  Training Time: {training_time / 60:.2f} minutes")
        print(f"📁 Output Directory: {output_dir}")
        print(f"🎯 Best Model: {output_dir / 'weights' / 'best.pt'}")
        
        return results, metrics
        
    except Exception as e:
        training_time = time.time() - start_time
        
        print("\n" + "=" * 70)
        print("❌ Training Failed!")
        print("=" * 70)
        print(f"Error: {str(e)}")
        
        # Save error info
        error_info = {
            'model': model_name,
            'error': str(e),
            'training_time_minutes': training_time / 60,
            'status': 'failed'
        }
        
        output_dir = Path(project) / name
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / 'training_error.json', 'w') as f:
            json.dump(error_info, f, indent=2)
        
        raise


def validate_model(
    model_path,
    data_yaml='datasets/ppe_optimized/data.yaml',
    imgsz=512,
    batch=16,
    device='0'
):
    """
    Validate a trained model on the test set.
    
    Args:
        model_path: Path to trained model weights
        data_yaml: Path to dataset configuration
        imgsz: Image size for validation
        batch: Batch size
        device: Device to use
    """
    
    print("\n" + "=" * 70)
    print("🔍 Model Validation")
    print("=" * 70)
    
    if not torch.cuda.is_available() and device == '0':
        device = 'cpu'
    
    model = YOLO(model_path)
    
    print(f"\n📊 Validating: {model_path}")
    print(f"  Image Size: {imgsz}x{imgsz}")
    print(f"  Device: {device}")
    
    results = model.val(
        data=data_yaml,
        imgsz=imgsz,
        batch=batch,
        device=device,
        split='test'
    )
    
    print("\n📈 Validation Results:")
    print(f"  mAP@0.5: {results.box.map50:.4f}")
    print(f"  mAP@0.5:0.95: {results.box.map:.4f}")
    print(f"  Precision: {results.box.mp:.4f}")
    print(f"  Recall: {results.box.mr:.4f}")
    
    return results


def benchmark_speed(
    model_path,
    imgsz=512,
    device='0'
):
    """
    Benchmark model inference speed.
    
    Args:
        model_path: Path to trained model weights
        imgsz: Image size for benchmarking
        device: Device to use
    """
    
    print("\n" + "=" * 70)
    print("⚡ Speed Benchmark")
    print("=" * 70)
    
    if not torch.cuda.is_available() and device == '0':
        device = 'cpu'
    
    model = YOLO(model_path)
    
    # Benchmark
    results = model.benchmark(
        imgsz=imgsz,
        device=device,
        verbose=True
    )
    
    return results


def main():
    """Main execution with user menu."""
    
    print("=" * 70)
    print("🚀 Quick Prototype Training Menu")
    print("=" * 70)
    print("\nOptimized Settings:")
    print("  - Dataset: 10k images (optimized)")
    print("  - Image Size: 512x512")
    print("  - Epochs: 10")
    print("  - Fast iteration for research")
    
    print("\n📋 Available Models:")
    print("  1. YOLOv8n (Nano - Fastest)")
    print("  2. YOLOv11n (Latest Ultralytics)")
    print("  3. YOLOv13n (Experimental)")
    print("  4. Train All Models")
    print("  5. Validate Existing Model")
    
    choice = input("\nSelect option [1-5]: ").strip()
    
    # Check if optimized dataset exists
    data_yaml = "datasets/ppe_optimized/data.yaml"
    if not os.path.exists(data_yaml):
        print("\n⚠️  Optimized dataset not found!")
        print("Please run: python optimize_dataset.py")
        return
    
    if choice == "1":
        train_yolo_model(
            model_name='yolov8n',
            name='yolov8n_quick',
            epochs=10,
            imgsz=512
        )
    
    elif choice == "2":
        train_yolo_model(
            model_name='yolo11n',
            name='yolo11n_quick',
            epochs=10,
            imgsz=512
        )
    
    elif choice == "3":
        train_yolo_model(
            model_name='yolov13n',
            name='yolov13n_quick',
            epochs=10,
            imgsz=512
        )
    
    elif choice == "4":
        print("\n🔄 Training all models sequentially...\n")
        
        models = ['yolov8n', 'yolo11n', 'yolov13n']
        results_summary = []
        
        for model_name in models:
            try:
                _, metrics = train_yolo_model(
                    model_name=model_name,
                    name=f'{model_name}_quick',
                    epochs=10,
                    imgsz=512
                )
                results_summary.append(metrics)
            except Exception as e:
                print(f"\n❌ Failed to train {model_name}: {e}")
                continue
        
        # Print summary
        print("\n" + "=" * 70)
        print("📊 Training Summary")
        print("=" * 70)
        for metrics in results_summary:
            print(f"\n{metrics['model']}:")
            print(f"  Time: {metrics['training_time_minutes']:.1f} min")
            print(f"  Status: {metrics['status']}")
    
    elif choice == "5":
        model_path = input("\nEnter model path: ").strip()
        if os.path.exists(model_path):
            validate_model(model_path)
            benchmark_speed(model_path)
        else:
            print(f"❌ Model not found: {model_path}")
    
    else:
        print("❌ Invalid choice")


if __name__ == '__main__':
    # Prevent multiprocessing issues on Windows
    import multiprocessing
    multiprocessing.freeze_support()
    
    main()
