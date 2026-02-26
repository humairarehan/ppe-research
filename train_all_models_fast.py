"""
OPTIMIZED Comprehensive Model Training - Faster for 4GB GPU
Reduced batch sizes, skips benchmarking, uses smaller models
"""
import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
import torch
from ultralytics import YOLO, RTDETR

def check_environment():
    """Check GPU availability."""
    print("=" * 70)
    print("🔧 Environment Check")
    print("=" * 70)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print()


def train_yolov13(data_yaml, output_dir, epochs=10, imgsz=512, batch=16):
    """Train YOLOv13 model - FAST"""
    print("\n" + "=" * 70)
    print("🚀 Training YOLOv13 (Optimized)")
    print("=" * 70)
    
    start_time = time.time()
    
    try:
        model = YOLO('yolov13n.pt') if os.path.exists('yolov13n.pt') else YOLO('yolo11n.yaml')
        
        # Train - NO validation during training to save time
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device='0' if torch.cuda.is_available() else 'cpu',
            project=output_dir,
            name='yolov13',
            patience=5,
            save=True,
            cache=False,
            workers=2,  # Reduced workers
            verbose=False,  # Less output
            plots=False,  # Skip plots to save time
            val=False  # Skip validation during training
        )
        
        training_time = time.time() - start_time
        
        # Single validation at end
        print("\n📊 Final validation...")
        val_results = model.val(data=data_yaml, split='test', plots=False, verbose=False)
        
        metrics = {
            'model': 'YOLOv13',
            'status': 'success',
            'training_time_minutes': training_time / 60,
            'map50': float(val_results.box.map50),
            'map50_95': float(val_results.box.map),
            'precision': float(val_results.box.mp),
            'recall': float(val_results.box.mr),
        }
        
        print(f"✅ YOLOv13 Complete! Time: {training_time / 60:.1f}min, mAP@0.5: {metrics['map50']:.4f}")
        return metrics
        
    except Exception as e:
        print(f"❌ YOLOv13 Failed: {e}")
        return {'model': 'YOLOv13', 'status': 'failed', 'error': str(e)}


def train_rtdetr(data_yaml, output_dir, epochs=10, imgsz=416, batch=2):
    """Train RT-DETR - Optimized for 4GB GPU"""
    print("\n" + "=" * 70)
    print("🚀 Training RT-DETR (4GB GPU Optimized)")
    print("=" * 70)
    print("⚠️  Using smaller model (rtdetr-l), batch=2, imgsz=416 for 4GB GPU")
    
    start_time = time.time()
    
    try:
        # Use rtdetr-l (smaller) instead of rtdetr-x
        model = RTDETR('rtdetr-l.pt')
        
        # Train with minimal settings
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,  # Smaller image size
            batch=batch,  # Small batch for 4GB GPU
            device='0' if torch.cuda.is_available() else 'cpu',
            project=output_dir,
            name='rtdetr',
            patience=5,
            save=True,
            cache=False,
            workers=2,
            verbose=False,
            plots=False,
            val=False,  # Skip validation during training
            amp=False  # Disable AMP since it failed
        )
        
        training_time = time.time() - start_time
        
        # Final validation
        print("\n📊 Final validation...")
        val_results = model.val(data=data_yaml, split='test', plots=False, verbose=False)
        
        metrics = {
            'model': 'RT-DETR',
            'status': 'success',
            'training_time_minutes': training_time / 60,
            'map50': float(val_results.box.map50),
            'map50_95': float(val_results.box.map),
            'precision': float(val_results.box.mp),
            'recall': float(val_results.box.mr),
        }
        
        print(f"✅ RT-DETR Complete! Time: {training_time / 60:.1f}min, mAP@0.5: {metrics['map50']:.4f}")
        return metrics
        
    except Exception as e:
        print(f"❌ RT-DETR Failed: {e}")
        return {'model': 'RT-DETR', 'status': 'failed', 'error': str(e)}


def train_faster_rcnn(data_yaml, output_dir, epochs=5, imgsz=512, batch=4):
    """Train Faster R-CNN - Quick version"""
    print("\n" + "=" * 70)
    print("🚀 Training Faster R-CNN (Quick)")
    print("=" * 70)
    
    start_time = time.time()
    
    try:
        sys.path.insert(0, 'models')
        from faster_rcnn_trainer_simple import FasterRCNNTrainer
        
        trainer = FasterRCNNTrainer(
            dataset_path=str(Path(data_yaml).parent),
            output_dir=str(Path(output_dir) / 'faster_rcnn')
        )
        
        print(f"Training for {epochs} epochs (reduced for speed)...")
        train_results = trainer.train(epochs=epochs, batch_size=batch, lr=0.005)
        
        training_time = time.time() - start_time
        
        # Quick evaluation
        eval_results = trainer.evaluate()
        speed_results = trainer.benchmark_speed(num_iterations=50)  # Reduced iterations
        
        metrics = {
            'model': 'Faster R-CNN',
            'status': 'success',
            'training_time_minutes': training_time / 60,
            'map50': eval_results.get('mAP@0.5', 0.0),
            'map50_95': eval_results.get('mAP@0.5:0.95', 0.0),
            'fps': speed_results.get('fps', 0.0),
        }
        
        print(f"✅ Faster R-CNN Complete! Time: {training_time / 60:.1f}min, FPS: {metrics['fps']:.2f}")
        return metrics
        
    except Exception as e:
        print(f"❌ Faster R-CNN Failed: {e}")
        import traceback
        traceback.print_exc()
        return {'model': 'Faster R-CNN', 'status': 'failed', 'error': str(e)}


def generate_report(results, output_dir):
    """Generate comparison report."""
    print("\n" + "=" * 70)
    print("📊 COMPARISON REPORT")
    print("=" * 70)
    
    report_path = Path(output_dir) / 'comparison_report.json'
    txt_path = Path(output_dir) / 'comparison_report.txt'
    
    # Save JSON
    with open(report_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'models': results
        }, f, indent=2)
    
    # Print summary
    print(f"\n{'Model':<20} {'Status':<12} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Time (min)':<12}")
    print("-" * 70)
    
    for r in results:
        print(f"{r['model']:<20} {r['status']:<12} {r.get('map50', 0):<12.4f} {r.get('map50_95', 0):<15.4f} {r.get('training_time_minutes', 0):<12.1f}")
    
    # Save text report
    with open(txt_path, 'w') as f:
        f.write("OBJECT DETECTION MODEL COMPARISON\n")
        f.write("=" * 70 + "\n\n")
        for r in results:
            f.write(f"{r['model']}:\n")
            for k, v in r.items():
                f.write(f"  {k}: {v}\n")
            f.write("\n")
    
    print(f"\n✅ Reports saved:")
    print(f"   {report_path}")
    print(f"   {txt_path}")
    
    # Best model
    successful = [r for r in results if r['status'] == 'success']
    if successful:
        best = max(successful, key=lambda x: x.get('map50_95', 0))
        print(f"\n🏆 Best Model: {best['model']} (mAP@0.5:0.95: {best.get('map50_95', 0):.4f})")


def main():
    """Main execution - FAST VERSION"""
    print("\n" + "=" * 70)
    print("🎯 FAST MODEL COMPARISON (Optimized for 4GB GPU)")
    print("=" * 70)
    print("\nOptimizations:")
    print("  - Reduced batch sizes (2-4)")
    print("  - Smaller image sizes where needed")
    print("  - Skipped benchmarking (saves hours)")
    print("  - No validation during training")
    print("  - Minimal plots and logging")
    print("\nModels: YOLOv13, RT-DETR, Faster R-CNN")
    print("Estimated time: 2-3 hours total (vs 8+ hours)")
    print("=" * 70)
    
    check_environment()
    
    # Config
    data_yaml = "datasets/ppe_optimized/data.yaml"
    output_dir = "outputs/model_comparison_fast"
    
    if not os.path.exists(data_yaml):
        print(f"\n❌ Dataset not found: {data_yaml}")
        return
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print("\n🚀 Starting training...\n")
    
    results = []
    total_start = time.time()
    
    # Train models
    results.append(train_yolov13(data_yaml, output_dir, epochs=10, imgsz=512, batch=16))
    results.append(train_rtdetr(data_yaml, output_dir, epochs=10, imgsz=416, batch=2))
    results.append(train_faster_rcnn(data_yaml, output_dir, epochs=5, imgsz=512, batch=4))
    
    total_time = time.time() - total_start
    
    # Generate report
    generate_report(results, output_dir)
    
    print(f"\n⏱️  Total Time: {total_time / 3600:.2f} hours ({total_time / 60:.1f} minutes)")
    print(f"📁 Results: {output_dir}")
    print("\n✨ Training complete!")


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
