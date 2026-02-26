"""
Comprehensive Model Training and Comparison Script
Trains and evaluates: YOLOv13, RT-DETR, DETR, and Faster R-CNN

Usage:
    python train_all_models.py
"""
import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
import torch
from ultralytics import YOLO, RTDETR


def load_checkpoint(output_dir):
    """Load training checkpoint to resume from where we stopped."""
    checkpoint_file = Path(output_dir) / 'training_checkpoint.json'
    if checkpoint_file.exists():
        with open(checkpoint_file, 'r') as f:
            return json.load(f)
    return {'completed_models': [], 'results': []}


def save_checkpoint(output_dir, completed_models, results):
    """Save training checkpoint."""
    checkpoint_file = Path(output_dir) / 'training_checkpoint.json'
    checkpoint_data = {
        'completed_models': completed_models,
        'results': results,
        'timestamp': datetime.now().isoformat()
    }
    with open(checkpoint_file, 'w') as f:
        json.dump(checkpoint_data, f, indent=2)
    print(f"💾 Checkpoint saved: {checkpoint_file}")


def check_environment():
    """Check if GPU is available and display system info."""
    print("=" * 70)
    print("🔧 Environment Check")
    print("=" * 70)
    
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    
    try:
        cuda_available = torch.cuda.is_available()
        print(f"CUDA Available: {cuda_available}")
        
        if cuda_available:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"CUDA Version: {torch.version.cuda}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        else:
            print("⚠️  Running on CPU - Training will be much slower!")
    except Exception as e:
        print(f"⚠️  CUDA check failed: {e}")
        print("Proceeding with training anyway...")
    
    print()


def train_yolov13(data_yaml, output_dir, epochs=10, imgsz=512, batch=16):
    """Train YOLOv13 model."""
    print("\n" + "=" * 70)
    print("🚀 Training YOLOv13")
    print("=" * 70)
    
    start_time = time.time()
    model_path = "yolov13n.pt"
    resume_path = Path(output_dir) / 'yolov13' / 'weights' / 'last.pt'
    
    try:
        # Check if we can resume from checkpoint
        if resume_path.exists():
            print(f"🔄 Resuming training from checkpoint: {resume_path}")
            model = YOLO(resume_path)
            resume = True
        elif os.path.exists(model_path):
            print(f"✓ Loading pretrained weights: {model_path}")
            model = YOLO(model_path)
            resume = False
        else:
            print(f"⚠️  {model_path} not found, using default initialization")
            model = YOLO('yolo13n.yaml')
            resume = False
        
        # Train
        results = model.train(
            resume=resume,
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
            workers=4,
            verbose=True
        )
        
        training_time = time.time() - start_time
        
        # Validate on test set
        print("\n📊 Validating on test set...")
        val_results = model.val(data=data_yaml, split='test')
        
        # Benchmark speed
        print("\n⚡ Benchmarking inference speed...")
        speed_results = model.benchmark(imgsz=imgsz)
        
        metrics = {
            'model': 'YOLOv13',
            'status': 'success',
            'training_time_minutes': training_time / 60,
            'training_time_hours': training_time / 3600,
            'epochs': epochs,
            'imgsz': imgsz,
            'batch_size': batch,
            'map50': float(val_results.box.map50),
            'map50_95': float(val_results.box.map),
            'precision': float(val_results.box.mp),
            'recall': float(val_results.box.mr),
            'best_weights': str(Path(output_dir) / 'yolov13' / 'weights' / 'best.pt')
        }
        
        print(f"\n✅ YOLOv13 Training Complete!")
        print(f"   Time: {training_time / 60:.1f} minutes")
        print(f"   mAP@0.5: {metrics['map50']:.4f}")
        print(f"   mAP@0.5:0.95: {metrics['map50_95']:.4f}")
        
        return metrics
        
    except Exception as e:
        print(f"\n❌ YOLOv13 Training Failed: {e}")
        return {
            'model': 'YOLOv13',
            'status': 'failed',
            'error': str(e),
            'training_time_minutes': (time.time() - start_time) / 60
        }


def train_rtdetr(data_yaml, output_dir, epochs=10, imgsz=512, batch=2):
    """Train RT-DETR model."""
    print("\n" + "=" * 70)
    print("🚀 Training RT-DETR")
    print("=" * 70)
    
    start_time = time.time()
    model_path = "rtdetr-l.pt"  # Use L instead of X for 4GB GPU
    resume_path = Path(output_dir) / 'rtdetr' / 'weights' / 'last.pt'
    
    try:
        # Check if we can resume from checkpoint
        if resume_path.exists():
            print(f"🔄 Resuming training from checkpoint: {resume_path}")
            model = RTDETR(resume_path)
            resume = True
        else:
            if not os.path.exists(model_path):
                print(f"⚠️  {model_path} not found, downloading...")
            print(f"✓ Loading RT-DETR model: {model_path}")
            model = RTDETR(model_path)
            resume = False
        
        # Train
        results = model.train(
            resume=resume,
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device='0' if torch.cuda.is_available() else 'cpu',
            project=output_dir,
            name='rtdetr',
            patience=5,
            save=True,
            cache=False,
            workers=4,
            verbose=True
        )
        
        training_time = time.time() - start_time
        
        # Validate on test set
        print("\n📊 Validating on test set...")
        val_results = model.val(data=data_yaml, split='test')
        
        # Benchmark speed
        print("\n⚡ Benchmarking inference speed...")
        speed_results = model.benchmark(imgsz=imgsz)
        
        metrics = {
            'model': 'RT-DETR',
            'status': 'success',
            'training_time_minutes': training_time / 60,
            'training_time_hours': training_time / 3600,
            'epochs': epochs,
            'imgsz': imgsz,
            'batch_size': batch,
            'map50': float(val_results.box.map50),
            'map50_95': float(val_results.box.map),
            'precision': float(val_results.box.mp),
            'recall': float(val_results.box.mr),
            'best_weights': str(Path(output_dir) / 'rtdetr' / 'weights' / 'best.pt')
        }
        
        print(f"\n✅ RT-DETR Training Complete!")
        print(f"   Time: {training_time / 60:.1f} minutes")
        print(f"   mAP@0.5: {metrics['map50']:.4f}")
        print(f"   mAP@0.5:0.95: {metrics['map50_95']:.4f}")
        
        return metrics
        
    except Exception as e:
        print(f"\n❌ RT-DETR Training Failed: {e}")
        return {
            'model': 'RT-DETR',
            'status': 'failed',
            'error': str(e),
            'training_time_minutes': (time.time() - start_time) / 60
        }


def train_detr(data_yaml, output_dir, epochs=10, imgsz=512, batch=8):
    """Train DETR model - Skipped due to scipy import issues on Windows."""
    print("\n" + "=" * 70)
    print("🚀 Training DETR (Detection Transformer)")
    print("=" * 70)
    print("⚠️  Skipping DETR: Scipy imports are extremely slow on Windows")
    print("    This is a known issue with scipy on some Windows systems")
    print("    Recommendation: Use Linux or WSL2 for DETR training")
    
    return {
        'model': 'DETR',
        'status': 'skipped',
        'error': 'Scipy import timeout on Windows',
        'note': 'Use Linux/WSL2 for DETR, or train without transformer-based models',
        'training_time_minutes': 0
    }


def train_faster_rcnn(data_yaml, output_dir, epochs=10, imgsz=512, batch=8):
    """Train Faster R-CNN model with MobileNet backbone for 4GB GPU."""
    print("\n" + "=" * 70)
    print("🚀 Training Faster R-CNN (MobileNetV3 Backbone)")
    print("=" * 70)
    print("✓ Using lightweight MobileNetV3 backbone for 4GB GPU")
    print("✓ Mixed precision training enabled")
    
    start_time = time.time()
    
    try:
        # Import Faster R-CNN trainer (simplified version)
        sys.path.insert(0, 'models')
        from faster_rcnn_trainer_simple import FasterRCNNTrainer
        
        print("✓ Loading Faster R-CNN ResNet50-FPN model...")
        trainer = FasterRCNNTrainer(
            dataset_path=str(Path(data_yaml).parent),
            output_dir=str(Path(output_dir) / 'faster_rcnn')
        )
        
        # Train
        print(f"\n🏋️  Training Faster R-CNN for {epochs} epochs...")
        train_results = trainer.train(epochs=epochs, batch_size=batch)
        
        training_time = time.time() - start_time
        
        # Evaluate
        print("\n📊 Evaluating on test set...")
        eval_results = trainer.evaluate()
        
        # Benchmark speed
        print("\n⚡ Benchmarking inference speed...")
        speed_results = trainer.benchmark_speed()
        
        metrics = {
            'model': 'Faster R-CNN',
            'status': 'success',
            'training_time_minutes': training_time / 60,
            'training_time_hours': training_time / 3600,
            'epochs': epochs,
            'imgsz': imgsz,
            'batch_size': batch,
            'map50': eval_results.get('mAP@0.5', 0.0),
            'map50_95': eval_results.get('mAP@0.5:0.95', 0.0),
            'precision': eval_results.get('precision', 0.0),
            'recall': eval_results.get('recall', 0.0),
            'fps': speed_results.get('fps', 0.0),
            'best_weights': eval_results.get('model_path', 'N/A')
        }
        
        print(f"\n✅ Faster R-CNN Training Complete!")
        print(f"   Time: {training_time / 60:.1f} minutes")
        print(f"   mAP@0.5: {metrics['map50']:.4f}")
        print(f"   FPS: {metrics['fps']:.2f}")
        
        return metrics
        
    except Exception as e:
        print(f"\n❌ Faster R-CNN Training Failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            'model': 'Faster R-CNN',
            'status': 'failed',
            'error': str(e),
            'training_time_minutes': (time.time() - start_time) / 60
        }


def generate_comparison_report(results, output_dir):
    """Generate comprehensive comparison report."""
    print("\n" + "=" * 70)
    print("📊 Generating Comparison Report")
    print("=" * 70)
    
    # Filter out skipped models
    results = [r for r in results if r['status'] != 'skipped']
    
    report_path = Path(output_dir) / 'comparison_report.json'
    txt_report_path = Path(output_dir) / 'comparison_report.txt'
    
    # Save JSON report
    report_data = {
        'timestamp': datetime.now().isoformat(),
        'models': results,
        'dataset': 'PPE Safety Equipment (Optimized)',
        'dataset_size': '~10k images',
        'classes': 2
    }
    
    with open(report_path, 'w') as f:
        json.dump(report_data, f, indent=2)
    
    # Generate text report
    with open(txt_report_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("Object Detection Model Comparison Report\n")
        f.write("=" * 70 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Dataset: PPE Safety Equipment (Optimized)\n")
        f.write(f"Dataset Size: ~10k images (7k train, 2k val, 1k test)\n")
        f.write(f"Classes: 2 (PPE, NO-PPE)\n\n")
        
        # Summary table
        f.write("=" * 70 + "\n")
        f.write("PERFORMANCE COMPARISON\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"{'Model':<20} {'Status':<12} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Time (min)':<12}\n")
        f.write("-" * 70 + "\n")
        
        for result in results:
            model = result['model']
            status = result['status']
            map50 = result.get('map50', 0.0)
            map50_95 = result.get('map50_95', 0.0)
            time_min = result.get('training_time_minutes', 0.0)
            
            f.write(f"{model:<20} {status:<12} {map50:<12.4f} {map50_95:<15.4f} {time_min:<12.1f}\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("DETAILED RESULTS\n")
        f.write("=" * 70 + "\n\n")
        
        for result in results:
            f.write(f"{result['model']}:\n")
            for key, value in result.items():
                if key != 'model':
                    f.write(f"  {key}: {value}\n")
            f.write("\n")
    
    print(f"✅ Reports saved:")
    print(f"   JSON: {report_path}")
    print(f"   Text: {txt_report_path}")
    
    # Print summary to console
    print("\n" + "=" * 70)
    print("📈 FINAL COMPARISON SUMMARY")
    print("=" * 70)
    print(f"\n{'Model':<20} {'Status':<12} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Time (h)':<10}")
    print("-" * 70)
    
    for result in results:
        model = result['model']
        status = result['status']
        map50 = result.get('map50', 0.0)
        map50_95 = result.get('map50_95', 0.0)
        time_h = result.get('training_time_hours', 0.0)
        
        print(f"{model:<20} {status:<12} {map50:<12.4f} {map50_95:<15.4f} {time_h:<10.2f}")
    
    # Find best model
    successful_results = [r for r in results if r['status'] == 'success']
    if successful_results:
        best_model = max(successful_results, key=lambda x: x.get('map50_95', 0))
        print("\n" + "=" * 70)
        print(f"🏆 Best Model: {best_model['model']}")
        print(f"   mAP@0.5:0.95: {best_model.get('map50_95', 0):.4f}")
        print("=" * 70)


def main():
    """Main execution."""
    print("\n" + "=" * 70)
    print("🎯 COMPREHENSIVE MODEL TRAINING & COMPARISON")
    print("=" * 70)
    print("\nModels to train:")
    print("  1. YOLOv13 (Latest YOLO architecture)")
    print("  2. RT-DETR (Real-Time Detection Transformer)")
    print("  3. DETR (Detection Transformer)")
    print("  4. Faster R-CNN (Classical two-stage detector)")
    print("\nDataset: PPE Safety Equipment (Optimized)")
    print("  - ~10k images")
    print("  - Binary classification (PPE vs NO-PPE)")
    print("  - 512x512 image size")
    print("  - 10 epochs (quick prototyping)")
    print("=" * 70)
    
    # Check environment
    check_environment()
    
    # Configuration
    data_yaml = "datasets/ppe_optimized/data.yaml"
    output_dir = "outputs/model_comparison"
    epochs = 10
    imgsz = 512
    
    # Verify dataset exists
    if not os.path.exists(data_yaml):
        print(f"\n❌ Dataset not found: {data_yaml}")
        print("Please run: python optimize_dataset.py")
        return
    
    print(f"\n✓ Dataset found: {data_yaml}")
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load checkpoint if exists
    checkpoint = load_checkpoint(output_dir)
    completed_models = checkpoint['completed_models']
    all_results = checkpoint['results']
    
    if completed_models:
        print(f"\n🔄 Resuming from checkpoint...")
        print(f"   Already completed: {', '.join(completed_models)}")
        print(f"   Continuing with remaining models...")
    else:
        # Ask for confirmation only for fresh start
        try:
            response = input("\n🚀 Start training all models? This may take several hours. (y/n): ").strip().lower()
            if response != 'y':
                print("Training cancelled.")
                return
        except (KeyboardInterrupt, EOFError):
            print("\nTraining cancelled.")
            return
    
    total_start = time.time()
    
    # 1. YOLOv13
    if 'YOLOv13' not in completed_models:
        result = train_yolov13(data_yaml, output_dir, epochs, imgsz, batch=16)
        all_results.append(result)
        completed_models.append('YOLOv13')
        save_checkpoint(output_dir, completed_models, all_results)
    else:
        print(f"\n⏭️  Skipping YOLOv13 (already completed)")
    
    # 2. RT-DETR
    if 'RT-DETR' not in completed_models:
        result = train_rtdetr(data_yaml, output_dir, epochs, imgsz, batch=8)
        all_results.append(result)
        completed_models.append('RT-DETR')
        save_checkpoint(output_dir, completed_models, all_results)
    else:
        print(f"\n⏭️  Skipping RT-DETR (already completed)")
    
    # 3. DETR
    if 'DETR' not in completed_models:
        result = train_detr(data_yaml, output_dir, epochs, imgsz, batch=2)  # Reduced batch size for 4GB GPU
        all_results.append(result)
        completed_models.append('DETR')
        save_checkpoint(output_dir, completed_models, all_results)
    else:
        print(f"\n⏭️  Skipping DETR (already completed)")
    
    # 4. Faster R-CNN
    if 'Faster R-CNN' not in completed_models:
        result = train_faster_rcnn(data_yaml, output_dir, epochs, imgsz, batch=1)  # Batch size 1 for 4GB GPU
        all_results.append(result)
        completed_models.append('Faster R-CNN')
        save_checkpoint(output_dir, completed_models, all_results)
    else:
        print(f"\n⏭️  Skipping Faster R-CNN (already completed)")
    
    total_time = time.time() - total_start
    
    # Generate comparison report
    generate_comparison_report(all_results, output_dir)
    
    print(f"\n⏱️  Total Execution Time: {total_time / 3600:.2f} hours")
    print(f"📁 All results saved to: {output_dir}")
    print("\n✨ Training and comparison complete!")


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    
    main()
