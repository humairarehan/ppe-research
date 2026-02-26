"""
Train YOLOv8 on the PPE Safety Equipment Dataset (78k images, 43 classes)
"""
import os
import sys
import json
import time
from multiprocessing import freeze_support

def main():
    print("="*70)
    print("PPE Safety Equipment Detection Training")
    print("="*70)
    print("Dataset: Reached PPE Data set (78,484 images, 43 classes)")
    print("="*70)

    # Dataset path
    dataset_path = "d:/vizura-research/object_detection_comparison/datasets/ppe_dataset"
    data_yaml = os.path.join(dataset_path, "data.yaml")

    # Verify dataset exists
    if not os.path.exists(data_yaml):
        print(f"\n❌ Dataset not found at: {data_yaml}")
        sys.exit(1)

    print(f"\n✓ Dataset found: {dataset_path}")

    # Import YOLO
    from ultralytics import YOLO

    # Create output directory
    output_dir = "./outputs/yolo_ppe"
    os.makedirs(output_dir, exist_ok=True)

    # Check for existing checkpoints to resume training
    checkpoint_path = None
    last_model = os.path.join(output_dir, "train", "weights", "last.pt")
    
    if os.path.exists(last_model):
        print(f"\n🔄 Found existing checkpoint: {last_model}")
        response = input("Do you want to resume training from this checkpoint? (y/n): ").strip().lower()
        if response == 'y':
            checkpoint_path = last_model
            print("✓ Will resume training from checkpoint")
        else:
            print("✓ Starting fresh training")
    
    print("\nStep 1: Loading YOLOv8 Nano model...")
    if checkpoint_path:
        model = YOLO(checkpoint_path)
        print("✓ Model loaded from checkpoint")
    else:
        model = YOLO('yolov8n.pt')
        print("✓ Model loaded")

    print("\nStep 2: Training Configuration:")
    print("  - Model: YOLOv8 Nano")
    print("  - Dataset: PPE Safety Equipment (43 classes)")
    print("  - Train images: 46,388")
    print("  - Valid images: 18,479")
    print("  - Test images: 13,617")
    print("  - Epochs: 50")
    print("  - Batch size: 16")
    print("  - Image size: 640x640")
    print("  - Device: GPU (CUDA)")
    print("  - Checkpoint interval: Every 10 epochs")
    print("  - Early stopping: Patience 20 epochs")
    print(f"\nEstimated time: 8-12 hours on CPU")
    print("(Training can be stopped with Ctrl+C - checkpoints will be saved)\n")

    try:
        start_time = time.time()
        
        # Train the model
        print("="*70)
        print("Starting Training...")
        print("="*70 + "\n")
        
        results = model.train(
            data=data_yaml,
            epochs=50,
            batch=16,
            imgsz=640,
            device='cuda',
            project=output_dir,
            name='train',
            save=True,
            save_period=10,  # Save checkpoint every 10 epochs
            patience=20,  # Early stopping patience
            exist_ok=True,
            plots=True,
            verbose=True,
            resume=checkpoint_path is not None,  # Resume if checkpoint exists
            workers=2  # Reduce workers to avoid multiprocessing issues on Windows
        )
        
        end_time = time.time()
        training_time = end_time - start_time
        
        print("\n" + "="*70)
        print("Training Complete!")
        print("="*70)
        
        # Run evaluation
        print("\nStep 3: Evaluating model...")
        metrics = model.val()
        
        # Extract metrics
        eval_results = {
            'mAP50': float(metrics.box.map50) if hasattr(metrics.box, 'map50') else 0,
            'mAP50-95': float(metrics.box.map) if hasattr(metrics.box, 'map') else 0,
            'precision': float(metrics.box.mp) if hasattr(metrics.box, 'mp') else 0,
            'recall': float(metrics.box.mr) if hasattr(metrics.box, 'mr') else 0,
        }
        
        # Benchmark speed
        print("\nStep 4: Benchmarking inference speed...")
        import numpy as np
        
        # Test on a validation image
        val_images = os.path.join(dataset_path, "valid", "images")
        test_images = [os.path.join(val_images, f) for f in os.listdir(val_images)[:10]]
        
        times = []
        for img_path in test_images:
            start = time.time()
            results = model(img_path, verbose=False)
            times.append((time.time() - start) * 1000)  # Convert to ms
        
        avg_time = np.mean(times)
        fps = 1000 / avg_time
        
        speed_results = {
            'fps': float(fps),
            'avg_inference_time_ms': float(avg_time)
        }
        
        # Save all results
        all_results = {
            'dataset': 'PPE Safety Equipment (Reached PPE Data set)',
            'dataset_stats': {
                'train_images': 46388,
                'valid_images': 18479,
                'test_images': 13617,
                'total_images': 78484,
                'num_classes': 43
            },
            'model': 'yolov8n',
            'training_time': training_time,
            'training_time_hours': training_time / 3600,
            'eval': eval_results,
            'speed': speed_results
        }
        
        with open(f'{output_dir}/results.json', 'w') as f:
            json.dump(all_results, f, indent=2)
        
        # Print summary
        print("\n" + "="*70)
        print("TRAINING COMPLETE - RESULTS SUMMARY")
        print("="*70)
        print(f"Dataset: PPE Safety Equipment (78,484 images, 43 classes)")
        print(f"Model: YOLOv8 Nano")
        print(f"\nPerformance Metrics:")
        print(f"  mAP@0.5:      {eval_results['mAP50']:.4f} ({eval_results['mAP50']*100:.2f}%)")
        print(f"  mAP@0.5:0.95: {eval_results['mAP50-95']:.4f} ({eval_results['mAP50-95']*100:.2f}%)")
        print(f"  Precision:    {eval_results['precision']:.4f} ({eval_results['precision']*100:.2f}%)")
        print(f"  Recall:       {eval_results['recall']:.4f} ({eval_results['recall']*100:.2f}%)")
        print(f"\nSpeed Metrics:")
        print(f"  FPS:          {speed_results['fps']:.2f}")
        print(f"  Inference:    {speed_results['avg_inference_time_ms']:.2f} ms/image")
        print(f"\nTraining Time:  {training_time/3600:.2f} hours ({training_time/60:.1f} minutes)")
        print("="*70)
        print(f"\n✓ Best model: {output_dir}/train/weights/best.pt")
        print(f"✓ Last model: {output_dir}/train/weights/last.pt")
        print(f"✓ Results: {output_dir}/results.json")
        print(f"✓ Training plots: {output_dir}/train/")
        print(f"✓ Checkpoints: {output_dir}/train/weights/ (epoch_10.pt, epoch_20.pt, etc.)")
        
        print("\n" + "="*70)
        print("NEXT STEPS")
        print("="*70)
        print("1. Review training plots and metrics")
        print("2. Test model on custom PPE images")
        print("3. Train RT-DETR model for comparison")
        print("4. Train DETR model for comparison")
        print("5. Generate comprehensive comparison report")
        print("="*70)
        
    except KeyboardInterrupt:
        print("\n\n" + "="*70)
        print("Training Interrupted by User")
        print("="*70)
        checkpoint_dir = f"{output_dir}/train/weights"
        if os.path.exists(checkpoint_dir):
            checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')])
            if checkpoints:
                print(f"\n✓ Training progress saved!")
                print(f"✓ Checkpoints: {', '.join(checkpoints)}")
                print(f"✓ Location: {os.path.abspath(checkpoint_dir)}")
                print(f"\nYou can resume training later or use the latest checkpoint for inference.")
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        
        # Save error details
        error_info = {
            'error': str(e),
            'traceback': traceback.format_exc(),
            'dataset': dataset_path
        }
        with open('./train_error.json', 'w') as f:
            json.dump(error_info, f, indent=2)
        
        # Check checkpoints
        checkpoint_dir = f"{output_dir}/train/weights"
        if os.path.exists(checkpoint_dir):
            checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
            if checkpoints:
                print(f"\n✓ Partial training saved")
                print(f"Checkpoints: {', '.join(checkpoints)}")
                print(f"Location: {os.path.abspath(checkpoint_dir)}")
        
        sys.exit(1)

if __name__ == '__main__':
    freeze_support()  # Required for Windows multiprocessing
    main()
