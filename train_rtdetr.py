"""
Train RT-DETR on the PPE Safety Equipment Dataset for comparison with YOLO
"""
import os
import sys
import json
import time

def main():
    print("="*70)
    print("RT-DETR PPE Safety Equipment Detection Training")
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

    # Import RT-DETR from Ultralytics
    from ultralytics import RTDETR

    # Create output directory
    output_dir = "./outputs/rtdetr_ppe"
    os.makedirs(output_dir, exist_ok=True)

    print("\nStep 1: Loading RT-DETR-l model...")
    model = RTDETR('rtdetr-l.pt')
    print("✓ Model loaded")

    print("\nStep 2: Training Configuration:")
    print("  - Model: RT-DETR-l")
    print("  - Dataset: PPE Safety Equipment (43 classes)")
    print("  - Train images: 46,388")
    print("  - Valid images: 18,479")
    print("  - Test images: 13,617")
    print("  - Epochs: 50")
    print("  - Batch size: 8 (RT-DETR is more memory intensive)")
    print("  - Image size: 640x640")
    print("  - Device: GPU (CUDA)")
    print("  - Checkpoint interval: Every 10 epochs")
    print("  - Early stopping: Patience 20 epochs")
    print(f"\nEstimated time: 12-16 hours on GPU")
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
            batch=8,  # Smaller batch for RT-DETR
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
            workers=0  # Disable multiprocessing for Windows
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
        
        val_images = os.path.join(dataset_path, "valid", "images")
        test_images = [os.path.join(val_images, f) for f in os.listdir(val_images)[:10]]
        
        times = []
        for img_path in test_images:
            start = time.time()
            results = model(img_path, verbose=False)
            times.append((time.time() - start) * 1000)
        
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
            'model': 'rtdetr-l',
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
        print(f"Model: RT-DETR-l")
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
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        
        error_info = {
            'error': str(e),
            'traceback': traceback.format_exc(),
            'dataset': dataset_path
        }
        with open('./train_rtdetr_error.json', 'w') as f:
            json.dump(error_info, f, indent=2)
        
        checkpoint_dir = f"{output_dir}/train/weights"
        if os.path.exists(checkpoint_dir):
            checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
            if checkpoints:
                print(f"\n✓ Partial training saved")
                print(f"Checkpoints: {', '.join(checkpoints)}")
                print(f"Location: {os.path.abspath(checkpoint_dir)}")
        
        sys.exit(1)

if __name__ == '__main__':
    main()
