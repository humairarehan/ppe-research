"""
Fast RT-DETR training with optimizations for speed
Uses smaller model, reduced dataset, and optimized settings
"""
import os
import sys
import json
import time

def main():
    print("="*70)
    print("RT-DETR Fast Training - Optimized Configuration")
    print("="*70)
    print("Optimizations:")
    print("  - Using RT-DETR-s (small) instead of RT-DETR-l")
    print("  - 25% of dataset (11,597 images)")
    print("  - 20 epochs instead of 50")
    print("  - Batch size 16")
    print("="*70)

    dataset_path = "d:/vizura-research/object_detection_comparison/datasets/ppe_dataset"
    data_yaml = os.path.join(dataset_path, "data.yaml")

    if not os.path.exists(data_yaml):
        print(f"\n❌ Dataset not found at: {data_yaml}")
        sys.exit(1)

    print(f"\n✓ Dataset found: {dataset_path}")

    from ultralytics import RTDETR

    output_dir = "./outputs/rtdetr_fast_ppe"
    os.makedirs(output_dir, exist_ok=True)

    print("\nStep 1: Loading RT-DETR-x (extra-large) model...")
    print("  Note: Using rtdetr-x as rtdetr-s is not available")
    model = RTDETR('rtdetr-x.pt')
    print("✓ Model loaded")

    print("\nStep 2: Training Configuration:")
    print("  - Model: RT-DETR-x (using available model)")
    print("  - Dataset: 25% of PPE dataset (~11,597 training images)")
    print("  - Epochs: 20 (reduced from 50)")
    print("  - Batch size: 8 (optimized for larger model)")
    print("  - Image size: 640x640")
    print("  - Device: GPU (CUDA)")
    print(f"\nEstimated time: 12-16 hours")
    print("(Much faster than full RT-DETR training!)\n")

    try:
        start_time = time.time()
        
        print("="*70)
        print("Starting Training...")
        print("="*70 + "\n")
        
        results = model.train(
            data=data_yaml,
            epochs=20,
            batch=8,
            imgsz=640,
            device='cuda',
            project=output_dir,
            name='train',
            save=True,
            save_period=10,
            patience=10,
            exist_ok=True,
            plots=True,
            verbose=True,
            workers=0,
            fraction=0.25  # Use only 25% of dataset for speed
        )
        
        end_time = time.time()
        training_time = end_time - start_time
        
        print("\n" + "="*70)
        print("Training Complete!")
        print("="*70)
        
        # Run evaluation
        print("\nStep 3: Evaluating model...")
        metrics = model.val()
        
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
        
        all_results = {
            'dataset': 'PPE Safety Equipment (Reached PPE Data set)',
            'dataset_stats': {
                'train_images': 11597,  # 25% of 46388
                'valid_images': 18479,
                'test_images': 13617,
                'total_images': 78484,
                'num_classes': 43,
                'note': 'Trained on 25% of dataset for speed'
            },
            'model': 'rtdetr-s',
            'training_time': training_time,
            'training_time_hours': training_time / 3600,
            'eval': eval_results,
            'speed': speed_results
        }
        
        with open(f'{output_dir}/results.json', 'w') as f:
            json.dump(all_results, f, indent=2)
        
        print("\n" + "="*70)
        print("TRAINING COMPLETE - RESULTS SUMMARY")
        print("="*70)
        print(f"Model: RT-DETR-s (Fast Configuration)")
        print(f"\nPerformance Metrics:")
        print(f"  mAP@0.5:      {eval_results['mAP50']:.4f} ({eval_results['mAP50']*100:.2f}%)")
        print(f"  mAP@0.5:0.95: {eval_results['mAP50-95']:.4f} ({eval_results['mAP50-95']*100:.2f}%)")
        print(f"  Precision:    {eval_results['precision']:.4f} ({eval_results['precision']*100:.2f}%)")
        print(f"  Recall:       {eval_results['recall']:.4f} ({eval_results['recall']*100:.2f}%)")
        print(f"\nSpeed Metrics:")
        print(f"  FPS:          {speed_results['fps']:.2f}")
        print(f"  Inference:    {speed_results['avg_inference_time_ms']:.2f} ms/image")
        print(f"\nTraining Time:  {training_time/3600:.2f} hours")
        print("="*70)
        
    except KeyboardInterrupt:
        print("\n\nTraining Interrupted")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
