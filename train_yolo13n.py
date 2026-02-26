"""
Train YOLOv13 on the PPE Safety Equipment Dataset
YOLOv13 (June 2025) - State-of-the-art with HyperACE technology
Developed by Tsinghua University and iMoonLab
"""
import os
import sys
import json
import time

def main():
    print("="*70)
    print("YOLOv13 PPE Safety Equipment Detection Training")
    print("="*70)
    print("Model: YOLOv13 (June 2025)")
    print("Features: Hypergraph-based Adaptive Correlation Enhancement")
    print("="*70)

    dataset_path = "d:/vizura-research/object_detection_comparison/datasets/ppe_dataset"
    data_yaml = os.path.join(dataset_path, "data.yaml")

    if not os.path.exists(data_yaml):
        print(f"\n❌ Dataset not found at: {data_yaml}")
        sys.exit(1)

    print(f"\n✓ Dataset found: {dataset_path}")

    # Try to import and use YOLOv13
    try:
        from ultralytics import YOLO
        
        print("\nStep 1: Loading YOLOv13 model...")
        
        # Try different possible model names
        model_variants = ['yolov13n.pt', 'yolo13n.pt', 'yolov13.pt']
        model = None
        model_name = None
        
        for variant in model_variants:
            try:
                print(f"  Attempting to load {variant}...")
                model = YOLO(variant)
                model_name = variant
                print(f"✓ Successfully loaded {variant}")
                break
            except Exception as e:
                print(f"  {variant} not available: {str(e)[:50]}...")
                continue
        
        if model is None:
            print("\n" + "="*70)
            print("❌ YOLOv13 Model Not Available")
            print("="*70)
            print("\nYOLOv13 is not yet available in the Ultralytics package.")
            print("\nPossible reasons:")
            print("  1. Model not yet released in Ultralytics")
            print("  2. Requires separate installation/repository")
            print("  3. Need to update ultralytics package")
            print("\nRecommended alternatives:")
            print("  - YOLOv11n (latest official YOLO): train_yolo11n.py")
            print("  - YOLOv8n (proven performance): Already trained")
            print("  - RT-DETR-s (fast config): train_rtdetr_fast.py")
            print("\nTo use YOLOv13:")
            print("  1. Update Ultralytics: pip install -U ultralytics")
            print("  2. Check for YOLOv13 release announcement")
            print("  3. Look for official YOLOv13 repository")
            print("="*70)
            
            # Try YOLOv11 as fallback
            print("\n" + "="*70)
            print("Fallback: Using YOLOv11n instead")
            print("="*70)
            model = YOLO('yolo11n.pt')
            model_name = 'yolo11n.pt'
            print("✓ YOLOv11n loaded successfully")
        
    except ImportError:
        print("\n❌ Ultralytics package not found")
        print("Install with: pip install ultralytics")
        sys.exit(1)

    output_dir = "./outputs/yolo13n_ppe" if 'yolo13' in model_name.lower() else "./outputs/yolo11n_ppe"
    os.makedirs(output_dir, exist_ok=True)

    print("\nStep 2: Training Configuration:")
    model_display = "YOLOv13 Nano" if 'yolo13' in model_name.lower() else "YOLOv11 Nano (Fallback)"
    print(f"  - Model: {model_display}")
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
    print(f"\nEstimated time: 25-32 hours on GPU\n")

    try:
        start_time = time.time()
        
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
            save_period=10,
            patience=20,
            exist_ok=True,
            plots=True,
            verbose=True,
            workers=0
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
        
        actual_model = 'yolo13n' if 'yolo13' in model_name.lower() else 'yolo11n'
        
        all_results = {
            'dataset': 'PPE Safety Equipment (Reached PPE Data set)',
            'dataset_stats': {
                'train_images': 46388,
                'valid_images': 18479,
                'test_images': 13617,
                'total_images': 78484,
                'num_classes': 43
            },
            'model': actual_model,
            'model_file': model_name,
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
        print(f"Model: {model_display}")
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
        print(f"\n✓ Best model: {output_dir}/train/weights/best.pt")
        print(f"✓ Results: {output_dir}/results.json")
        
    except KeyboardInterrupt:
        print("\n\nTraining Interrupted")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
