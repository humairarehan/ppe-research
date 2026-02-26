"""
Simple PPE detection training using a small reliable dataset
"""
import os
import sys
import json

# Workaround for roboflow dependencies
try:
    import pillow_heif
    sys.modules['pi_heif'] = pillow_heif
except:
    class MockModule:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    sys.modules['pi_heif'] = MockModule()

try:
    import pillow_avif
except:
    class MockModule:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    sys.modules['pillow_avif'] = MockModule()

from roboflow import Roboflow
import shutil

api_key = "yJ6xocibbMSmXc9PUiZ4"

print("="*70)
print("PPE Detection Training - YOLO v8")
print("="*70)

rf = Roboflow(api_key=api_key)

# Try hardhat workers dataset (well-known, reliable)
dataset_configs = [
    ("joseph-nelson", "hard-hat-workers", 18, "hardhat_workers"),
    ("abishek-nellur", "ppedetection-wflmi", 1, "ppe_detection"),
    ("roboflow-100", "safety-equipment", 1, "safety_gear"),
]

dataset_path = None

for workspace, project_id, version, folder_name in dataset_configs:
    try:
        print(f"\nAttempting: {project_id}...")
        
        dest = f"./datasets/{folder_name}"
        if os.path.exists(dest):
            shutil.rmtree(dest, ignore_errors=True)
            print("Cleaned existing directory")
        
        project = rf.workspace(workspace).project(project_id)
        print(f"Downloading version {version}...")
        
        dataset = project.version(version).download("yolov8", location=dest)
        dataset_path = dest
        
        print(f"✓ SUCCESS: {project_id}")
        print(f"✓ Path: {os.path.abspath(dataset_path)}")
        
        # Check data.yaml exists
        if os.path.exists(os.path.join(dataset_path, "data.yaml")):
            print("✓ Dataset verified (data.yaml found)")
            break
        else:
            print("✗ data.yaml not found, trying next...")
            dataset_path = None
        
    except KeyboardInterrupt:
        print("\n\nDownload cancelled by user")
        sys.exit(0)
    except Exception as e:
        error_msg = str(e)
        if len(error_msg) > 100:
            error_msg = error_msg[:100] + "..."
        print(f"✗ Error: {error_msg}")
        continue

if not dataset_path:
    print("\n" + "="*70)
    print("❌ All datasets failed to download")
    print("="*70)
    print("\nPossible issues:")
    print("1. Internet connection unstable")
    print("2. Roboflow API rate limiting")
    print("3. Dataset access restrictions")
    print("\nSuggestion: Try again in a few minutes")
    sys.exit(1)

# Start training
print("\n" + "="*70)
print("Starting YOLOv8n Training")
print("="*70)

sys.path.insert(0, os.path.dirname(__file__))
from models.yolo_trainer import YOLOTrainer

try:
    trainer = YOLOTrainer(
        dataset_path=dataset_path,
        model_version="yolov8n",
        output_dir="./outputs/yolo"
    )
    
    print("\nConfiguration:")
    print(f"- Model: YOLOv8 Nano")
    print(f"- Dataset: {dataset_path}")
    print(f"- Epochs: 20")
    print(f"- Batch size: 8")
    print(f"- Device: CPU")
    print(f"- Checkpoint interval: Every 10 epochs")
    print(f"\nEstimated time: 30-60 minutes\n")
    
    train_results = trainer.train(epochs=20, batch_size=8)
    
    print("\n✓ Training finished!")
    print("\nRunning evaluation...")
    
    eval_results = trainer.evaluate()
    speed_results = trainer.benchmark_speed()
    
    # Save results
    all_results = {
        'dataset': dataset_path,
        'model': 'yolov8n',
        'train': train_results,
        'eval': eval_results,
        'speed': speed_results
    }
    
    os.makedirs('./outputs/yolo', exist_ok=True)
    with open('./outputs/yolo/results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    # Print summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*70)
    print(f"Dataset: {os.path.basename(dataset_path)}")
    print(f"Model: YOLOv8 Nano")
    print(f"\nPerformance Metrics:")
    print(f"  mAP@0.5:      {eval_results.get('mAP50', 0):.4f}")
    print(f"  mAP@0.5:0.95: {eval_results.get('mAP50-95', 0):.4f}")
    print(f"  Precision:    {eval_results.get('precision', 0):.4f}")
    print(f"  Recall:       {eval_results.get('recall', 0):.4f}")
    print(f"\nSpeed Metrics:")
    print(f"  FPS:          {speed_results.get('fps', 0):.2f}")
    print(f"  Inference:    {speed_results.get('avg_inference_time_ms', 0):.2f} ms")
    print(f"\nTraining Time:  {train_results.get('training_time', 0)/60:.1f} minutes")
    print("="*70)
    print(f"\n✓ Model saved: ./outputs/yolo/train/weights/best.pt")
    print(f"✓ Results saved: ./outputs/yolo/results.json")
    print(f"✓ Checkpoints: ./outputs/yolo/train/weights/")
    
except KeyboardInterrupt:
    print("\n\nTraining cancelled by user")
    print("Checking for checkpoints...")
    checkpoint_dir = "./outputs/yolo/train/weights"
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
        if checkpoints:
            print(f"✓ Saved checkpoints: {', '.join(checkpoints)}")
            print(f"Location: {os.path.abspath(checkpoint_dir)}")
    
except Exception as e:
    print(f"\n❌ Training error: {e}")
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
    checkpoint_dir = "./outputs/yolo/train/weights"
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
        if checkpoints:
            print(f"\n✓ Partial training saved")
            print(f"Checkpoints: {', '.join(checkpoints)}")
            print(f"Location: {os.path.abspath(checkpoint_dir)}")
    
    sys.exit(1)
