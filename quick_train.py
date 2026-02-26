"""
Quick training script with multiple PPE/safety dataset options
"""
import os
import sys
import json

# Workaround for roboflow optional dependencies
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
print("PPE/Safety Equipment Object Detection Training")
print("="*70)

# List of PPE/safety datasets to try (in order of preference)
datasets = [
    ("roboflow-universe", "ppe-jvdp3", 1, "ppe_dataset"),
    ("roboflow-universe", "safety-equipment-vndes", 1, "safety_equipment"),
    ("roboflow-100", "construction-safety-gsnvb", 1, "construction_safety"),
    ("roboflow-universe", "personal-protective-equipment", 1, "ppe_general"),
]

rf = Roboflow(api_key=api_key)
dataset_path = None

for workspace, project_id, version, folder_name in datasets:
    try:
        print(f"\nTrying: {project_id}...")
        
        # Clean up if exists
        dest = f"./datasets/{folder_name}"
        if os.path.exists(dest):
            shutil.rmtree(dest, ignore_errors=True)
        
        # Download
        project = rf.workspace(workspace).project(project_id)
        dataset = project.version(version).download("yolov8", location=dest)
        dataset_path = dest
        
        print(f"✓ Successfully downloaded: {project_id}")
        print(f"✓ Location: {os.path.abspath(dataset_path)}")
        break
        
    except Exception as e:
        print(f"✗ Failed: {str(e)[:100]}")
        continue

if not dataset_path:
    print("\n❌ All dataset downloads failed!")
    print("Please check your API key and internet connection.")
    sys.exit(1)

# Train YOLO
print("\n" + "="*70)
print("Training YOLOv8 Nano Model")
print("="*70)

sys.path.insert(0, os.path.dirname(__file__))
from models.yolo_trainer import YOLOTrainer

try:
    trainer = YOLOTrainer(
        dataset_path=dataset_path,
        model_version="yolov8n",
        output_dir="./outputs/yolo"
    )
    
    print("Starting training (20 epochs, CPU mode)...")
    print("This will take 30-60 minutes. Checkpoints saved every 10 epochs.")
    
    train_results = trainer.train(epochs=20, batch_size=8)
    
    print("\n✓ Training Complete!")
    print("\nEvaluating model...")
    
    eval_results = trainer.evaluate()
    speed_results = trainer.benchmark_speed()
    
    # Save results
    all_results = {
        'dataset': dataset_path,
        'train': train_results,
        'eval': eval_results,
        'speed': speed_results
    }
    
    os.makedirs('./outputs/yolo', exist_ok=True)
    with open('./outputs/yolo/training_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    # Print summary
    print("\n" + "="*70)
    print("TRAINING RESULTS")
    print("="*70)
    print(f"Dataset: {dataset_path}")
    print(f"mAP@0.5: {eval_results.get('mAP50', 0):.4f}")
    print(f"mAP@0.5:0.95: {eval_results.get('mAP50-95', 0):.4f}")
    print(f"Precision: {eval_results.get('precision', 0):.4f}")
    print(f"Recall: {eval_results.get('recall', 0):.4f}")
    print(f"FPS: {speed_results.get('fps', 0):.2f}")
    print(f"Inference Time: {speed_results.get('avg_inference_time_ms', 0):.2f} ms")
    print(f"Training Time: {train_results.get('training_time', 0)/60:.1f} minutes")
    print("="*70)
    print(f"\nModel: ./outputs/yolo/train/weights/best.pt")
    print(f"Results: ./outputs/yolo/training_results.json")
    
except Exception as e:
    print(f"\n❌ Error during training: {e}")
    import traceback
    traceback.print_exc()
    
    # Check for checkpoints
    checkpoint_dir = "./outputs/yolo/train/weights"
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
        if checkpoints:
            print(f"\n✓ Checkpoints saved: {checkpoints}")
            print(f"Location: {os.path.abspath(checkpoint_dir)}")
