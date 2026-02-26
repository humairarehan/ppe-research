"""
Auto-start training with provided API key
"""
import os
import sys
import json

# Workaround for roboflow optional dependencies
try:
    import pillow_heif
    sys.modules['pi_heif'] = pillow_heif
except:
    # Create mock module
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

api_key = "yJ6xocibbMSmXc9PUiZ4"

print("="*70)
print("Starting Object Detection Training")
print("="*70)
print(f"\nAPI Key: {api_key[:10]}...")
print("\nStep 1: Downloading Dataset...")

from roboflow import Roboflow

try:
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("roboflow-100").project("hard-hat-sample")
    
    print("Downloading YOLO format dataset...")
    
    # Clean up any existing corrupted downloads
    import shutil
    dataset_path = "./datasets/hard_hat_sample/yolo"
    if os.path.exists(dataset_path):
        print("Removing previous download attempt...")
        shutil.rmtree(dataset_path, ignore_errors=True)
    
    dataset_yolo = project.version(2).download("yolov8", location=dataset_path)
    
    print(f"✓ Dataset downloaded successfully!")
    print(f"Location: {os.path.abspath(dataset_path)}")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
    
    # Try alternative smaller dataset
    print("\nTrying alternative dataset...")
    try:
        project = rf.workspace("roboflow-universe").project("safety-equipment")
        dataset_path = "./datasets/safety_equipment/yolo"
        if os.path.exists(dataset_path):
            shutil.rmtree(dataset_path, ignore_errors=True)
        dataset_yolo = project.version(1).download("yolov8", location=dataset_path)
        print(f"✓ Alternative dataset downloaded successfully!")
    except Exception as e2:
        print(f"Alternative also failed: {e2}")
        sys.exit(1)

# Train YOLO
print("\n" + "="*70)
print("Step 2: Training YOLOv8 Nano Model")
print("="*70)
print("Starting with 20 epochs (will take 30-60 minutes on CPU)...")

sys.path.insert(0, os.path.dirname(__file__))
from models.yolo_trainer import YOLOTrainer

try:
    trainer = YOLOTrainer(
        dataset_path=dataset_path,  # Use the dataset_path variable from download
        model_version="yolov8n",
        output_dir="./outputs/yolo"
    )
    
    train_results = trainer.train(epochs=20, batch_size=8)
    
    print("\n" + "="*70)
    print("Step 3: Evaluating Model")
    print("="*70)
    
    eval_results = trainer.evaluate()
    speed_results = trainer.benchmark_speed()
    
    # Save all results
    all_results = {
        'train': train_results,
        'eval': eval_results,
        'speed': speed_results
    }
    
    os.makedirs('./outputs/yolo', exist_ok=True)
    with open('./outputs/yolo/training_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    # Print summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE - RESULTS")
    print("="*70)
    print(f"mAP@0.5: {eval_results.get('mAP50', 0):.4f}")
    print(f"mAP@0.5:0.95: {eval_results.get('mAP50-95', 0):.4f}")
    print(f"Precision: {eval_results.get('precision', 0):.4f}")
    print(f"Recall: {eval_results.get('recall', 0):.4f}")
    print(f"FPS: {speed_results.get('fps', 0):.2f}")
    print(f"Inference Time: {speed_results.get('avg_inference_time_ms', 0):.2f} ms")
    print(f"Training Time: {train_results.get('training_time', 0):.2f} seconds")
    print("="*70)
    print(f"\n✓ Model saved to: ./outputs/yolo/train/weights/best.pt")
    print(f"✓ Results saved to: ./outputs/yolo/training_results.json")
    
except Exception as e:
    print(f"\nError during training: {e}")
    import traceback
    traceback.print_exc()
    
    # Check for saved checkpoints
    checkpoint_dir = "./outputs/yolo/train/weights"
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
        if checkpoints:
            print(f"\nCheckpoints saved: {checkpoints}")
            print(f"Location: {os.path.abspath(checkpoint_dir)}")
