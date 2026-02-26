"""
Quick Start Script - Download dataset and train a YOLO model
"""
import os
import sys

print("="*70)
print("Object Detection Quick Start")
print("="*70)
print("\nThis will:")
print("  1. Download a PPE safety dataset")
print("  2. Train YOLOv8 model")
print("  3. Evaluate the model")
print("\n" + "="*70)

# Get API key
api_key = input("\nEnter your Roboflow API key: ").strip()
if not api_key:
    print("Error: API key required!")
    print("Get it from: https://app.roboflow.com/settings/api")
    sys.exit(1)

# Download dataset
print("\n" + "="*70)
print("Step 1: Downloading Dataset")
print("="*70)

from roboflow import Roboflow
rf = Roboflow(api_key=api_key)

# Use a small public dataset for quick testing
print("\nUsing Hard Hat Detection dataset...")
project = rf.workspace("roboflow-100").project("hard-hat-sample")

print("\nDownloading YOLO format...")
dataset_yolo = project.version(2).download("yolov8", location="./datasets/hard_hat_sample/yolo")

print(f"\n✓ Dataset downloaded to: {os.path.abspath('./datasets/hard_hat_sample/yolo')}")

# Train YOLO
print("\n" + "="*70)
print("Step 2: Training YOLOv8 (this will take a while...)")
print("="*70)

from models.yolo_trainer import YOLOTrainer

trainer = YOLOTrainer(
    dataset_path="./datasets/hard_hat_sample/yolo",
    model_version="yolov8n",  # Nano version - fastest
    output_dir="./outputs/yolo"
)

# Train with reduced epochs for quick test
epochs = int(input("\nNumber of epochs (recommended: 10 for quick test, 50+ for real training): ").strip() or "10")

train_results = trainer.train(epochs=epochs, batch_size=16)

# Evaluate
print("\n" + "="*70)
print("Step 3: Evaluating Model")
print("="*70)

eval_results = trainer.evaluate()
speed_results = trainer.benchmark_speed()

# Save all results
import json

all_results = {
    'train': train_results,
    'eval': eval_results,
    'speed': speed_results
}

with open('./outputs/yolo/quick_start_results.json', 'w') as f:
    json.dump(all_results, f, indent=2, default=str)

# Print summary
print("\n" + "="*70)
print("RESULTS SUMMARY")
print("="*70)
print(f"mAP@0.5: {eval_results['mAP50']:.4f}")
print(f"mAP@0.5:0.95: {eval_results['mAP50-95']:.4f}")
print(f"Precision: {eval_results['precision']:.4f}")
print(f"Recall: {eval_results['recall']:.4f}")
print(f"FPS: {speed_results['fps']:.2f}")
print(f"Inference Time: {speed_results['avg_inference_time_ms']:.2f} ms")
print(f"Training Time: {train_results.get('training_time', 0):.2f} seconds")
print("="*70)
print("\n✓ Quick start complete!")
print(f"\nModel saved to: ./outputs/yolo/train/weights/best.pt")
print(f"Results saved to: ./outputs/yolo/quick_start_results.json")
print("\nNext steps:")
print("  - Train more models: python main.py --dataset ./datasets/hard_hat_sample")
print("  - Compare models: python evaluation/evaluator.py")
