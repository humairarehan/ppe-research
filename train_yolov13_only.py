"""
Quick YOLOv11n Training Script
"""
from ultralytics import YOLO
import torch

print("="*80)
print("TRAINING YOLOv11n")
print("="*80)
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Dataset: ppe_dataset/data.yaml")
print(f"Epochs: 15")
print(f"Batch: 32")
print(f"Seed: 42")
print("="*80 + "\n")

# Load model (will auto-download)
model = YOLO('yolo11n.pt')

# Train
results = model.train(
    data='ppe_dataset/data.yaml',
    epochs=15,
    imgsz=640,
    batch=32,
    seed=42,
    patience=15,
    save=True,
    save_period=1,
    project='research_outputs/yolov11n',
    name='experiment_v1.0',
    device=0,
    verbose=True,
    plots=True,
    # Identical params
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0.0,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.0,
    copy_paste=0.0,
    deterministic=True,
    exist_ok=True
)

# Validate
val_results = model.val()

print("\n" + "="*80)
print("YOLOv11n TRAINING COMPLETE")
print("="*80)
print(f"mAP@50: {val_results.box.map50:.4f}")
print(f"mAP@50-95: {val_results.box.map:.4f}")
print(f"Precision: {val_results.box.p:.4f}")
print(f"Recall: {val_results.box.r:.4f}")
print("="*80)
