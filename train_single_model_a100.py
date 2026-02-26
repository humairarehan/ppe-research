"""
Individual model training script for A100 GPU
Train any single model with optimized settings
"""
import argparse
import time
from pathlib import Path
from ultralytics import YOLO, RTDETR


def train_yolo(model_name, data_yaml, epochs, batch, imgsz, device):
    """Train YOLO model"""
    print(f"\nTraining {model_name}...")
    
    model = YOLO(f'{model_name}.pt')
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project=f'outputs/{model_name}',
        name='train',
        save=True,
        save_period=10,
        patience=20,
        exist_ok=True,
        plots=True,
        verbose=True,
        workers=8,
        cache=False,
        resume=False,  # Set to True to resume from last checkpoint
    )
    
    # Validate
    metrics = model.val()
    
    print(f"\n{'='*70}")
    print(f"Training Complete: {model_name}")
    print(f"{'='*70}")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"Best weights: outputs/{model_name}/train/weights/best.pt")
    
    return metrics


def train_rtdetr(data_yaml, epochs, batch, imgsz, device):
    """Train RT-DETR model"""
    print(f"\nTraining RT-DETR-L...")
    
    model = RTDETR('rtdetr-l.pt')
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project='outputs/rtdetr',
        name='train',
        save=True,
        save_period=10,
        patience=20,
        exist_ok=True,
        plots=True,
        verbose=True,
        workers=8,
        cache=False,
        resume=False,
    )
    
    # Validate
    metrics = model.val()
    
    print(f"\n{'='*70}")
    print(f"Training Complete: RT-DETR-L")
    print(f"{'='*70}")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"Best weights: outputs/rtdetr/train/weights/best.pt")
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Train single model on A100')
    parser.add_argument('--model', type=str, required=True,
                      choices=['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x',
                               'yolo11n', 'yolo11s', 'yolo11m', 'yolo11l', 'yolo11x',
                               'yolov13n', 'yolov13s', 'yolov13m', 'yolov13l', 'yolov13x',
                               'rtdetr-l', 'rtdetr-x'],
                      help='Model to train')
    parser.add_argument('--data', type=str, default='datasets/ppe_dataset/data.yaml',
                      help='Path to data.yaml')
    parser.add_argument('--epochs', type=int, default=50,
                      help='Number of epochs')
    parser.add_argument('--batch', type=int, default=None,
                      help='Batch size (auto-set based on model if not specified)')
    parser.add_argument('--imgsz', type=int, default=640,
                      help='Image size')
    parser.add_argument('--device', type=int, default=0,
                      help='GPU device (0 for first GPU)')
    
    args = parser.parse_args()
    
    # Auto-set batch size based on model if not specified
    if args.batch is None:
        if 'rtdetr' in args.model:
            args.batch = 32  # RT-DETR uses more memory
        elif args.model.endswith('n'):
            args.batch = 64  # Nano models can use larger batches
        elif args.model.endswith('s'):
            args.batch = 48
        elif args.model.endswith('m'):
            args.batch = 32
        elif args.model.endswith('l'):
            args.batch = 24
        elif args.model.endswith('x'):
            args.batch = 16
        else:
            args.batch = 32
    
    print("\n" + "="*70)
    print(f"Training Configuration")
    print("="*70)
    print(f"Model: {args.model}")
    print(f"Dataset: {args.data}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch}")
    print(f"Image Size: {args.imgsz}")
    print(f"Device: cuda:{args.device}")
    print("="*70)
    
    # Verify dataset exists
    if not Path(args.data).exists():
        print(f"\n❌ Dataset not found: {args.data}")
        print("Please run: python3 runpod_download_dataset.py")
        return
    
    start_time = time.time()
    
    # Train model
    if 'rtdetr' in args.model:
        metrics = train_rtdetr(args.data, args.epochs, args.batch, args.imgsz, args.device)
    else:
        metrics = train_yolo(args.model, args.data, args.epochs, args.batch, args.imgsz, args.device)
    
    training_time = time.time() - start_time
    
    print(f"\n{'='*70}")
    print(f"Total Training Time: {training_time/3600:.2f} hours")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
