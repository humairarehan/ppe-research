#!/usr/bin/env python3
"""
Resume Training from Checkpoints
- Resume any model from specific epoch
- Automatic checkpoint detection
- Maintains all metrics and history
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import argparse
import json


def list_available_checkpoints():
    """List all available checkpoints for all models"""
    
    print("\n" + "="*80)
    print("AVAILABLE CHECKPOINTS FOR RESUMING")
    print("="*80)
    
    models = {
        'yolov8n': 'outputs/yolov8n/train/weights',
        'yolov13n': 'outputs/yolov13n/train/weights',
        'rtdetr': 'outputs/rtdetr/train/weights',
    }
    
    for model_name, weights_path in models.items():
        weights_dir = Path(weights_path)
        
        if weights_dir.exists():
            print(f"\n{model_name.upper()}:")
            
            # List epoch checkpoints
            epoch_checkpoints = sorted(weights_dir.glob('epoch*.pt'))
            if epoch_checkpoints:
                print(f"  Latest Checkpoints (last 5):")
                for cp in epoch_checkpoints[-5:]:
                    size_mb = cp.stat().st_size / 1e6
                    epoch = cp.stem.split('epoch')[-1]
                    print(f"    - epoch{epoch}.pt ({size_mb:.1f} MB)")
            
            # Check for best.pt
            best_pt = weights_dir / 'best.pt'
            if best_pt.exists():
                size_mb = best_pt.stat().st_size / 1e6
                print(f"  Best Model: best.pt ({size_mb:.1f} MB)")
            
            # Check for last.pt
            last_pt = weights_dir / 'last.pt'
            if last_pt.exists():
                size_mb = last_pt.stat().st_size / 1e6
                print(f"  Last Checkpoint: last.pt ({size_mb:.1f} MB)")
        else:
            print(f"\n{model_name.upper()}: No checkpoints found")


def get_latest_checkpoint(model_name: str):
    """Get path to latest checkpoint"""
    
    weights_dir = Path(f'outputs/{model_name}/train/weights')
    
    if not weights_dir.exists():
        return None
    
    # Try to get last.pt first
    last_pt = weights_dir / 'last.pt'
    if last_pt.exists():
        return str(last_pt)
    
    # Otherwise get latest epoch checkpoint
    epoch_checkpoints = sorted(weights_dir.glob('epoch*.pt'))
    if epoch_checkpoints:
        return str(epoch_checkpoints[-1])
    
    return None


def resume_model(model_name: str, checkpoint_path: str = None, extra_epochs: int = 10):
    """Resume training for a specific model"""
    
    print("\n" + "="*80)
    print(f"RESUMING {model_name.upper()} TRAINING")
    print("="*80)
    
    from ultralytics import YOLO
    import torch
    
    # Determine checkpoint
    if checkpoint_path is None:
        checkpoint_path = get_latest_checkpoint(model_name)
    
    if checkpoint_path is None:
        print(f"✗ No checkpoint found for {model_name}")
        return False
    
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Additional epochs: {extra_epochs}")
    
    try:
        # Load model from checkpoint
        print(f"Loading model from checkpoint...")
        model = YOLO(checkpoint_path)
        
        # Load dataset
        data_yaml = 'datasets/ppe_dataset/data.yaml'
        if not os.path.exists(data_yaml):
            print(f"✗ Dataset not found: {data_yaml}")
            return False
        
        # Determine batch size based on model
        batch_sizes = {
            'yolov8n': 96,
            'yolov13n': 96,
            'rtdetr': 64,
        }
        batch = batch_sizes.get(model_name, 64)
        
        # Resume training
        print(f"Resuming training...")
        print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        results = model.train(
            data=data_yaml,
            epochs=extra_epochs,
            batch=batch,
            imgsz=640,
            device=0,
            project=f'outputs/{model_name}',
            name='train',
            save=True,
            save_period=1,
            patience=25,
            exist_ok=True,
            plots=True,
            verbose=True,
            workers=16,
            amp=True,
            cache='disk',
            resume=True,
        )
        
        print(f"✓ Successfully resumed {model_name} training!")
        return True
        
    except Exception as e:
        print(f"✗ Error resuming training: {e}")
        import traceback
        traceback.print_exc()
        return False


def resume_all_models(extra_epochs: int = 10):
    """Resume training for all models"""
    
    print("\n" + "="*80)
    print(f"RESUMING ALL MODELS (Additional {extra_epochs} epochs each)")
    print("="*80)
    
    models = ['yolov8n', 'yolov13n', 'rtdetr']
    results = {}
    
    for model in models:
        print(f"\nResuming {model}...")
        success = resume_model(model, extra_epochs=extra_epochs)
        results[model] = 'completed' if success else 'failed'
    
    print("\n" + "="*80)
    print("RESUME SUMMARY")
    print("="*80)
    for model, status in results.items():
        print(f"  {model}: {status}")


def generate_resume_status_report():
    """Generate status report of training progress"""
    
    print("\n" + "="*80)
    print("TRAINING STATUS REPORT")
    print("="*80)
    
    models = {
        'yolov8n': 'outputs/yolov8n/train',
        'yolov13n': 'outputs/yolov13n/train',
        'rtdetr': 'outputs/rtdetr/train',
    }
    
    report = {
        'timestamp': datetime.now().isoformat(),
        'models': {}
    }
    
    for model_name, train_dir in models.items():
        model_report = {
            'model': model_name,
            'status': 'not_trained',
            'epochs_completed': 0,
            'best_map50': 0,
            'checkpoints': 0,
        }
        
        results_csv = Path(train_dir) / 'results.csv'
        
        if results_csv.exists():
            try:
                import pandas as pd
                df = pd.read_csv(results_csv)
                
                epochs = len(df)
                model_report['status'] = 'in_progress' if epochs < 50 else 'completed'
                model_report['epochs_completed'] = epochs
                model_report['best_map50'] = float(df['metrics/mAP50(B)'].max())
                
                # Count checkpoints
                weights_dir = Path(train_dir) / 'weights'
                if weights_dir.exists():
                    model_report['checkpoints'] = len(list(weights_dir.glob('epoch*.pt')))
                
            except Exception as e:
                print(f"Error reading {results_csv}: {e}")
        
        report['models'][model_name] = model_report
    
    # Print report
    print(f"\n{'Model':<15} {'Status':<15} {'Epochs':<12} {'Best mAP@0.5':<14} {'Checkpoints':<12}")
    print("-" * 70)
    
    for model_name, data in report['models'].items():
        print(f"{data['model']:<15} {data['status']:<15} {data['epochs_completed']:<12} {data['best_map50']:<14.4f} {data['checkpoints']:<12}")
    
    # Save report
    os.makedirs('results', exist_ok=True)
    with open('results/training_status_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nStatus report saved to: results/training_status_report.json")
    
    return report


def main():
    """Main execution"""
    
    parser = argparse.ArgumentParser(description='Resume Training from Checkpoints')
    parser.add_argument('--list', action='store_true', help='List all available checkpoints')
    parser.add_argument('--model', type=str, help='Model to resume (yolov8n, yolov13n, rtdetr)')
    parser.add_argument('--checkpoint', type=str, help='Specific checkpoint path')
    parser.add_argument('--epochs', type=int, default=10, help='Additional epochs to train')
    parser.add_argument('--all', action='store_true', help='Resume all models')
    parser.add_argument('--status', action='store_true', help='Show training status')
    
    args = parser.parse_args()
    
    if args.list:
        list_available_checkpoints()
    
    elif args.status:
        generate_resume_status_report()
    
    elif args.all:
        resume_all_models(extra_epochs=args.epochs)
    
    elif args.model:
        resume_model(args.model, checkpoint_path=args.checkpoint, extra_epochs=args.epochs)
    
    else:
        print("Resume Training Script")
        print("-" * 80)
        print("Usage:")
        print("  --list              List all available checkpoints")
        print("  --status            Show training status report")
        print("  --model MODEL       Resume specific model (yolov8n, yolov13n, rtdetr)")
        print("  --checkpoint PATH   Specify checkpoint path (optional)")
        print("  --epochs N          Additional epochs (default: 10)")
        print("  --all               Resume all models")
        print()
        print("Examples:")
        print("  python3 resume_training.py --list")
        print("  python3 resume_training.py --model yolov8n --epochs 20")
        print("  python3 resume_training.py --all --epochs 15")
        print("  python3 resume_training.py --status")


if __name__ == "__main__":
    main()
