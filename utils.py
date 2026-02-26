"""
Utility functions for the object detection comparison project
"""
import os
import json
import torch
from datetime import datetime


def check_environment():
    """Check if environment is properly set up"""
    print("\n" + "="*70)
    print("Environment Check")
    print("="*70)
    
    # Check Python version
    import sys
    print(f"Python version: {sys.version}")
    
    # Check PyTorch
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU device: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Check key packages
    packages = [
        'ultralytics',
        'transformers',
        'roboflow',
        'pycocotools',
        'cv2',
        'PIL',
        'numpy',
        'pandas',
        'matplotlib',
        'seaborn'
    ]
    
    print("\nInstalled packages:")
    for package in packages:
        try:
            if package == 'cv2':
                import cv2
                version = cv2.__version__
            elif package == 'PIL':
                from PIL import Image
                import PIL
                version = PIL.__version__
            else:
                module = __import__(package)
                version = getattr(module, '__version__', 'unknown')
            print(f"  ✓ {package}: {version}")
        except ImportError:
            print(f"  ✗ {package}: NOT INSTALLED")
    
    # Check Detectron2
    try:
        import detectron2
        print(f"  ✓ detectron2: {detectron2.__version__}")
    except ImportError:
        print(f"  ⚠ detectron2: NOT INSTALLED (Faster R-CNN won't work)")
    
    print("="*70 + "\n")


def get_dataset_info(dataset_path):
    """Get information about a dataset"""
    info = {
        'path': dataset_path,
        'format': None,
        'splits': [],
        'num_classes': 0,
        'class_names': [],
        'num_images': {}
    }
    
    # Check format
    if os.path.exists(os.path.join(dataset_path, 'train', '_annotations.coco.json')):
        info['format'] = 'COCO'
        
        # Load COCO annotations
        ann_file = os.path.join(dataset_path, 'train', '_annotations.coco.json')
        with open(ann_file, 'r') as f:
            coco_data = json.load(f)
        
        info['num_classes'] = len(coco_data['categories'])
        info['class_names'] = [cat['name'] for cat in coco_data['categories']]
        
        # Count images in each split
        for split in ['train', 'valid', 'test']:
            split_ann = os.path.join(dataset_path, split, '_annotations.coco.json')
            if os.path.exists(split_ann):
                info['splits'].append(split)
                with open(split_ann, 'r') as f:
                    data = json.load(f)
                info['num_images'][split] = len(data['images'])
    
    elif os.path.exists(os.path.join(dataset_path, 'data.yaml')):
        info['format'] = 'YOLO'
        
        import yaml
        with open(os.path.join(dataset_path, 'data.yaml'), 'r') as f:
            yaml_data = yaml.safe_load(f)
        
        info['num_classes'] = yaml_data.get('nc', 0)
        info['class_names'] = yaml_data.get('names', [])
        
        # Count images in each split
        for split in ['train', 'valid', 'test']:
            img_dir = os.path.join(dataset_path, split, 'images')
            if os.path.exists(img_dir):
                info['splits'].append(split)
                info['num_images'][split] = len([f for f in os.listdir(img_dir) 
                                                if f.endswith(('.jpg', '.png', '.jpeg'))])
    
    return info


def print_dataset_info(dataset_path):
    """Print dataset information"""
    info = get_dataset_info(dataset_path)
    
    print("\n" + "="*70)
    print("Dataset Information")
    print("="*70)
    print(f"Path: {info['path']}")
    print(f"Format: {info['format']}")
    print(f"Number of classes: {info['num_classes']}")
    print(f"Class names: {', '.join(info['class_names'])}")
    print(f"\nSplits:")
    for split in info['splits']:
        print(f"  {split}: {info['num_images'][split]} images")
    print("="*70 + "\n")
    
    return info


def estimate_training_time(dataset_path, model_name, epochs=100):
    """Estimate training time for a model"""
    info = get_dataset_info(dataset_path)
    num_train_images = info['num_images'].get('train', 0)
    
    # Rough estimates (in minutes per epoch)
    # These are very rough and depend on hardware
    time_per_epoch = {
        'faster_rcnn': 5.0 if torch.cuda.is_available() else 15.0,
        'yolo': 2.0 if torch.cuda.is_available() else 8.0,
        'detr': 10.0 if torch.cuda.is_available() else 30.0,
        'rtdetr': 3.0 if torch.cuda.is_available() else 12.0,
    }
    
    # Adjust based on dataset size
    size_factor = num_train_images / 1000.0  # Normalized to 1000 images
    
    estimated_time = time_per_epoch.get(model_name, 5.0) * epochs * size_factor
    
    hours = int(estimated_time // 60)
    minutes = int(estimated_time % 60)
    
    print(f"\nEstimated training time for {model_name}:")
    print(f"  {hours} hours {minutes} minutes")
    print(f"  (Based on {num_train_images} training images, {epochs} epochs)")
    print(f"  Using: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print("  Note: This is a rough estimate and may vary significantly\n")


def save_config_snapshot(output_dir):
    """Save a snapshot of configuration used"""
    from config import TRAINING_CONFIG, MODEL_VERSIONS
    
    snapshot = {
        'timestamp': datetime.now().isoformat(),
        'training_config': TRAINING_CONFIG,
        'model_versions': MODEL_VERSIONS,
        'pytorch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
    }
    
    os.makedirs(output_dir, exist_ok=True)
    
    snapshot_file = os.path.join(output_dir, 'config_snapshot.json')
    with open(snapshot_file, 'w') as f:
        json.dump(snapshot, f, indent=2)
    
    print(f"Configuration snapshot saved to: {snapshot_file}")


def clean_outputs(confirm=True):
    """Clean output directories"""
    if confirm:
        response = input("This will delete all outputs and results. Continue? (yes/no): ")
        if response.lower() != 'yes':
            print("Cancelled")
            return
    
    import shutil
    
    dirs_to_clean = ['./outputs', './results']
    
    for dir_path in dirs_to_clean:
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)
            print(f"Removed: {dir_path}")
    
    print("✓ Outputs cleaned")


def list_available_models():
    """List all available model versions"""
    from config import MODEL_VERSIONS
    
    print("\n" + "="*70)
    print("Available Model Versions")
    print("="*70)
    
    for model_type, versions in MODEL_VERSIONS.items():
        print(f"\n{model_type.upper()}:")
        for name, version in versions.items():
            print(f"  {name}: {version}")
    
    print("="*70 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Utility script for object detection comparison')
    parser.add_argument('--check-env', action='store_true', 
                       help='Check environment setup')
    parser.add_argument('--dataset-info', type=str, 
                       help='Show dataset information')
    parser.add_argument('--estimate-time', type=str, nargs=3,
                       metavar=('DATASET', 'MODEL', 'EPOCHS'),
                       help='Estimate training time')
    parser.add_argument('--list-models', action='store_true',
                       help='List available model versions')
    parser.add_argument('--clean', action='store_true',
                       help='Clean output directories')
    
    args = parser.parse_args()
    
    if args.check_env:
        check_environment()
    
    if args.dataset_info:
        print_dataset_info(args.dataset_info)
    
    if args.estimate_time:
        dataset, model, epochs = args.estimate_time
        estimate_training_time(dataset, model, int(epochs))
    
    if args.list_models:
        list_available_models()
    
    if args.clean:
        clean_outputs()
    
    if not any([args.check_env, args.dataset_info, args.estimate_time, 
                args.list_models, args.clean]):
        parser.print_help()
