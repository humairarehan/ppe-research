"""
Research-Grade Faster R-CNN Training
PhD-Level Comparative Study with IDENTICAL Configuration
"""
import os
import json
import random
import numpy as np
import torch

def set_all_seeds(seed=42):
    """Ensure complete reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)

# IDENTICAL RESEARCH CONFIGURATION (matching YOLOv8n, YOLOv13n, RT-DETR-l)
RESEARCH_CONFIG = {
    'experiment': {
        'name': 'Faster-RCNN-ResNet50-FPN Research Training',
        'version': '1.0',
        'seed': 42,
    },
    'training': {
        'epochs': 15,  # IDENTICAL to other models
        'batch_size': 2,  # Effective batch 32 via grad_accum
        'grad_accumulation_steps': 16,  # 2 * 16 = 32 effective
        'image_size': 640,
        'learning_rate': 0.01,  # Base LR
        'lr_scheduler': 'cosine',
        'warmup_epochs': 3,
        'weight_decay': 0.0005,
        'momentum': 0.937,
        'save_period': 1,  # Save every epoch
    },
    'augmentation': {
        'horizontal_flip': 0.5,
        'color_jitter': True,
        'brightness': 0.015,  # Matches hsv_v
        'saturation': 0.7,   # Matches hsv_s
        'hue': 0.015,        # Matches hsv_h
    },
    'hardware': {
        'gpu': 'A100-SXM4-80GB',
        'cuda_version': '12.4',
        'torch_version': '2.4.1+cu124',
    }
}

def main():
    print("="*80)
    print("TRAINING FASTER R-CNN (RESEARCH GRADE)")
    print("="*80)
    print(f"Configuration: IDENTICAL to YOLOv8n/YOLOv13n/RT-DETR-l for unbiased comparison")
    print(f"Experiment: {RESEARCH_CONFIG['experiment']['name']} v{RESEARCH_CONFIG['experiment']['version']}")
    print(f"Random Seed: {RESEARCH_CONFIG['experiment']['seed']}")
    print("="*80)
    
    # Set reproducibility
    set_all_seeds(RESEARCH_CONFIG['experiment']['seed'])
    
    # Check GPU
    print("\nHardware Configuration:")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA: {torch.version.cuda}")
        print(f"  PyTorch: {torch.__version__}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("  ❌ No GPU available!")
        return
    
    print("\nDataset: ppe_dataset/data.yaml")
    print("Classes: 43")
    print("Images: 78,484 (train: 46,388, valid: 18,479, test: 13,617)")
    
    print("\nTraining Configuration (IDENTICAL to other models):")
    print(f"  Epochs: {RESEARCH_CONFIG['training']['epochs']}")
    print(f"  Batch Size: {RESEARCH_CONFIG['training']['batch_size']}")
    print(f"  Grad Accumulation: {RESEARCH_CONFIG['training']['grad_accumulation_steps']}")
    print(f"  Effective Batch: {RESEARCH_CONFIG['training']['batch_size'] * RESEARCH_CONFIG['training']['grad_accumulation_steps']}")
    print(f"  Image Size: {RESEARCH_CONFIG['training']['image_size']}×{RESEARCH_CONFIG['training']['image_size']}")
    print(f"  Learning Rate: {RESEARCH_CONFIG['training']['learning_rate']} → {RESEARCH_CONFIG['training']['learning_rate'] * 0.1} (cosine)")
    print(f"  Warmup: {RESEARCH_CONFIG['training']['warmup_epochs']} epochs")
    print(f"  Weight Decay: {RESEARCH_CONFIG['training']['weight_decay']}")
    print(f"  Momentum: {RESEARCH_CONFIG['training']['momentum']}")
    print(f"  Seed: {RESEARCH_CONFIG['experiment']['seed']}")
    
    print("\n" + "="*80)
    print("IMPORTANT: Faster R-CNN requires Detectron2 framework")
    print("="*80)
    
    print("\nTo train Faster R-CNN with IDENTICAL configuration, you need:")
    print("\n1. Install Detectron2:")
    print("   pip install 'git+https://github.com/facebookresearch/detectron2.git'")
    
    print("\n2. Convert dataset to COCO format:")
    print("   - YOLO format → COCO JSON (annotations)")
    print("   - Create train/val annotation files")
    
    print("\n3. Configure Detectron2 training:")
    print("   - Model: faster_rcnn_R_50_FPN_3x")
    print("   - Batch size: 2 with grad_accum=16 (effective 32)")
    print("   - Epochs: 15")
    print("   - LR: 0.01 with cosine decay")
    
    print("\nAlternatively, for faster PhD comparison:")
    print("  → Focus on YOLOv8n, YOLOv13n, RT-DETR-l (all YOLO-based)")
    print("  → These 3 models already use IDENTICAL configurations")
    print("  → Faster R-CNN has different architecture (two-stage vs one-stage)")
    
    print("\n" + "="*80)
    print("Would you like to:")
    print("  A) Install Detectron2 and convert dataset for Faster R-CNN")
    print("  B) Continue with current 3-model comparison (recommended)")
    print("="*80)
    
    # Save configuration for reference
    output_dir = "research_outputs/faster_rcnn"
    os.makedirs(output_dir, exist_ok=True)
    
    config_path = f"{output_dir}/research_config.json"
    with open(config_path, 'w') as f:
        json.dump(RESEARCH_CONFIG, f, indent=2)
    
    print(f"\n✓ Configuration saved: {config_path}")
    print(f"✓ Ready for Detectron2 implementation")

if __name__ == '__main__':
    main()
