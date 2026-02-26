"""
Research-Grade Faster R-CNN Training with Detectron2
IDENTICAL Configuration to YOLOv8n/YOLOv13n/RT-DETR-l
"""
import os
import json
import random
import numpy as np
import torch
from datetime import datetime

def set_all_seeds(seed=42):
    """Ensure complete reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# IDENTICAL RESEARCH CONFIGURATION
RESEARCH_CONFIG = {
    'experiment': {
        'name': 'Faster-RCNN-ResNet50-FPN',
        'version': '1.0',
        'seed': 42,
    },
    'training': {
        'epochs': 15,  # Full training for best results
        'batch_size': 16,  # Maximized to utilize A100 VRAM fully
        'grad_accumulation': 2,  # Effective batch = 32
        'image_size': 640,
        'base_lr': 0.005,  # Scaled for batch size 4
        'lr_scheduler': 'cosine',
        'warmup_iters': 3000,  # ~3 epochs for 46k images
        'weight_decay': 0.0005,
        'momentum': 0.937,
        'checkpoint_period': 1,  # Save every epoch
        'grad_clip_norm': 1.0,  # Prevent exploding gradients
    },
    'augmentation': {
        'horizontal_flip': 0.5,
        'brightness': [0.985, 1.015],  # ±1.5% (matches hsv_v=0.015)
        'saturation': [0.3, 1.7],      # ±70% (matches hsv_s=0.7)
        'hue': [-0.015, 0.015],        # ±1.5% (matches hsv_h=0.015)
    },
}

def main():
    print("="*80)
    print("TRAINING FASTER R-CNN (Detectron2)")
    print("="*80)
    print(f"Experiment: {RESEARCH_CONFIG['experiment']['name']} v{RESEARCH_CONFIG['experiment']['version']}")
    print(f"Random Seed: {RESEARCH_CONFIG['experiment']['seed']}")
    print("="*80)
    
    # Set reproducibility
    set_all_seeds(RESEARCH_CONFIG['experiment']['seed'])
    
    try:
        from detectron2.engine import DefaultTrainer
        from detectron2.config import get_cfg
        from detectron2 import model_zoo
        from detectron2.data import DatasetCatalog, MetadataCatalog
        from detectron2.data.datasets import register_coco_instances
        from detectron2.evaluation import COCOEvaluator, inference_on_dataset
        from detectron2.data import build_detection_test_loader
    except ImportError:
        print("\n❌ Detectron2 not installed!")
        print("\nInstall with:")
        print("  pip install 'git+https://github.com/facebookresearch/detectron2.git'")
        print("\nOr on RunPod:")
        print("  python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'")
        return
    
    # Check GPU
    print("\nHardware Configuration:")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA: {torch.version.cuda}")
        print(f"  PyTorch: {torch.__version__}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  VRAM: {vram_gb:.1f} GB")
        temp = os.popen("nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader").read().strip()
        print(f"  Temperature: {temp}°C")
    else:
        print("  ❌ No GPU available!")
        return
    
    # Register datasets
    print("\nRegistering COCO datasets...")
    dataset_root = "ppe_dataset"
    coco_root = "ppe_dataset_coco"
    
    # Check if COCO conversion is done
    train_json = os.path.join(coco_root, "train_annotations.json")
    valid_json = os.path.join(coco_root, "valid_annotations.json")
    
    if not os.path.exists(train_json) or not os.path.exists(valid_json):
        print(f"\n❌ COCO annotations not found!")
        print(f"\nRun conversion first:")
        print(f"  python convert_yolo_to_coco.py")
        return
    
    # Register datasets
    register_coco_instances("ppe_train", {}, train_json, os.path.join(dataset_root, "train/images"))
    register_coco_instances("ppe_valid", {}, valid_json, os.path.join(dataset_root, "valid/images"))
    
    # Load number of classes from COCO JSON
    with open(train_json, 'r') as f:
        coco_data = json.load(f)
    num_classes = len(coco_data['categories'])
    
    print(f"✓ Registered: ppe_train, ppe_valid")
    print(f"✓ Classes: {num_classes}")
    
    # Configure Detectron2
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    
    # Dataset
    cfg.DATASETS.TRAIN = ("ppe_train",)
    cfg.DATASETS.TEST = ("ppe_valid",)
    cfg.DATALOADER.NUM_WORKERS = 8  # Increased to maximize GPU utilization
    
    # Model
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 512  # RoI batch size
    
    # Training - IDENTICAL to other models
    cfg.SOLVER.IMS_PER_BATCH = RESEARCH_CONFIG['training']['batch_size']
    cfg.SOLVER.BASE_LR = RESEARCH_CONFIG['training']['base_lr']
    cfg.SOLVER.WARMUP_ITERS = RESEARCH_CONFIG['training']['warmup_iters']
    cfg.SOLVER.WEIGHT_DECAY = RESEARCH_CONFIG['training']['weight_decay']
    cfg.SOLVER.MOMENTUM = RESEARCH_CONFIG['training']['momentum']
    cfg.SOLVER.CLIP_GRADIENTS.ENABLED = True
    cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE = "norm"
    cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE = 1.0  # Prevent gradient explosion
    
    # Enable mixed precision (AMP) for faster training
    cfg.SOLVER.AMP.ENABLED = True
    
    # Calculate iterations for epochs
    # train_images = 46,388, batch_size = 2, grad_accum = 16 (effective 32)
    train_images = 46388
    effective_batch = RESEARCH_CONFIG['training']['batch_size'] * RESEARCH_CONFIG['training']['grad_accumulation']
    iters_per_epoch = train_images // effective_batch
    max_iter = iters_per_epoch * RESEARCH_CONFIG['training']['epochs']
    
    cfg.SOLVER.MAX_ITER = max_iter
    cfg.SOLVER.STEPS = (int(max_iter * 0.8), int(max_iter * 0.95))  # LR decay steps
    cfg.SOLVER.CHECKPOINT_PERIOD = iters_per_epoch  # Save every epoch
    cfg.SOLVER.CLIP_GRADIENTS.ENABLED = True
    cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE = "norm"
    cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE = RESEARCH_CONFIG['training']['grad_clip_norm']
    
    # Input
    cfg.INPUT.MIN_SIZE_TRAIN = (RESEARCH_CONFIG['training']['image_size'],)
    cfg.INPUT.MAX_SIZE_TRAIN = RESEARCH_CONFIG['training']['image_size']
    cfg.INPUT.MIN_SIZE_TEST = RESEARCH_CONFIG['training']['image_size']
    cfg.INPUT.MAX_SIZE_TEST = RESEARCH_CONFIG['training']['image_size']
    
    # Augmentation - IDENTICAL
    cfg.INPUT.RANDOM_FLIP = "horizontal"
    cfg.INPUT.BRIGHTNESS = RESEARCH_CONFIG['augmentation']['brightness']
    cfg.INPUT.SATURATION = RESEARCH_CONFIG['augmentation']['saturation']
    cfg.INPUT.HUE = RESEARCH_CONFIG['augmentation']['hue']
    
    # Output
    output_dir = "research_outputs/faster_rcnn/experiment_v1.0"
    cfg.OUTPUT_DIR = output_dir
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    # Seed
    cfg.SEED = RESEARCH_CONFIG['experiment']['seed']
    
    # Save config
    with open(os.path.join(output_dir, "config.yaml"), "w") as f:
        f.write(cfg.dump())
    
    print("\nTraining Configuration (Adapted for Detectron2):")
    print(f"  Epochs: {RESEARCH_CONFIG['training']['epochs']}")
    print(f"  Iterations: {max_iter:,} ({iters_per_epoch:,} per epoch)")
    print(f"  Batch Size: {RESEARCH_CONFIG['training']['batch_size']}")
    print(f"  Note: Detectron2 doesn't support grad accumulation")
    print(f"  Image Size: {RESEARCH_CONFIG['training']['image_size']}×{RESEARCH_CONFIG['training']['image_size']}")
    print(f"  Base LR: {RESEARCH_CONFIG['training']['base_lr']} (adjusted for batch=2)")
    print(f"  Grad Clip: {RESEARCH_CONFIG['training']['grad_clip_norm']}")
    print(f"  Warmup: {RESEARCH_CONFIG['training']['warmup_iters']} iterations")
    print(f"  Weight Decay: {RESEARCH_CONFIG['training']['weight_decay']}")
    print(f"  Momentum: {RESEARCH_CONFIG['training']['momentum']}")
    print(f"  Seed: {RESEARCH_CONFIG['experiment']['seed']}")
    print(f"  Output: {output_dir}")
    
    print("\n" + "="*80)
    print("STARTING TRAINING")
    print("="*80)
    
    # Check if we should resume from checkpoint
    checkpoint_file = os.path.join(output_dir, "last_checkpoint")
    resume_training = os.path.exists(checkpoint_file)
    
    if resume_training:
        with open(checkpoint_file, 'r') as f:
            last_ckpt = f.read().strip()
        print(f"📥 RESUMING from checkpoint: {last_ckpt}")
        print(f"   You can increase epochs in script and restart to continue training")
    else:
        print(f"🆕 STARTING fresh training")
    
    start_time = datetime.now()
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Train (automatically resumes if checkpoint exists)
    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=resume_training)
    trainer.train()
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE - RUNNING EVALUATION")
    print("="*80)
    
    # Evaluate on validation set
    print("\nEvaluating on validation set...")
    evaluator = COCOEvaluator("ppe_valid", output_dir=output_dir)
    val_loader = build_detection_test_loader(cfg, "ppe_valid")
    eval_results = inference_on_dataset(trainer.model, val_loader, evaluator)
    
    # Extract metrics
    coco_metrics = eval_results.get('bbox', {})
    
    print("\n" + "="*80)
    print("FINAL METRICS")
    print("="*80)
    print(f"mAP50-95 (AP):     {coco_metrics.get('AP', 0):.3f}")
    print(f"mAP50 (AP50):      {coco_metrics.get('AP50', 0):.3f}")
    print(f"mAP75 (AP75):      {coco_metrics.get('AP75', 0):.3f}")
    print(f"AP Small:          {coco_metrics.get('APs', 0):.3f}")
    print(f"AP Medium:         {coco_metrics.get('APm', 0):.3f}")
    print(f"AP Large:          {coco_metrics.get('APl', 0):.3f}")
    print("="*80)
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"End time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Duration: {duration}")
    print(f"Output: {output_dir}")
    
    # Save training summary
    summary = {
        'experiment': RESEARCH_CONFIG['experiment'],
        'training': RESEARCH_CONFIG['training'],
        'augmentation': RESEARCH_CONFIG['augmentation'],
        'results': {
            'start_time': start_time.isoformat(),
            'end_time': end_time.isoformat(),
            'duration_seconds': duration.total_seconds(),
            'duration_hours': duration.total_seconds() / 3600,
        },
        'metrics': {
            'mAP50-95': coco_metrics.get('AP', 0),
            'mAP50': coco_metrics.get('AP50', 0),
            'mAP75': coco_metrics.get('AP75', 0),
            'AP_small': coco_metrics.get('APs', 0),
            'AP_medium': coco_metrics.get('APm', 0),
            'AP_large': coco_metrics.get('APl', 0),
        },
        'hardware': {
            'gpu': torch.cuda.get_device_name(0),
            'cuda': torch.version.cuda,
            'pytorch': torch.__version__,
        }
    }
    
    with open(os.path.join(output_dir, "training_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"✓ Summary saved: {output_dir}/training_summary.json")
    print("="*80)

if __name__ == '__main__':
    main()
