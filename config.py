"""
Configuration file for training parameters and model settings
Modify these values to customize your training
"""

# Dataset Configuration
DATASET_CONFIG = {
    'batch_size': {
        'faster_rcnn': 2,
        'yolo': 16,
        'detr': 2,
        'rtdetr': 8
    },
    'image_size': {
        'faster_rcnn': None,  # Uses original size
        'yolo': 640,
        'detr': 800,
        'rtdetr': 640
    }
}

# Training Configuration
TRAINING_CONFIG = {
    'faster_rcnn': {
        'max_iter': 3000,
        'base_lr': 0.00025,
        'checkpoint_period': 500,
        'eval_period': 500,
        'batch_size_per_image': 128,
    },
    'yolo': {
        'epochs': 100,
        'batch': 16,
        'imgsz': 640,
        'patience': 50,
        'optimizer': 'auto',
        'lr0': 0.01,
        'lrf': 0.01,
    },
    'detr': {
        'epochs': 100,
        'batch': 2,
        'learning_rate': 1e-4,
        'weight_decay': 1e-4,
        'lr_scheduler': 'cosine',
    },
    'rtdetr': {
        'epochs': 100,
        'batch': 8,
        'imgsz': 640,
        'patience': 50,
        'optimizer': 'auto',
    }
}

# Model Versions
MODEL_VERSIONS = {
    'yolo': {
        'nano': 'yolov8n',
        'small': 'yolov8s',
        'medium': 'yolov8m',
        'large': 'yolov8l',
        'xlarge': 'yolov8x',
        # YOLOv11
        'v11_nano': 'yolov11n',
        'v11_small': 'yolov11s',
        'v11_medium': 'yolov11m',
        'v11_large': 'yolov11l',
        'v11_xlarge': 'yolov11x',
    },
    'rtdetr': {
        'large': 'rtdetr-l',
        'xlarge': 'rtdetr-x',
    },
    'detr': {
        'resnet50': 'facebook/detr-resnet-50',
        'resnet101': 'facebook/detr-resnet-101',
    },
    'faster_rcnn': {
        'resnet50': 'COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml',
        'resnet101': 'COCO-Detection/faster_rcnn_R_101_FPN_3x.yaml',
    }
}

# Evaluation Configuration
EVAL_CONFIG = {
    'confidence_threshold': 0.5,
    'iou_threshold': 0.5,
    'benchmark_iterations': 100,
}

# Output Directories
OUTPUT_DIRS = {
    'faster_rcnn': './outputs/faster_rcnn',
    'yolo': './outputs/yolo',
    'detr': './outputs/detr',
    'rtdetr': './outputs/rtdetr',
    'results': './results',
    'datasets': './datasets',
}

# Roboflow Dataset Options
ROBOFLOW_DATASETS = {
    'ppe': {
        'workspace': 'roboflow-universe',
        'project': 'ppe-1s72j',
        'version': 1,
        'description': 'Personal Protective Equipment detection'
    },
    'hardhat': {
        'workspace': 'roboflow-100',
        'project': 'hard-hat-sample',
        'version': 2,
        'description': 'Hard hat safety detection'
    },
    'construction_safety': {
        'workspace': 'roboflow-universe',
        'project': 'construction-safety-gsnvb',
        'version': 1,
        'description': 'Construction site safety equipment'
    },
}

# Metrics to track
METRICS = [
    'mAP50',           # mAP at IoU 0.5
    'mAP50-95',        # mAP at IoU 0.5-0.95
    'precision',       # Precision
    'recall',          # Recall
    'fps',             # Frames per second
    'inference_time',  # Average inference time
    'training_time',   # Total training time
]

# Visualization Settings
VIZ_CONFIG = {
    'plot_style': 'seaborn-v0_8-whitegrid',
    'figure_size': (15, 10),
    'dpi': 300,
    'colors': {
        'faster_rcnn': 'steelblue',
        'yolo': 'coral',
        'detr': 'green',
        'rtdetr': 'purple',
    }
}
