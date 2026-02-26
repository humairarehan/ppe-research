"""
Models package for object detection comparison
"""

from .faster_rcnn_trainer import FasterRCNNTrainer
from .yolo_trainer import YOLOTrainer
from .detr_trainer import DETRTrainer
from .rtdetr_trainer import RTDETRTrainer

__all__ = [
    'FasterRCNNTrainer',
    'YOLOTrainer',
    'DETRTrainer',
    'RTDETRTrainer',
]
