"""
Faster R-CNN Training Script using PyTorch and Detectron2
"""
import os
import json
import torch
import detectron2
from detectron2 import model_zoo
from detectron2.engine import DefaultTrainer
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.evaluation import COCOEvaluator
from detectron2.utils.logger import setup_logger
import time


class FasterRCNNTrainer:
    def __init__(self, dataset_path, output_dir="./outputs/faster_rcnn", num_classes=None):
        """
        Initialize Faster R-CNN trainer
        
        Args:
            dataset_path: Path to COCO format dataset
            output_dir: Directory to save model outputs
            num_classes: Number of classes (auto-detected if None)
        """
        setup_logger()
        
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Register dataset
        self.register_datasets()
        
        # Auto-detect number of classes if not provided
        if num_classes is None:
            self.num_classes = self.get_num_classes()
        else:
            self.num_classes = num_classes
        
        # Setup config
        self.cfg = self.setup_config()
    
    def register_datasets(self):
        """Register COCO format datasets"""
        for split in ["train", "valid", "test"]:
            dataset_name = f"safety_dataset_{split}"
            json_file = os.path.join(self.dataset_path, split, "_annotations.coco.json")
            image_root = os.path.join(self.dataset_path, split)
            
            if os.path.exists(json_file):
                try:
                    DatasetCatalog.remove(dataset_name)
                    MetadataCatalog.remove(dataset_name)
                except:
                    pass
                
                register_coco_instances(dataset_name, {}, json_file, image_root)
                print(f"Registered dataset: {dataset_name}")
    
    def get_num_classes(self):
        """Auto-detect number of classes from dataset"""
        json_file = os.path.join(self.dataset_path, "train", "_annotations.coco.json")
        with open(json_file, 'r') as f:
            coco_data = json.load(f)
        num_classes = len(coco_data['categories'])
        print(f"Auto-detected {num_classes} classes")
        return num_classes
    
    def setup_config(self):
        """Setup Detectron2 config for Faster R-CNN"""
        cfg = get_cfg()
        
        # Use Faster R-CNN with ResNet-50 FPN backbone
        cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
        ))
        
        cfg.DATASETS.TRAIN = ("safety_dataset_train",)
        cfg.DATASETS.TEST = ("safety_dataset_valid",)
        
        cfg.DATALOADER.NUM_WORKERS = 4
        
        # Use pretrained weights
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
            "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
        )
        
        # Training parameters
        cfg.SOLVER.IMS_PER_BATCH = 2
        cfg.SOLVER.BASE_LR = 0.00025
        cfg.SOLVER.MAX_ITER = 3000
        cfg.SOLVER.STEPS = (2000, 2500)
        cfg.SOLVER.GAMMA = 0.1
        cfg.SOLVER.CHECKPOINT_PERIOD = 500
        
        cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = self.num_classes
        
        cfg.OUTPUT_DIR = self.output_dir
        
        # Evaluation
        cfg.TEST.EVAL_PERIOD = 500
        
        return cfg
    
    def train(self):
        """Train the Faster R-CNN model"""
        print("\n" + "="*70)
        print("Starting Faster R-CNN Training")
        print("="*70)
        print(f"Number of classes: {self.num_classes}")
        print(f"Max iterations: {self.cfg.SOLVER.MAX_ITER}")
        print(f"Output directory: {self.output_dir}")
        print("="*70 + "\n")
        
        trainer = DefaultTrainer(self.cfg)
        trainer.resume_or_load(resume=False)
        
        start_time = time.time()
        trainer.train()
        training_time = time.time() - start_time
        
        print(f"\n✓ Training completed in {training_time:.2f} seconds")
        print(f"Model saved to: {self.output_dir}")
        
        return {
            'training_time': training_time,
            'output_dir': self.output_dir,
            'num_classes': self.num_classes
        }
    
    def evaluate(self, model_path=None):
        """Evaluate the trained model"""
        from detectron2.engine import DefaultPredictor
        
        if model_path is None:
            model_path = os.path.join(self.output_dir, "model_final.pth")
        
        self.cfg.MODEL.WEIGHTS = model_path
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        
        predictor = DefaultPredictor(self.cfg)
        
        evaluator = COCOEvaluator("safety_dataset_valid", self.cfg, False, 
                                 output_dir=self.output_dir)
        
        from detectron2.data import build_detection_test_loader
        val_loader = build_detection_test_loader(self.cfg, "safety_dataset_valid")
        
        from detectron2.engine import inference_on_dataset
        results = inference_on_dataset(predictor.model, val_loader, evaluator)
        
        return results


def main(dataset_path, max_iter=3000):
    """
    Main function to train Faster R-CNN
    
    Args:
        dataset_path: Path to COCO format dataset
        max_iter: Maximum training iterations
    """
    trainer = FasterRCNNTrainer(dataset_path)
    trainer.cfg.SOLVER.MAX_ITER = max_iter
    
    # Train
    train_results = trainer.train()
    
    # Evaluate
    print("\nEvaluating model...")
    eval_results = trainer.evaluate()
    
    print("\n" + "="*70)
    print("Faster R-CNN Results")
    print("="*70)
    print(json.dumps(eval_results, indent=2))
    
    return train_results, eval_results


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python faster_rcnn_trainer.py <dataset_path> [max_iter]")
        print("Example: python faster_rcnn_trainer.py ./datasets/ppe_1s72j/coco 3000")
        sys.exit(1)
    
    dataset_path = sys.argv[1]
    max_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    
    main(dataset_path, max_iter)
