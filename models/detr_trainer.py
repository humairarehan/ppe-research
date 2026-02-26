"""
DETR (DEtection TRansformer) Training Script using HuggingFace Transformers
"""
import os
import json
import time
import torch
from torch.utils.data import DataLoader
from transformers import (
    DetrImageProcessor,
    DetrForObjectDetection,
    TrainingArguments,
    Trainer
)
from PIL import Image
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


class CocoDetection(torch.utils.data.Dataset):
    def __init__(self, img_folder, processor, ann_file):
        self.img_folder = img_folder
        self.processor = processor
        self.coco = COCO(ann_file)
        self.img_ids = list(sorted(self.coco.imgs.keys()))

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.img_folder, img_info['file_name'])
        
        image = Image.open(img_path).convert('RGB')
        
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        # Convert annotations to required format
        boxes = []
        labels = []
        for ann in anns:
            x, y, w, h = ann['bbox']
            boxes.append([x, y, x + w, y + h])
            labels.append(ann['category_id'])
        
        target = {
            'image_id': torch.tensor([img_id]),
            'annotations': anns,
            'boxes': torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            'class_labels': torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,))
        }
        
        # Process image and target
        encoding = self.processor(images=image, annotations=target, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze()
        target = encoding["labels"][0]
        
        return {
            'pixel_values': pixel_values,
            'labels': target
        }

    def __len__(self):
        return len(self.img_ids)


class DETRTrainer:
    def __init__(self, dataset_path, output_dir="./outputs/detr", num_classes=None):
        """
        Initialize DETR trainer
        
        Args:
            dataset_path: Path to COCO format dataset
            output_dir: Directory to save model outputs
            num_classes: Number of classes (auto-detected if None)
        """
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Auto-detect number of classes
        if num_classes is None:
            self.num_classes = self.get_num_classes()
        else:
            self.num_classes = num_classes
        
        # Initialize processor and model
        self.processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
        self.model = DetrForObjectDetection.from_pretrained(
            "facebook/detr-resnet-50",
            num_labels=self.num_classes,
            ignore_mismatched_sizes=True
        )
        
        # Prepare datasets
        self.train_dataset, self.val_dataset = self.prepare_datasets()
    
    def get_num_classes(self):
        """Auto-detect number of classes from dataset"""
        json_file = os.path.join(self.dataset_path, "train", "_annotations.coco.json")
        with open(json_file, 'r') as f:
            coco_data = json.load(f)
        num_classes = len(coco_data['categories'])
        print(f"Auto-detected {num_classes} classes")
        return num_classes
    
    def prepare_datasets(self):
        """Prepare training and validation datasets"""
        train_json = os.path.join(self.dataset_path, "train", "_annotations.coco.json")
        train_img_dir = os.path.join(self.dataset_path, "train")
        
        val_json = os.path.join(self.dataset_path, "valid", "_annotations.coco.json")
        val_img_dir = os.path.join(self.dataset_path, "valid")
        
        train_dataset = CocoDetection(
            img_folder=train_img_dir,
            processor=self.processor,
            ann_file=train_json
        )
        
        val_dataset = CocoDetection(
            img_folder=val_img_dir,
            processor=self.processor,
            ann_file=val_json
        )
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        
        return train_dataset, val_dataset
    
    def collate_fn(self, batch):
        """Custom collate function for DETR"""
        pixel_values = torch.stack([item['pixel_values'] for item in batch])
        labels = [item['labels'] for item in batch]
        return {
            'pixel_values': pixel_values,
            'labels': labels
        }
    
    def train(self, epochs=100, batch_size=4, learning_rate=1e-4):
        """
        Train DETR model
        
        Args:
            epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate
        """
        print("\n" + "="*70)
        print("Starting DETR Training")
        print("="*70)
        print(f"Number of classes: {self.num_classes}")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Learning rate: {learning_rate}")
        print("="*70 + "\n")
        
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            per_device_train_batch_size=batch_size,
            num_train_epochs=epochs,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",
            weight_decay=0.0001,
            save_total_limit=2,
            remove_unused_columns=False,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            push_to_hub=False,
            dataloader_num_workers=4,
            logging_steps=50,
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            data_collator=self.collate_fn,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
        )
        
        start_time = time.time()
        trainer.train()
        training_time = time.time() - start_time
        
        # Save final model
        trainer.save_model(os.path.join(self.output_dir, "final_model"))
        self.processor.save_pretrained(os.path.join(self.output_dir, "final_model"))
        
        print(f"\n✓ Training completed in {training_time:.2f} seconds")
        print(f"Model saved to: {os.path.join(self.output_dir, 'final_model')}")
        
        return {
            'training_time': training_time,
            'output_dir': self.output_dir
        }
    
    def evaluate_coco(self, model_path=None):
        """
        Evaluate model using COCO metrics
        
        Args:
            model_path: Path to trained model
        """
        if model_path is None:
            model_path = os.path.join(self.output_dir, "final_model")
        
        # Load model
        model = DetrForObjectDetection.from_pretrained(model_path)
        processor = DetrImageProcessor.from_pretrained(model_path)
        model.eval()
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        
        # Load validation annotations
        val_json = os.path.join(self.dataset_path, "valid", "_annotations.coco.json")
        coco_gt = COCO(val_json)
        
        results = []
        
        # Run inference on validation set
        val_img_dir = os.path.join(self.dataset_path, "valid")
        
        print("Running evaluation on validation set...")
        
        for img_id in coco_gt.imgs.keys():
            img_info = coco_gt.loadImgs(img_id)[0]
            img_path = os.path.join(val_img_dir, img_info['file_name'])
            
            image = Image.open(img_path).convert('RGB')
            
            inputs = processor(images=image, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = model(**inputs)
            
            # Post-process outputs
            target_sizes = torch.tensor([image.size[::-1]]).to(device)
            results_per_image = processor.post_process_object_detection(
                outputs, threshold=0.5, target_sizes=target_sizes
            )[0]
            
            # Convert to COCO format
            for score, label, box in zip(
                results_per_image["scores"],
                results_per_image["labels"],
                results_per_image["boxes"]
            ):
                x1, y1, x2, y2 = box.cpu().numpy()
                results.append({
                    "image_id": img_id,
                    "category_id": int(label),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score)
                })
        
        if len(results) == 0:
            print("No detections found!")
            return {'mAP50': 0.0, 'mAP50-95': 0.0}
        
        # Evaluate using COCO API
        coco_dt = coco_gt.loadRes(results)
        coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
        return {
            'mAP50-95': coco_eval.stats[0],
            'mAP50': coco_eval.stats[1],
            'mAP75': coco_eval.stats[2],
            'mAP_small': coco_eval.stats[3],
            'mAP_medium': coco_eval.stats[4],
            'mAP_large': coco_eval.stats[5]
        }
    
    def benchmark_speed(self, model_path=None, num_iterations=100):
        """
        Benchmark inference speed
        
        Args:
            model_path: Path to trained model
            num_iterations: Number of iterations for benchmarking
        """
        if model_path is None:
            model_path = os.path.join(self.output_dir, "final_model")
        
        model = DetrForObjectDetection.from_pretrained(model_path)
        processor = DetrImageProcessor.from_pretrained(model_path)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        
        # Load sample image
        val_img_dir = os.path.join(self.dataset_path, "valid")
        images = [f for f in os.listdir(val_img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        if len(images) == 0:
            print("No images found for benchmarking")
            return {'fps': 0, 'avg_inference_time': 0}
        
        test_image_path = os.path.join(val_img_dir, images[0])
        test_image = Image.open(test_image_path).convert('RGB')
        
        inputs = processor(images=test_image, return_tensors="pt").to(device)
        
        # Warm up
        with torch.no_grad():
            for _ in range(10):
                _ = model(**inputs)
        
        # Benchmark
        start_time = time.time()
        with torch.no_grad():
            for _ in range(num_iterations):
                _ = model(**inputs)
        
        total_time = time.time() - start_time
        avg_time = total_time / num_iterations
        fps = 1.0 / avg_time
        
        return {
            'fps': fps,
            'avg_inference_time_ms': avg_time * 1000,
            'total_time': total_time,
            'num_iterations': num_iterations
        }


def main(dataset_path, epochs=100):
    """
    Main function to train DETR
    
    Args:
        dataset_path: Path to COCO format dataset
        epochs: Number of training epochs
    """
    trainer = DETRTrainer(dataset_path)
    
    # Train
    train_results = trainer.train(epochs=epochs)
    
    # Evaluate
    print("\nEvaluating model with COCO metrics...")
    eval_results = trainer.evaluate_coco()
    
    # Benchmark speed
    print("\nBenchmarking inference speed...")
    speed_results = trainer.benchmark_speed()
    
    print("\n" + "="*70)
    print("DETR Results")
    print("="*70)
    print(f"mAP@0.5:0.95: {eval_results['mAP50-95']:.4f}")
    print(f"mAP@0.5: {eval_results['mAP50']:.4f}")
    print(f"FPS: {speed_results['fps']:.2f}")
    print(f"Avg Inference Time: {speed_results['avg_inference_time_ms']:.2f} ms")
    print("="*70)
    
    return {
        'train': train_results,
        'eval': eval_results,
        'speed': speed_results
    }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python detr_trainer.py <dataset_path> [epochs]")
        print("Example: python detr_trainer.py ./datasets/ppe_1s72j/coco 100")
        sys.exit(1)
    
    dataset_path = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    
    main(dataset_path, epochs)
