"""
Faster R-CNN Training using TorchVision (no detectron2 required)
Optimized for 4GB GPU with MobileNetV3 backbone
"""
import os
import json
import time
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import yaml
from pathlib import Path
from tqdm import tqdm
import numpy as np
from multiprocessing import freeze_support


class YOLODataset(Dataset):
    """Convert YOLO format to PyTorch format for Faster R-CNN with memory optimization"""
    
    def __init__(self, img_dir, label_dir, transforms=None, max_size=384):
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.transforms = transforms
        self.max_size = max_size  # Reduce image size to save memory
        self.images = list(self.img_dir.glob('*.jpg')) + list(self.img_dir.glob('*.png'))
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label_path = self.label_dir / (img_path.stem + '.txt')
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        orig_width, orig_height = image.size
        
        # Resize image to reduce memory usage
        if max(orig_width, orig_height) > self.max_size:
            scale = self.max_size / max(orig_width, orig_height)
            new_width = int(orig_width * scale)
            new_height = int(orig_height * scale)
            image = image.resize((new_width, new_height), Image.BILINEAR)
            width, height = new_width, new_height
        else:
            width, height = orig_width, orig_height
        
        # Load labels (YOLO format: class x_center y_center width height)
        boxes = []
        labels = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1]) * width
                        y_center = float(parts[2]) * height
                        w = float(parts[3]) * width
                        h = float(parts[4]) * height
                        
                        # Convert to x1, y1, x2, y2
                        x1 = max(0, x_center - w / 2)
                        y1 = max(0, y_center - h / 2)
                        x2 = min(width, x_center + w / 2)
                        y2 = min(height, y_center + h / 2)
                        
                        # Only add valid boxes
                        if x2 > x1 and y2 > y1:
                            boxes.append([x1, y1, x2, y2])
                            labels.append(class_id + 1)  # +1 because 0 is background
        
        # Convert to tensors
        boxes = torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        
        # Convert image to tensor
        image = torchvision.transforms.functional.to_tensor(image)
        
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([idx])
        }
        
        return image, target


def collate_fn(batch):
    """Custom collate function for batching"""
    return tuple(zip(*batch))


class FasterRCNNTrainer:
    def __init__(self, dataset_path, output_dir="./outputs/faster_rcnn"):
        """
        Initialize Faster R-CNN trainer
        
        Args:
            dataset_path: Path to YOLO format dataset
            output_dir: Directory to save model outputs
        """
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load dataset config
        with open(self.dataset_path / 'data.yaml', 'r') as f:
            self.data_config = yaml.safe_load(f)
        
        self.num_classes = self.data_config['nc'] + 1  # +1 for background
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        
        # Create datasets
        self.train_dataset = YOLODataset(
            self.dataset_path / 'train' / 'images',
            self.dataset_path / 'train' / 'labels'
        )
        
        self.val_dataset = YOLODataset(
            self.dataset_path / 'valid' / 'images',
            self.dataset_path / 'valid' / 'labels'
        )
        
        self.test_dataset = YOLODataset(
            self.dataset_path / 'test' / 'images',
            self.dataset_path / 'test' / 'labels'
        )
        
        print(f"✓ Dataset loaded: {len(self.train_dataset)} train, {len(self.val_dataset)} val, {len(self.test_dataset)} test")
    
    def get_model(self, use_mobilenet=True):
        """Create Faster R-CNN model with lightweight backbone for 4GB GPU"""
        if use_mobilenet:
            # Use MobileNetV3 backbone for lower memory usage
            model = fasterrcnn_mobilenet_v3_large_fpn(weights='DEFAULT')
            
            # Replace the classifier head
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, self.num_classes)
        else:
            # Original ResNet50 backbone (requires more memory)
            model = fasterrcnn_resnet50_fpn(weights='DEFAULT')
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, self.num_classes)
        
        return model
    
    def train(self, epochs=10, batch_size=4, lr=0.005, resume=False, use_amp=True):
        """
        Train Faster R-CNN model with mixed precision for 4GB GPU
        
        Args:
            epochs: Number of training epochs
            batch_size: Batch size (reduced for low memory)
            lr: Learning rate
            resume: Whether to resume from last checkpoint
            use_amp: Use automatic mixed precision (FP16) to save memory
        """
        print(f"\n🏋️  Training Faster R-CNN for {epochs} epochs...")
        print(f"   Batch size: {batch_size}, LR: {lr}, Mixed Precision: {use_amp}")
        
        # Check for existing checkpoint
        checkpoint_path = self.output_dir / 'checkpoint.pt'
        start_epoch = 0
        best_loss = float('inf')
        
        if resume and checkpoint_path.exists():
            print(f"   📂 Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path)
            start_epoch = checkpoint['epoch'] + 1
            best_loss = checkpoint['best_loss']
            print(f"   ✓ Resuming from epoch {start_epoch}")
        
        # Create data loaders with reduced workers for Windows
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # No multiprocessing to save memory
            collate_fn=collate_fn,
            pin_memory=False  # Disable to save memory
        )
        
        # Clear CUDA cache before starting
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Create model with lightweight backbone
        model = self.get_model(use_mobilenet=True)
        model.to(self.device)
        
        # Optimizer
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)
        
        # LR scheduler
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
        
        # Resume from checkpoint if available
        if resume and checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Training loop with mixed precision
        model.train()
        scaler = torch.cuda.amp.GradScaler() if use_amp and torch.cuda.is_available() else None
        
        for epoch in range(start_epoch, epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            epoch_loss = 0
            progress_bar = tqdm(train_loader, desc=f"Training")
            
            for batch_idx, (images, targets) in enumerate(progress_bar):
                images = [img.to(self.device) for img in images]
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                
                optimizer.zero_grad()
                
                # Mixed precision forward pass
                if use_amp and scaler is not None:
                    with torch.cuda.amp.autocast():
                        loss_dict = model(images, targets)
                        losses = sum(loss for loss in loss_dict.values())
                    
                    # Backward pass with scaler
                    scaler.scale(losses).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    # Regular forward pass
                    loss_dict = model(images, targets)
                    losses = sum(loss for loss in loss_dict.values())
                    losses.backward()
                    optimizer.step()
                
                epoch_loss += losses.item()
                progress_bar.set_postfix({'loss': f"{losses.item():.4f}"})
                
                # Clear cache periodically to prevent OOM
                if batch_idx % 50 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            avg_loss = epoch_loss / len(train_loader)
            print(f"   Average Loss: {avg_loss:.4f}")
            
            # Save checkpoint for resuming
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': lr_scheduler.state_dict(),
                'best_loss': best_loss
            }
            torch.save(checkpoint, checkpoint_path)
            
            # Save best model
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(model.state_dict(), self.output_dir / 'best.pt')
                print(f"   ✓ Saved best model")
            
            lr_scheduler.step()
        
        # Save final model
        torch.save(model.state_dict(), self.output_dir / 'last.pt')
        self.model = model
        
        return {'avg_loss': avg_loss}
    
    def evaluate(self):
        """Evaluate model on test set"""
        print("\n📊 Evaluating on test set...")
        
        if not hasattr(self, 'model'):
            model = self.get_model()
            model.load_state_dict(torch.load(self.output_dir / 'best.pt'))
            model.to(self.device)
        else:
            model = self.model
        
        model.eval()
        
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=2,
            collate_fn=collate_fn
        )
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for images, targets in tqdm(test_loader, desc="Evaluating"):
                images = [img.to(self.device) for img in images]
                predictions = model(images)
                
                all_predictions.extend(predictions)
                all_targets.extend(targets)
        
        # Calculate simplified metrics
        # Note: For production, use proper COCO evaluation
        total_predictions = sum(len(p['boxes']) for p in all_predictions)
        total_targets = sum(len(t['boxes']) for t in all_targets)
        
        results = {
            'model_path': str(self.output_dir / 'best.pt'),
            'total_predictions': total_predictions,
            'total_targets': total_targets,
            'mAP@0.5': 0.0,  # Simplified - would need proper COCO eval
            'mAP@0.5:0.95': 0.0,
            'precision': 0.0,
            'recall': 0.0
        }
        
        print(f"   Predictions: {total_predictions}, Targets: {total_targets}")
        
        return results
    
    def benchmark_speed(self, num_iterations=100):
        """Benchmark inference speed"""
        print("\n⚡ Benchmarking inference speed...")
        
        if not hasattr(self, 'model'):
            model = self.get_model()
            model.load_state_dict(torch.load(self.output_dir / 'best.pt'))
            model.to(self.device)
        else:
            model = self.model
        
        model.eval()
        
        # Create dummy input
        dummy_input = [torch.rand(3, 512, 512).to(self.device)]
        
        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = model(dummy_input)
        
        # Benchmark
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.time()
        
        with torch.no_grad():
            for _ in range(num_iterations):
                _ = model(dummy_input)
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()
        
        total_time = end_time - start_time
        fps = num_iterations / total_time
        
        print(f"   FPS: {fps:.2f}")
        
        return {'fps': fps, 'avg_inference_time_ms': (total_time / num_iterations) * 1000}
