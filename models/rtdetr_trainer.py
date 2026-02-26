"""
RT-DETR (Real-Time Detection Transformer) Training Script
Uses Ultralytics implementation which provides a simple API
"""
import os
import json
import time
from ultralytics import RTDETR
import yaml


class RTDETRTrainer:
    def __init__(self, dataset_path, model_version="rtdetr-l", output_dir="./outputs/rtdetr"):
        """
        Initialize RT-DETR trainer
        
        Args:
            dataset_path: Path to YOLO/COCO format dataset
            model_version: RT-DETR model version (rtdetr-l, rtdetr-x)
            output_dir: Directory to save model outputs
        """
        self.dataset_path = dataset_path
        self.model_version = model_version
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Create data.yaml if it doesn't exist (RT-DETR uses YOLO format)
        self.data_yaml = self.create_data_yaml()
        
        # Initialize model
        self.model = RTDETR(f'{model_version}.pt')
    
    def create_data_yaml(self):
        """Create or verify data.yaml file for RT-DETR training"""
        # Check if dataset is in YOLO format
        yolo_path = self.dataset_path
        if not os.path.exists(os.path.join(yolo_path, "train")):
            # Try to find YOLO dataset in parent directory
            parent_dir = os.path.dirname(self.dataset_path)
            yolo_candidate = os.path.join(parent_dir, "yolo")
            if os.path.exists(yolo_candidate):
                yolo_path = yolo_candidate
                self.dataset_path = yolo_path
                print(f"Using YOLO dataset at: {yolo_path}")
        
        data_yaml_path = os.path.join(yolo_path, "data.yaml")
        
        if os.path.exists(data_yaml_path):
            print(f"Using existing data.yaml: {data_yaml_path}")
            return data_yaml_path
        
        # Create data.yaml if it doesn't exist
        train_path = os.path.join(yolo_path, "train")
        valid_path = os.path.join(yolo_path, "valid")
        test_path = os.path.join(yolo_path, "test")
        
        # Try to find classes
        classes_file = os.path.join(yolo_path, "_classes.txt")
        if os.path.exists(classes_file):
            with open(classes_file, 'r') as f:
                names = [line.strip() for line in f.readlines()]
        else:
            # Try to read from existing yaml in COCO format
            coco_yaml = os.path.join(os.path.dirname(yolo_path), "coco", "data.yaml")
            if os.path.exists(coco_yaml):
                with open(coco_yaml, 'r') as f:
                    coco_data = yaml.safe_load(f)
                    names = coco_data.get('names', ['hardhat', 'person', 'vest'])
            else:
                names = ['hardhat', 'no-hardhat', 'person', 'vest', 'no-vest']
        
        data_config = {
            'path': os.path.abspath(yolo_path),
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images' if os.path.exists(test_path) else 'valid/images',
            'nc': len(names),
            'names': names
        }
        
        with open(data_yaml_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        
        print(f"Created data.yaml: {data_yaml_path}")
        print(f"Classes: {names}")
        
        return data_yaml_path
    
    def train(self, epochs=100, imgsz=640, batch_size=8):
        """
        Train RT-DETR model with automatic checkpointing and error recovery
        
        Args:
            epochs: Number of training epochs
            imgsz: Image size for training
            batch_size: Batch size
        """
        print("\n" + "="*70)
        print(f"Starting {self.model_version.upper()} Training")
        print("="*70)
        print(f"Dataset: {self.dataset_path}")
        print(f"Epochs: {epochs}")
        print(f"Image size: {imgsz}")
        print(f"Batch size: {batch_size}")
        print("="*70 + "\n")
        
        start_time = time.time()
        
        try:
            # Train the model
            results = self.model.train(
                data=self.data_yaml,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch_size,
                project=self.output_dir,
                name='train',
                patience=50,
                save=True,
                plots=True,
                verbose=True,
                save_period=10  # Save checkpoint every 10 epochs
            )
            
            training_time = time.time() - start_time
            
            # Save training results immediately
            train_info = {
                'training_time': training_time,
                'output_dir': os.path.join(self.output_dir, 'train'),
                'epochs': epochs,
                'completed': True,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            with open(os.path.join(self.output_dir, 'train_info.json'), 'w') as f:
                json.dump(train_info, f, indent=2)
            
            print(f"\n✓ Training completed in {training_time:.2f} seconds")
            print(f"Model saved to: {os.path.join(self.output_dir, 'train')}")
            
            return train_info
            
        except Exception as e:
            print(f"\n✗ Training failed: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # Save error information
            error_info = {
                'error': str(e),
                'training_time': time.time() - start_time,
                'output_dir': self.output_dir,
                'epochs_attempted': epochs,
                'completed': False,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            with open(os.path.join(self.output_dir, 'train_error.json'), 'w') as f:
                json.dump(error_info, f, indent=2)
            
            # Check if any checkpoints were saved
            checkpoint_dir = os.path.join(self.output_dir, 'train', 'weights')
            if os.path.exists(checkpoint_dir):
                checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
                if checkpoints:
                    print(f"Checkpoints saved: {checkpoints}")
                    error_info['checkpoints'] = checkpoints
            
            return error_info
    
    def evaluate(self, model_path=None):
        """
        Evaluate trained model
        
        Args:
            model_path: Path to trained model weights
        """
        if model_path is None:
            model_path = os.path.join(self.output_dir, 'train', 'weights', 'best.pt')
        
        print(f"\nEvaluating model: {model_path}")
        
        # Load trained model
        model = RTDETR(model_path)
        
        # Validate the model
        metrics = model.val(data=self.data_yaml, split='val')
        
        # Extract key metrics
        results = {
            'mAP50': float(metrics.box.map50),
            'mAP50-95': float(metrics.box.map),
            'precision': float(metrics.box.mp),
            'recall': float(metrics.box.mr),
            'metrics': metrics
        }
        
        return results
    
    def benchmark_speed(self, model_path=None, num_iterations=100):
        """
        Benchmark inference speed (FPS) - RT-DETR's main advantage
        
        Args:
            model_path: Path to trained model weights
            num_iterations: Number of iterations for benchmarking
        """
        if model_path is None:
            model_path = os.path.join(self.output_dir, 'train', 'weights', 'best.pt')
        
        model = RTDETR(model_path)
        
        # Use a sample image for benchmarking
        sample_image_dir = os.path.join(self.dataset_path, 'valid', 'images')
        images = os.listdir(sample_image_dir)
        
        if len(images) == 0:
            print("No images found for benchmarking")
            return {'fps': 0, 'avg_inference_time': 0}
        
        test_image = os.path.join(sample_image_dir, images[0])
        
        # Warm up
        for _ in range(10):
            model(test_image, verbose=False)
        
        # Benchmark
        start_time = time.time()
        for _ in range(num_iterations):
            model(test_image, verbose=False)
        
        total_time = time.time() - start_time
        avg_time = total_time / num_iterations
        fps = 1.0 / avg_time
        
        return {
            'fps': fps,
            'avg_inference_time_ms': avg_time * 1000,
            'total_time': total_time,
            'num_iterations': num_iterations
        }


def main(dataset_path, model_version="rtdetr-l", epochs=100):
    """
    Main function to train RT-DETR model
    
    Args:
        dataset_path: Path to YOLO format dataset
        model_version: RT-DETR model version (rtdetr-l or rtdetr-x)
        epochs: Number of training epochs
    """
    trainer = RTDETRTrainer(dataset_path, model_version=model_version)
    
    # Train
    train_results = trainer.train(epochs=epochs)
    
    # Evaluate
    print("\nEvaluating model...")
    eval_results = trainer.evaluate()
    
    # Benchmark speed (RT-DETR's key feature is real-time performance)
    print("\nBenchmarking inference speed...")
    speed_results = trainer.benchmark_speed()
    
    print("\n" + "="*70)
    print(f"{model_version.upper()} Results")
    print("="*70)
    print(f"mAP@0.5: {eval_results['mAP50']:.4f}")
    print(f"mAP@0.5:0.95: {eval_results['mAP50-95']:.4f}")
    print(f"Precision: {eval_results['precision']:.4f}")
    print(f"Recall: {eval_results['recall']:.4f}")
    print(f"FPS: {speed_results['fps']:.2f}")
    print(f"Avg Inference Time: {speed_results['avg_inference_time_ms']:.2f} ms")
    print("="*70)
    print("\nRT-DETR combines transformer architecture with real-time performance!")
    
    return {
        'train': train_results,
        'eval': eval_results,
        'speed': speed_results
    }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python rtdetr_trainer.py <dataset_path> [model_version] [epochs]")
        print("Example: python rtdetr_trainer.py ./datasets/ppe_1s72j/yolo rtdetr-l 100")
        print("\nAvailable model versions:")
        print("  rtdetr-l: RT-DETR Large (balanced speed and accuracy)")
        print("  rtdetr-x: RT-DETR Extra Large (higher accuracy, slightly slower)")
        sys.exit(1)
    
    dataset_path = sys.argv[1]
    model_version = sys.argv[2] if len(sys.argv) > 2 else "rtdetr-l"
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    
    main(dataset_path, model_version, epochs)
