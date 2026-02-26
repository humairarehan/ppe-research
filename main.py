"""
Main Orchestration Script for Object Detection Model Comparison
Runs all models and generates comparative analysis
"""
import os
import sys
import json
import argparse
from pathlib import Path

# Add models and evaluation to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'evaluation'))


def setup_directories():
    """Create necessary directories"""
    dirs = ['outputs', 'results', 'datasets']
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✓ Directories created")


def download_datasets(api_key=None):
    """Download safety datasets"""
    print("\n" + "="*80)
    print("STEP 1: Downloading Datasets")
    print("="*80)
    
    from download_dataset import download_safety_datasets, Roboflow
    
    if api_key is None:
        print("\nPlease enter your Roboflow API key.")
        print("Get it from: https://app.roboflow.com/settings/api")
        api_key = input("API Key: ").strip()
    
    datasets = download_safety_datasets(api_key)
    
    print(f"\n✓ Downloaded {len(datasets)} dataset(s)")
    return datasets


def train_faster_rcnn(dataset_path, epochs=50):
    """Train Faster R-CNN model"""
    print("\n" + "="*80)
    print("STEP 2a: Training Faster R-CNN")
    print("="*80)
    
    try:
        from models.faster_rcnn_trainer import FasterRCNNTrainer
        
        trainer = FasterRCNNTrainer(
            dataset_path=dataset_path,
            output_dir="./outputs/faster_rcnn"
        )
        trainer.cfg.SOLVER.MAX_ITER = min(epochs * 10, 3000)  # Approximate conversion
        
        train_results = trainer.train()
        eval_results = trainer.evaluate()
        
        # Save results
        results = {
            'train': train_results,
            'eval': eval_results,
            'mAP50': eval_results.get('bbox', {}).get('AP50', 0.0) if 'bbox' in eval_results else 0.0,
            'mAP50-95': eval_results.get('bbox', {}).get('AP', 0.0) if 'bbox' in eval_results else 0.0,
        }
        
        with open('./outputs/faster_rcnn/results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print("\n✓ Faster R-CNN training completed")
        return results
    
    except Exception as e:
        print(f"\n✗ Error training Faster R-CNN: {str(e)}")
        print("Note: Detectron2 may need to be installed separately.")
        print("Try: pip install 'git+https://github.com/facebookresearch/detectron2.git'")
        return None


def train_yolo(dataset_path, epochs=100, model_version="yolov8n"):
    """Train YOLO model"""
    print("\n" + "="*80)
    print(f"STEP 2b: Training {model_version.upper()}")
    print("="*80)
    
    try:
        from models.yolo_trainer import YOLOTrainer
        
        trainer = YOLOTrainer(
            dataset_path=dataset_path,
            model_version=model_version,
            output_dir="./outputs/yolo"
        )
        
        train_results = trainer.train(epochs=epochs, batch_size=16)
        eval_results = trainer.evaluate()
        speed_results = trainer.benchmark_speed()
        
        results = {
            'train': train_results,
            'eval': eval_results,
            'speed': speed_results,
            'mAP50': eval_results['mAP50'],
            'mAP50-95': eval_results['mAP50-95'],
            'fps': speed_results['fps'],
            'avg_inference_time_ms': speed_results['avg_inference_time_ms'],
            'precision': eval_results['precision'],
            'recall': eval_results['recall']
        }
        
        with open('./outputs/yolo/results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n✓ {model_version.upper()} training completed")
        return results
    
    except Exception as e:
        print(f"\n✗ Error training YOLO: {str(e)}")
        return None


def train_detr(dataset_path, epochs=100):
    """Train DETR model"""
    print("\n" + "="*80)
    print("STEP 2c: Training DETR")
    print("="*80)
    
    try:
        from models.detr_trainer import DETRTrainer
        
        trainer = DETRTrainer(
            dataset_path=dataset_path,
            output_dir="./outputs/detr"
        )
        
        train_results = trainer.train(epochs=epochs, batch_size=2)
        eval_results = trainer.evaluate_coco()
        speed_results = trainer.benchmark_speed()
        
        results = {
            'train': train_results,
            'eval': eval_results,
            'speed': speed_results,
            'mAP50': eval_results['mAP50'],
            'mAP50-95': eval_results['mAP50-95'],
            'fps': speed_results['fps'],
            'avg_inference_time_ms': speed_results['avg_inference_time_ms']
        }
        
        with open('./outputs/detr/results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print("\n✓ DETR training completed")
        return results
    
    except Exception as e:
        print(f"\n✗ Error training DETR: {str(e)}")
        return None


def train_rtdetr(dataset_path, epochs=100, model_version="rtdetr-l"):
    """Train RT-DETR model"""
    print("\n" + "="*80)
    print(f"STEP 2d: Training {model_version.upper()}")
    print("="*80)
    
    try:
        from models.rtdetr_trainer import RTDETRTrainer
        
        trainer = RTDETRTrainer(
            dataset_path=dataset_path,
            model_version=model_version,
            output_dir="./outputs/rtdetr"
        )
        
        train_results = trainer.train(epochs=epochs, batch_size=8)
        eval_results = trainer.evaluate()
        speed_results = trainer.benchmark_speed()
        
        results = {
            'train': train_results,
            'eval': eval_results,
            'speed': speed_results,
            'mAP50': eval_results['mAP50'],
            'mAP50-95': eval_results['mAP50-95'],
            'fps': speed_results['fps'],
            'avg_inference_time_ms': speed_results['avg_inference_time_ms'],
            'precision': eval_results['precision'],
            'recall': eval_results['recall']
        }
        
        with open('./outputs/rtdetr/results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n✓ {model_version.upper()} training completed")
        return results
    
    except Exception as e:
        print(f"\n✗ Error training RT-DETR: {str(e)}")
        return None


def generate_comparison_report():
    """Generate final comparison report"""
    print("\n" + "="*80)
    print("STEP 3: Generating Comparison Report")
    print("="*80)
    
    try:
        from evaluation.evaluator import ModelEvaluator
        
        evaluator = ModelEvaluator(results_dir="./results")
        
        # Load results from each model
        models = {
            'Faster R-CNN': './outputs/faster_rcnn/results.json',
            'YOLOv8': './outputs/yolo/results.json',
            'DETR': './outputs/detr/results.json',
            'RT-DETR': './outputs/rtdetr/results.json'
        }
        
        for model_name, results_file in models.items():
            if os.path.exists(results_file):
                with open(results_file, 'r') as f:
                    results = json.load(f)
                evaluator.add_model_results(model_name, results)
        
        # Generate report
        evaluator.print_summary()
        df, report_path = evaluator.generate_report()
        
        print(f"\n✓ Comparison report generated: {report_path}")
        print(f"✓ Results CSV: ./results/comparison_results.csv")
        print(f"✓ Visualizations: ./results/model_comparison.png")
        
        return evaluator
    
    except Exception as e:
        print(f"\n✗ Error generating report: {str(e)}")
        return None


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(
        description='Object Detection Model Comparison Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline with dataset download
  python main.py --download --api-key YOUR_API_KEY --epochs 100
  
  # Train on existing dataset
  python main.py --dataset ./datasets/ppe_1s72j --epochs 50
  
  # Skip certain models
  python main.py --dataset ./datasets/ppe_1s72j --skip-faster-rcnn --epochs 100
  
  # Only generate report from existing results
  python main.py --report-only
        """
    )
    
    parser.add_argument('--download', action='store_true', 
                       help='Download datasets from Roboflow')
    parser.add_argument('--api-key', type=str, 
                       help='Roboflow API key')
    parser.add_argument('--dataset', type=str, 
                       help='Path to existing dataset (COCO format)')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs (default: 100)')
    parser.add_argument('--skip-faster-rcnn', action='store_true',
                       help='Skip Faster R-CNN training')
    parser.add_argument('--skip-yolo', action='store_true',
                       help='Skip YOLO training')
    parser.add_argument('--skip-detr', action='store_true',
                       help='Skip DETR training')
    parser.add_argument('--skip-rtdetr', action='store_true',
                       help='Skip RT-DETR training')
    parser.add_argument('--report-only', action='store_true',
                       help='Only generate comparison report from existing results')
    parser.add_argument('--yolo-version', type=str, default='yolov8n',
                       help='YOLO version to use (default: yolov8n)')
    parser.add_argument('--rtdetr-version', type=str, default='rtdetr-l',
                       help='RT-DETR version to use (default: rtdetr-l)')
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("OBJECT DETECTION MODEL COMPARISON PIPELINE")
    print("="*80)
    print("Models: Faster R-CNN, YOLOv8/v11, DETR, RT-DETR")
    print("Metrics: mAP, FPS, Precision, Recall, Inference Time")
    print("="*80 + "\n")
    
    # Setup
    setup_directories()
    
    # Report only mode
    if args.report_only:
        generate_comparison_report()
        print("\n✓ Pipeline completed!")
        return
    
    # Download datasets
    datasets = None
    if args.download:
        datasets = download_datasets(args.api_key)
        if not datasets:
            print("Error: Failed to download datasets")
            return
        # Use first dataset
        dataset_coco_path = datasets[0]['coco_path']
        dataset_yolo_path = datasets[0]['yolo_path']
    elif args.dataset:
        # Check if COCO or YOLO format
        if os.path.exists(os.path.join(args.dataset, 'train', '_annotations.coco.json')):
            dataset_coco_path = args.dataset
            # Try to find corresponding YOLO dataset
            parent = os.path.dirname(args.dataset)
            yolo_candidate = os.path.join(parent, 'yolo')
            dataset_yolo_path = yolo_candidate if os.path.exists(yolo_candidate) else args.dataset
        else:
            dataset_yolo_path = args.dataset
            # Try to find corresponding COCO dataset
            parent = os.path.dirname(args.dataset)
            coco_candidate = os.path.join(parent, 'coco')
            dataset_coco_path = coco_candidate if os.path.exists(coco_candidate) else args.dataset
    else:
        print("Error: Either --download or --dataset must be specified")
        parser.print_help()
        return
    
    print(f"\nCOCO dataset path: {dataset_coco_path}")
    print(f"YOLO dataset path: {dataset_yolo_path}")
    
    # Train models
    results = {}
    
    if not args.skip_faster_rcnn:
        result = train_faster_rcnn(dataset_coco_path, epochs=args.epochs)
        if result:
            results['Faster R-CNN'] = result
    
    if not args.skip_yolo:
        result = train_yolo(dataset_yolo_path, epochs=args.epochs, 
                           model_version=args.yolo_version)
        if result:
            results['YOLOv8'] = result
    
    if not args.skip_detr:
        result = train_detr(dataset_coco_path, epochs=args.epochs)
        if result:
            results['DETR'] = result
    
    if not args.skip_rtdetr:
        result = train_rtdetr(dataset_yolo_path, epochs=args.epochs,
                             model_version=args.rtdetr_version)
        if result:
            results['RT-DETR'] = result
    
    # Generate comparison report
    if results:
        generate_comparison_report()
        
        print("\n" + "="*80)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("\nResults saved to:")
        print("  - ./results/comparison_report.md")
        print("  - ./results/comparison_results.csv")
        print("  - ./results/model_comparison.png")
        print("  - ./results/inference_time_comparison.png")
        print("\nModel checkpoints saved to:")
        print("  - ./outputs/faster_rcnn/")
        print("  - ./outputs/yolo/")
        print("  - ./outputs/detr/")
        print("  - ./outputs/rtdetr/")
        print("="*80 + "\n")
    else:
        print("\n✗ No models were successfully trained")


if __name__ == "__main__":
    main()
