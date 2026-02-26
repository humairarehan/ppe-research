"""
Quick Model Comparison Script
Train multiple models with optimized settings and generate comparison report.

Optimized for rapid prototyping:
- Dataset: 10k images (optimized)
- Image size: 512x512
- Epochs: 10
- All YOLO variants
"""

import os
import time
import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO
import torch


def train_model(model_name, data_yaml, epochs=10, imgsz=512, batch=16, device='0'):
    """Train a single model and return metrics."""
    
    print(f"\n{'='*70}")
    print(f"🏋️  Training: {model_name}")
    print(f"{'='*70}")
    
    # Check device
    if device == '0' and not torch.cuda.is_available():
        device = 'cpu'
        print("⚠️  Using CPU (GPU not available)")
    
    # Initialize model
    model_path = f"{model_name}.pt"
    if os.path.exists(model_path):
        model = YOLO(model_path)
    else:
        print(f"⚠️  Pre-trained weights not found, using default")
        model = YOLO(f"{model_name}.yaml")
    
    start_time = time.time()
    
    try:
        # Train
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project='outputs/quick_comparison',
            name=model_name,
            patience=5,
            save=True,
            save_period=5,
            cache=False,
            workers=4,
            verbose=False,
            plots=True
        )
        
        training_time = time.time() - start_time
        
        # Validate
        print(f"🔍 Validating {model_name}...")
        val_results = model.val(
            data=data_yaml,
            imgsz=imgsz,
            batch=batch,
            device=device,
            split='test'
        )
        
        # Benchmark speed
        print(f"⚡ Benchmarking speed...")
        try:
            speed_results = model.benchmark(imgsz=imgsz, device=device, verbose=False)
            fps = 1000 / speed_results[0][1] if speed_results else 0  # Convert ms to FPS
            inference_ms = speed_results[0][1] if speed_results else 0
        except:
            # Fallback: simple inference test
            import numpy as np
            dummy_img = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
            start = time.time()
            for _ in range(100):
                model.predict(dummy_img, verbose=False)
            inference_ms = (time.time() - start) * 10  # ms per image
            fps = 1000 / inference_ms if inference_ms > 0 else 0
        
        # Compile metrics
        metrics = {
            'model': model_name,
            'mAP@0.5': float(val_results.box.map50),
            'mAP@0.5:0.95': float(val_results.box.map),
            'precision': float(val_results.box.mp),
            'recall': float(val_results.box.mr),
            'fps': float(fps),
            'inference_ms': float(inference_ms),
            'training_time_minutes': training_time / 60,
            'training_time_hours': training_time / 3600,
            'epochs': epochs,
            'imgsz': imgsz,
            'status': 'success'
        }
        
        print(f"✅ {model_name} completed!")
        print(f"   mAP@0.5: {metrics['mAP@0.5']:.2%}")
        print(f"   mAP@0.5:0.95: {metrics['mAP@0.5:0.95']:.2%}")
        print(f"   Training time: {metrics['training_time_minutes']:.1f} min")
        
        return metrics
        
    except Exception as e:
        print(f"❌ {model_name} failed: {str(e)}")
        return {
            'model': model_name,
            'status': 'failed',
            'error': str(e),
            'training_time_minutes': (time.time() - start_time) / 60
        }


def generate_comparison_report(results, output_dir='outputs/quick_comparison'):
    """Generate comparison report and visualizations."""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Filter successful results
    successful = [r for r in results if r['status'] == 'success']
    
    if not successful:
        print("❌ No successful training runs to compare")
        return
    
    # Create DataFrame
    df = pd.DataFrame(successful)
    
    # Save CSV
    csv_path = output_path / 'comparison_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n💾 Saved results: {csv_path}")
    
    # Save JSON
    json_path = output_path / 'comparison_results.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Generate visualizations
    if len(successful) > 1:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Quick Prototype Model Comparison', fontsize=16, fontweight='bold')
        
        models = df['model'].tolist()
        
        # mAP comparison
        ax = axes[0, 0]
        x = range(len(models))
        width = 0.35
        ax.bar([i - width/2 for i in x], df['mAP@0.5'] * 100, width, label='mAP@0.5', alpha=0.8)
        ax.bar([i + width/2 for i in x], df['mAP@0.5:0.95'] * 100, width, label='mAP@0.5:0.95', alpha=0.8)
        ax.set_ylabel('mAP (%)')
        ax.set_title('Mean Average Precision')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Precision & Recall
        ax = axes[0, 1]
        ax.bar([i - width/2 for i in x], df['precision'] * 100, width, label='Precision', alpha=0.8)
        ax.bar([i + width/2 for i in x], df['recall'] * 100, width, label='Recall', alpha=0.8)
        ax.set_ylabel('Percentage (%)')
        ax.set_title('Precision & Recall')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Speed (FPS)
        ax = axes[1, 0]
        ax.bar(models, df['fps'], color='green', alpha=0.7)
        ax.set_ylabel('FPS')
        ax.set_title('Inference Speed (Higher = Better)')
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        # Training time
        ax = axes[1, 1]
        ax.bar(models, df['training_time_minutes'], color='orange', alpha=0.7)
        ax.set_ylabel('Minutes')
        ax.set_title('Training Time (10 epochs)')
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        chart_path = output_path / 'comparison_chart.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        print(f"📊 Saved chart: {chart_path}")
        plt.close()
    
    # Generate markdown report
    report_lines = [
        "# Quick Prototype Model Comparison\n",
        "## Configuration\n",
        "- **Dataset**: Optimized PPE (~10k images)",
        "- **Image Size**: 512x512",
        "- **Epochs**: 10",
        "- **Purpose**: Rapid prototyping and experimentation\n",
        "---\n",
        "## Results Summary\n",
        "| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | FPS | Time (min) |",
        "|-------|---------|--------------|-----------|--------|-----|------------|"
    ]
    
    for _, row in df.iterrows():
        report_lines.append(
            f"| {row['model']} | {row['mAP@0.5']:.2%} | {row['mAP@0.5:0.95']:.2%} | "
            f"{row['precision']:.2%} | {row['recall']:.2%} | {row['fps']:.1f} | {row['training_time_minutes']:.1f} |"
        )
    
    # Find best models
    best_map = df.loc[df['mAP@0.5:0.95'].idxmax()]
    best_speed = df.loc[df['fps'].idxmax()]
    best_precision = df.loc[df['precision'].idxmax()]
    
    report_lines.extend([
        "\n---\n",
        "## Key Findings\n",
        f"### 🏆 Best Accuracy\n**{best_map['model']}** - {best_map['mAP@0.5:0.95']:.2%} mAP@0.5:0.95\n",
        f"### ⚡ Fastest Inference\n**{best_speed['model']}** - {best_speed['fps']:.1f} FPS\n",
        f"### 🎯 Highest Precision\n**{best_precision['model']}** - {best_precision['precision']:.2%}\n",
        "---\n",
        "## Recommendations\n",
        "- **For Production**: Choose best balance of accuracy and speed",
        "- **For Accuracy**: Use model with highest mAP@0.5:0.95",
        "- **For Real-time**: Use model with highest FPS",
        "- **Next Steps**: Train winning model with full dataset and more epochs\n"
    ])
    
    report_path = output_path / 'COMPARISON_REPORT.md'
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    print(f"📄 Saved report: {report_path}")
    
    return df


def main():
    """Main execution - train all models and compare."""
    
    print("=" * 70)
    print("🚀 Quick Prototype Model Comparison")
    print("=" * 70)
    print("\nThis will train multiple YOLO models with optimized settings:")
    print("  - Dataset: 10k images (optimized)")
    print("  - Image Size: 512x512")
    print("  - Epochs: 10")
    print("  - Estimated time: 30-60 minutes total\n")
    
    # Check if optimized dataset exists
    data_yaml = "datasets/ppe_optimized/data.yaml"
    if not os.path.exists(data_yaml):
        print("❌ Optimized dataset not found!")
        print("Please run first: python optimize_dataset.py")
        return
    
    # Select models to train
    print("Select models to compare:")
    print("  1. All YOLO models (v8n, v11n, v13n)")
    print("  2. YOLOv8n vs YOLOv11n")
    print("  3. YOLOv8n vs YOLOv13n")
    print("  4. Custom selection")
    
    choice = input("\nEnter choice [1-4]: ").strip() or "1"
    
    if choice == "1":
        models = ['yolov8n', 'yolo11n', 'yolov13n']
    elif choice == "2":
        models = ['yolov8n', 'yolo11n']
    elif choice == "3":
        models = ['yolov8n', 'yolov13n']
    elif choice == "4":
        models_input = input("Enter models (comma-separated, e.g., yolov8n,yolo11n): ")
        models = [m.strip() for m in models_input.split(',')]
    else:
        print("Invalid choice")
        return
    
    print(f"\n📋 Will train: {', '.join(models)}")
    input("Press Enter to start training...")
    
    # Train all models
    results = []
    for model_name in models:
        result = train_model(
            model_name=model_name,
            data_yaml=data_yaml,
            epochs=10,
            imgsz=512,
            batch=16,
            device='0'
        )
        results.append(result)
    
    # Generate comparison
    print("\n" + "=" * 70)
    print("📊 Generating Comparison Report")
    print("=" * 70)
    
    df = generate_comparison_report(results)
    
    print("\n" + "=" * 70)
    print("✅ Comparison Complete!")
    print("=" * 70)
    print("\n📁 Results saved to: outputs/quick_comparison/")
    print("   - comparison_results.csv")
    print("   - comparison_results.json")
    print("   - comparison_chart.png")
    print("   - COMPARISON_REPORT.md")
    print("\n🎯 Next steps:")
    print("   1. Review the comparison report")
    print("   2. Select the best performing model")
    print("   3. Train with full dataset (78k images) and more epochs (50+)")


if __name__ == '__main__':
    # Prevent multiprocessing issues on Windows
    import multiprocessing
    multiprocessing.freeze_support()
    
    main()
