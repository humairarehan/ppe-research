"""
PER-CLASS METRICS EXTRACTION
Extract detailed per-class Average Precision for all 43 PPE categories
Works on CPU or GPU (automatically detects available device)
"""

import os
import sys
import json
import torch
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

print("="*70)
print("  PER-CLASS METRICS EXTRACTION")
print("  Generating Class-wise Average Precision for All Models")
print("="*70)

# Create output directory
output_dir = 'per_class_metrics'
os.makedirs(output_dir, exist_ok=True)
os.makedirs(f'{output_dir}/figures', exist_ok=True)
os.makedirs(f'{output_dir}/tables', exist_ok=True)
os.makedirs(f'{output_dir}/raw_data', exist_ok=True)

# Check device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"\n✓ Using device: {device.upper()}")
if device == 'cpu':
    print("  ⚠️  Running on CPU - this will take longer but will work!")

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Model paths
MODELS = {
    'YOLOv8n': {
        'type': 'yolo',
        'weights': 'runpod_all_files/research_outputs/yolov8n/experiment_v1.0/weights/best.pt',
        'available': True
    },
    'YOLOv13n': {
        'type': 'yolo',
        'weights': 'runpod_all_files/research_outputs/yolov13n/experiment_v1.0/weights/best.pt',
        'available': True
    },
    'RT-DETR-L': {
        'type': 'yolo',  # RT-DETR uses ultralytics framework too
        'weights': 'runpod_all_files/research_outputs/rtdetr-l/experiment_v1.0/weights/best.pt',
        'available': True
    },
    'Faster R-CNN': {
        'type': 'detectron2',
        'weights': 'faster_rcnn_latest/research_outputs/faster_rcnn/experiment_v1.0/model_0001448.pth',
        'available': True
    }
}

# Dataset configuration
DATASET_PATH = '../datasets/ppe_dataset/data.yaml'
VAL_IMAGES = '../datasets/ppe_dataset/valid/images'

# Class names (43 classes)
CLASS_NAMES = [
    'Hardhat', 'Helmet', 'Left Insulation Gloves', 'Left Safety Shoes', 
    'NO-Hardhat', 'NOHelmet', 'NOVest', 'Right Insulation Gloves', 
    'Right Safety Shoes', 'Safety Shield', 'Vest', 'boots', 'facemask', 
    'fall_detected', 'fire', 'gloves', 'goggles', 'hardhat', 'machinery', 
    'mask', 'no boots', 'no gloves', 'no goggles', 'no hardhat', 'no mask', 
    'no suit', 'no_facemask', 'no_hardhat', 'no_safety_boots', 
    'no_safety_glasses', 'no_safety_glove', 'no_safety_vest', 'number_plate', 
    'person', 'safety_boots', 'safety_cone', 'safety_glasses', 
    'safety_gloves', 'safety_sleeve', 'safety_vest', 'smoke', 'suit', 'vehicle'
]

# ==============================================================================
# CHECK MODEL AVAILABILITY
# ==============================================================================

def check_model_availability():
    """Check which models are available"""
    print("\nChecking model availability...")
    print("-" * 70)
    
    available_models = []
    
    for model_name, config in MODELS.items():
        if config['weights'] and os.path.exists(config['weights']):
            config['available'] = True
            available_models.append(model_name)
            print(f"✓ {model_name}: FOUND at {config['weights']}")
        else:
            print(f"✗ {model_name}: NOT FOUND")
    
    return available_models

# ==============================================================================
# EXTRACT PER-CLASS METRICS - YOLO MODELS
# ==============================================================================

def extract_yolo_per_class_metrics(model_path, model_name):
    """Extract per-class AP from YOLO models (YOLOv8, YOLOv13)"""
    print(f"\nExtracting per-class metrics for {model_name}...")
    
    try:
        from ultralytics import YOLO
        
        # Load model
        print(f"  Loading model from {model_path}...")
        
        try:
            model = YOLO(model_path)
        except Exception as load_error:
            print(f"  ⚠️  Error loading model: {load_error}")
            print(f"  This may be due to custom architecture modules.")
            print(f"  Attempting to load weights into standard architecture...")
            
            # For YOLOv13n with custom modules, we need a workaround
            # Try loading just the weights without the architecture
            if 'yolov13' in model_name.lower():
                print(f"  ⚠️  YOLOv13n uses custom modules - skipping for now")
                print(f"  Tip: Run validation on the same environment where it was trained")
                return None, None
            else:
                raise
        
        # Run validation with per-class results
        print(f"  Running validation on {device}...")
        print(f"  This will take 10-30 minutes on CPU for ~18k images...")
        
        results = model.val(
            data=DATASET_PATH,
            device=device,
            batch=8 if device == 'cpu' else 32,
            imgsz=640,
            conf=0.001,  # Low confidence threshold for recall
            iou=0.6,
            max_det=300,
            plots=False,  # Don't generate plots
            save_json=True,  # Save COCO predictions
            verbose=True
        )
        
        # Extract per-class metrics
        per_class_data = {}
        
        # Get AP per class at IoU=0.50
        if hasattr(results, 'box') and hasattr(results.box, 'ap_class_index'):
            ap50_per_class = results.box.ap50  # AP at IoU=0.50 for each class
            ap_per_class = results.box.ap  # AP at IoU=0.50:0.95 for each class
            class_indices = results.box.ap_class_index
            
            for idx, class_idx in enumerate(class_indices):
                class_name = CLASS_NAMES[int(class_idx)]
                per_class_data[class_name] = {
                    'class_id': int(class_idx),
                    'AP50': float(ap50_per_class[idx]) * 100 if len(ap50_per_class) > idx else 0.0,
                    'AP50-95': float(ap_per_class[idx]) * 100 if len(ap_per_class) > idx else 0.0
                }
        
        # Add overall metrics
        overall_metrics = {
            'mAP50': float(results.box.map50) * 100,
            'mAP50-95': float(results.box.map) * 100,
            'precision': float(results.box.mp) * 100,
            'recall': float(results.box.mr) * 100
        }
        
        print(f"  ✓ Extracted metrics for {len(per_class_data)} classes")
        print(f"  Overall mAP@50: {overall_metrics['mAP50']:.2f}%")
        
        return per_class_data, overall_metrics
        
    except Exception as e:
        print(f"  ✗ Error extracting YOLO metrics: {e}")
        return None, None

# ==============================================================================
# EXTRACT PER-CLASS METRICS - FASTER R-CNN
# ==============================================================================

def extract_faster_rcnn_per_class_metrics(model_path, model_name):
    """Extract per-class AP from Faster R-CNN (Detectron2)"""
    print(f"\nExtracting per-class metrics for {model_name}...")
    
    # Check if metrics.json exists in the same directory
    model_dir = os.path.dirname(model_path)
    metrics_json_path = os.path.join(model_dir, 'metrics.json')
    
    if os.path.exists(metrics_json_path):
        print(f"  Found metrics.json at {metrics_json_path}")
        print(f"  Parsing COCO evaluation results...")
        
        try:
            with open(metrics_json_path, 'r') as f:
                metrics_lines = f.readlines()
            
            # The last line usually contains the final evaluation metrics
            # Look for bbox metrics
            per_class_data = {}
            overall_metrics = {}
            
            for line in metrics_lines:
                try:
                    metric = json.loads(line)
                    
                    # Check for overall metrics
                    if 'bbox/AP' in metric:
                        overall_metrics['mAP50-95'] = metric.get('bbox/AP', 0) * 100
                    if 'bbox/AP50' in metric:
                        overall_metrics['mAP50'] = metric.get('bbox/AP50', 0) * 100
                    if 'bbox/AP75' in metric:
                        overall_metrics['mAP75'] = metric.get('bbox/AP75', 0) * 100
                    
                    # Note: Per-class metrics not stored in metrics.json
                    # Would need to re-run evaluation with Detectron2
                    
                except json.JSONDecodeError:
                    continue
            
            if overall_metrics:
                print(f"  ✓ Extracted overall metrics")
                print(f"  Overall mAP@50: {overall_metrics.get('mAP50', 0):.2f}%")
                print(f"  ⚠️  Per-class metrics not available in metrics.json")
                print(f"  To get per-class: Re-run Detectron2 evaluation with COCOEvaluator")
                return None, overall_metrics
            else:
                print(f"  ⚠️  No bbox metrics found in metrics.json")
                return None, None
                
        except Exception as e:
            print(f"  ✗ Error parsing metrics.json: {e}")
            return None, None
    
    print(f"  ⚠️  Faster R-CNN per-class extraction requires Detectron2")
    print(f"  Skipping for now - can be added if Detectron2 is available")
    return None, None

# ==============================================================================
# SAVE PER-CLASS RESULTS
# ==============================================================================

def save_per_class_results(model_name, per_class_data, overall_metrics):
    """Save per-class results to JSON and CSV"""
    
    # Create DataFrame
    df_data = []
    for class_name, metrics in per_class_data.items():
        df_data.append({
            'Class ID': metrics['class_id'],
            'Class Name': class_name,
            'AP@50 (%)': metrics['AP50'],
            'AP@50-95 (%)': metrics['AP50-95']
        })
    
    df = pd.DataFrame(df_data)
    df = df.sort_values('AP@50 (%)', ascending=False)
    
    # Save CSV
    csv_path = f'{output_dir}/tables/{model_name}_per_class.csv'
    df.to_csv(csv_path, index=False)
    print(f"  ✓ Saved CSV: {csv_path}")
    
    # Save JSON with full details
    full_data = {
        'model': model_name,
        'timestamp': datetime.now().isoformat(),
        'overall_metrics': overall_metrics,
        'per_class_metrics': per_class_data,
        'num_classes': len(per_class_data)
    }
    
    json_path = f'{output_dir}/raw_data/{model_name}_per_class.json'
    with open(json_path, 'w') as f:
        json.dump(full_data, f, indent=2)
    print(f"  ✓ Saved JSON: {json_path}")
    
    # Save LaTeX table
    latex_path = f'{output_dir}/tables/{model_name}_per_class.tex'
    with open(latex_path, 'w') as f:
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write(f"\\caption{{Per-Class Average Precision for {model_name}}}\n")
        f.write(f"\\label{{tab:per_class_{model_name.lower().replace(' ', '_')}}}\n")
        f.write("\\begin{tabular}{llrr}\n")
        f.write("\\hline\n")
        f.write("ID & Class Name & AP@50 (\\%) & AP@50-95 (\\%) \\\\\n")
        f.write("\\hline\n")
        
        # Top 10 classes
        for idx, row in df.head(10).iterrows():
            class_name_escaped = row['Class Name'].replace('_', '\\_')
            f.write(f"{int(row['Class ID'])} & {class_name_escaped} & {row['AP@50 (%)']:.2f} & {row['AP@50-95 (%)']:.2f} \\\\\n")
        
        f.write("\\hline\n")
        f.write(f"\\multicolumn{{2}}{{l}}{{\\textbf{{Overall mAP}}}} & \\textbf{{{overall_metrics['mAP50']:.2f}}} & \\textbf{{{overall_metrics['mAP50-95']:.2f}}} \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print(f"  ✓ Saved LaTeX: {latex_path}")
    
    return df

# ==============================================================================
# VISUALIZATIONS
# ==============================================================================

def create_per_class_visualizations(model_results):
    """Create comprehensive per-class visualizations"""
    
    print("\nGenerating per-class visualizations...")
    print("-" * 70)
    
    # Figure 1: Top 20 Classes by AP@50 (per model)
    for model_name, df in model_results.items():
        fig, ax = plt.subplots(figsize=(12, 8))
        
        top20 = df.head(20)
        
        bars = ax.barh(range(len(top20)), top20['AP@50 (%)'], 
                       color=sns.color_palette("viridis", len(top20)))
        
        ax.set_yticks(range(len(top20)))
        ax.set_yticklabels(top20['Class Name'], fontsize=9)
        ax.set_xlabel('Average Precision @ IoU=0.50 (%)', fontsize=11, fontweight='bold')
        ax.set_title(f'Top 20 Classes by AP@50 - {model_name}', 
                     fontsize=13, fontweight='bold', pad=15)
        
        # Add value labels
        for i, (idx, row) in enumerate(top20.iterrows()):
            ax.text(row['AP@50 (%)'] + 1, i, f"{row['AP@50 (%)']:.1f}%", 
                   va='center', fontsize=8)
        
        ax.set_xlim(0, 100)
        ax.grid(axis='x', alpha=0.3)
        ax.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/figures/{model_name}_top20_classes.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{output_dir}/figures/{model_name}_top20_classes.pdf', bbox_inches='tight')
        print(f"  ✓ Created top 20 visualization for {model_name}")
        plt.close()
    
    # Figure 2: Bottom 20 Classes (most challenging)
    for model_name, df in model_results.items():
        fig, ax = plt.subplots(figsize=(12, 8))
        
        bottom20 = df.tail(20).sort_values('AP@50 (%)', ascending=True)
        
        bars = ax.barh(range(len(bottom20)), bottom20['AP@50 (%)'], 
                       color=sns.color_palette("rocket", len(bottom20)))
        
        ax.set_yticks(range(len(bottom20)))
        ax.set_yticklabels(bottom20['Class Name'], fontsize=9)
        ax.set_xlabel('Average Precision @ IoU=0.50 (%)', fontsize=11, fontweight='bold')
        ax.set_title(f'Bottom 20 Classes (Most Challenging) - {model_name}', 
                     fontsize=13, fontweight='bold', pad=15)
        
        # Add value labels
        for i, (idx, row) in enumerate(bottom20.iterrows()):
            ax.text(row['AP@50 (%)'] + 1, i, f"{row['AP@50 (%)']:.1f}%", 
                   va='center', fontsize=8)
        
        ax.set_xlim(0, max(bottom20['AP@50 (%)']) * 1.2)
        ax.grid(axis='x', alpha=0.3)
        ax.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/figures/{model_name}_bottom20_classes.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{output_dir}/figures/{model_name}_bottom20_classes.pdf', bbox_inches='tight')
        print(f"  ✓ Created bottom 20 visualization for {model_name}")
        plt.close()
    
    # Figure 3: Per-Class AP Distribution
    for model_name, df in model_results.items():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Histogram
        ax1.hist(df['AP@50 (%)'], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
        ax1.axvline(df['AP@50 (%)'].mean(), color='red', linestyle='--', 
                   linewidth=2, label=f'Mean: {df["AP@50 (%)"].mean():.1f}%')
        ax1.axvline(df['AP@50 (%)'].median(), color='green', linestyle='--', 
                   linewidth=2, label=f'Median: {df["AP@50 (%)"].median():.1f}%')
        ax1.set_xlabel('AP@50 (%)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Number of Classes', fontsize=11, fontweight='bold')
        ax1.set_title(f'AP@50 Distribution - {model_name}', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Box plot
        bp = ax2.boxplot([df['AP@50 (%)'], df['AP@50-95 (%)']], 
                         labels=['AP@50', 'AP@50-95'],
                         patch_artist=True)
        bp['boxes'][0].set_facecolor('skyblue')
        bp['boxes'][1].set_facecolor('lightcoral')
        ax2.set_ylabel('Average Precision (%)', fontsize=11, fontweight='bold')
        ax2.set_title('AP Distribution Comparison', fontsize=12, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/figures/{model_name}_ap_distribution.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{output_dir}/figures/{model_name}_ap_distribution.pdf', bbox_inches='tight')
        print(f"  ✓ Created distribution visualization for {model_name}")
        plt.close()

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

def main():
    """Main execution function"""
    
    # Check available models
    available_models = check_model_availability()
    
    if not available_models:
        print("\n❌ No models found! Please check model paths.")
        return
    
    print(f"\n✓ Found {len(available_models)} model(s) to process")
    
    # Process each available model
    all_results = {}
    model_dfs = {}
    
    for model_name in available_models:
        config = MODELS[model_name]
        
        print("\n" + "="*70)
        print(f"  Processing: {model_name}")
        print("="*70)
        
        if config['type'] == 'yolo':
            per_class_data, overall_metrics = extract_yolo_per_class_metrics(
                config['weights'], model_name
            )
        elif config['type'] == 'detectron2':
            per_class_data, overall_metrics = extract_faster_rcnn_per_class_metrics(
                config['weights'], model_name
            )
        else:
            print(f"  ⚠️  Unknown model type: {config['type']}")
            continue
        
        if per_class_data:
            df = save_per_class_results(model_name, per_class_data, overall_metrics)
            all_results[model_name] = {
                'per_class': per_class_data,
                'overall': overall_metrics
            }
            model_dfs[model_name] = df
    
    # Create visualizations
    if model_dfs:
        create_per_class_visualizations(model_dfs)
    
    # Final summary
    print("\n" + "="*70)
    print("  ✅ PER-CLASS METRICS EXTRACTION COMPLETE!")
    print("="*70)
    print(f"\nProcessed {len(all_results)} model(s)")
    print(f"\nOutput location: {output_dir}/")
    print("\nGenerated files:")
    print("  • per_class_metrics/tables/*.csv - Per-class data")
    print("  • per_class_metrics/tables/*.tex - LaTeX tables")
    print("  • per_class_metrics/raw_data/*.json - Full results")
    print("  • per_class_metrics/figures/*_top20_classes.png/pdf")
    print("  • per_class_metrics/figures/*_bottom20_classes.png/pdf")
    print("  • per_class_metrics/figures/*_ap_distribution.png/pdf")
    print("\n" + "="*70)
    
    # Print summary statistics
    for model_name, results in all_results.items():
        print(f"\n{model_name} Summary:")
        print(f"  Overall mAP@50: {results['overall']['mAP50']:.2f}%")
        print(f"  Overall mAP@50-95: {results['overall']['mAP50-95']:.2f}%")
        
        aps = [data['AP50'] for data in results['per_class'].values()]
        print(f"  Per-class AP@50 - Mean: {np.mean(aps):.2f}%, Std: {np.std(aps):.2f}%")
        print(f"  Per-class AP@50 - Min: {np.min(aps):.2f}%, Max: {np.max(aps):.2f}%")

if __name__ == '__main__':
    main()
