"""
Parse actual training results from tar files and update the RunPods report
"""

import json
import pandas as pd
from pathlib import Path
import shutil

def parse_yolov8_results():
    """Parse YOLOv8n results from downloaded CSV"""
    results_path = Path('extracted_results/yolov8n_results.csv')
    
    if not results_path.exists():
        print(f"Warning: {results_path} not found")
        return None
    
    df = pd.read_csv(results_path)
    
    # Get final epoch results
    final = df.iloc[-1]
    
    return {
        'model_name': 'YOLOv8n',
        'epochs': len(df),
        'final_metrics': {
            'precision': final['metrics/precision(B)'],
            'recall': final['metrics/recall(B)'],
            'mAP50': final['metrics/mAP50(B)'],
            'mAP50-95': final['metrics/mAP50-95(B)']
        },
        'training_time_minutes': final['time'] / 60,
        'best_metrics': {
            'precision': df['metrics/precision(B)'].max(),
            'recall': df['metrics/recall(B)'].max(),
            'mAP50': df['metrics/mAP50(B)'].max(),
            'mAP50-95': df['metrics/mAP50-95(B)'].max()
        }
    }

def parse_yolov13_results():
    """Parse YOLOv13n results from extracted tar"""
    results_path = Path('extracted_results/research_outputs/yolov13n/experiment_v1.0/results.csv')
    
    if not results_path.exists():
        print(f"Warning: {results_path} not found")
        return None
    
    df = pd.read_csv(results_path)
    
    # Get final epoch results
    final = df.iloc[-1]
    
    return {
        'model_name': 'YOLOv13n',
        'epochs': len(df),
        'final_metrics': {
            'precision': final['metrics/precision(B)'],
            'recall': final['metrics/recall(B)'],
            'mAP50': final['metrics/mAP50(B)'],
            'mAP75': final['metrics/mAP75(B)'],
            'mAP50-95': final['metrics/mAP50-95(B)']
        },
        'training_time_minutes': final['time'] / 60,
        'best_metrics': {
            'precision': df['metrics/precision(B)'].max(),
            'recall': df['metrics/recall(B)'].max(),
            'mAP50': df['metrics/mAP50(B)'].max(),
            'mAP75': df['metrics/mAP75(B)'].max(),
            'mAP50-95': df['metrics/mAP50-95(B)'].max()
        }
    }

def parse_rtdetr_results():
    """Parse RT-DETR-L results from downloaded CSV"""
    results_path = Path('extracted_results/rtdetr_results.csv')
    
    if not results_path.exists():
        print(f"Warning: {results_path} not found")
        return None
    
    df = pd.read_csv(results_path)
    
    # Get final epoch results
    final = df.iloc[-1]
    
    return {
        'model_name': 'RT-DETR-L',
        'epochs': len(df),
        'final_metrics': {
            'precision': final['metrics/precision(B)'],
            'recall': final['metrics/recall(B)'],
            'mAP50': final['metrics/mAP50(B)'],
            'mAP50-95': final['metrics/mAP50-95(B)']
        },
        'training_time_minutes': final['time'] / 60,
        'best_metrics': {
            'precision': df['metrics/precision(B)'].max(),
            'recall': df['metrics/recall(B)'].max(),
            'mAP50': df['metrics/mAP50(B)'].max(),
            'mAP50-95': df['metrics/mAP50-95(B)'].max()
        }
    }

def parse_faster_rcnn_results():
    """Parse Faster R-CNN results - use latest 15-epoch results"""
    # Try multiple paths in order of preference
    summary_paths = [
        Path('faster_rcnn_15epoch_results.json'),  # Primary: current location
        Path('../final_faster_rcnn_results/research_outputs/faster_rcnn/experiment_v1.0/training_summary.json'),  # Main source
        Path('faster_rcnn_latest/research_outputs/faster_rcnn/experiment_v1.0/training_summary.json'),  # Alternative
        Path('extracted_results/research_outputs/faster_rcnn/experiment_v1.0/training_summary.json')  # Fallback
    ]
    
    summary_path = None
    for path in summary_paths:
        if path.exists():
            summary_path = path
            print(f"✓ Using Faster R-CNN results from: {path}")
            break
    
    if summary_path is None:
        print(f"Warning: Faster R-CNN results not found in any expected location")
        return None
    
    with open(summary_path, 'r') as f:
        data = json.load(f)
    
    return {
        'model_name': 'Faster R-CNN ResNet50-FPN',
        'epochs': data['training']['epochs'],
        'batch_size': data['training']['batch_size'],
        'image_size': data['training']['image_size'],
        'training_time_hours': data['results']['duration_hours'],
        'final_metrics': {
            'mAP50': data['metrics']['mAP50'],
            'mAP75': data['metrics']['mAP75'],
            'mAP50-95': data['metrics']['mAP50-95'],
            'AP_small': data['metrics']['AP_small'],
            'AP_medium': data['metrics']['AP_medium'],
            'AP_large': data['metrics']['AP_large']
        },
        'hardware': data['hardware']
    }

def generate_updated_json():
    """Generate updated comprehensive results JSON"""
    
    yolov8 = parse_yolov8_results()
    yolov13 = parse_yolov13_results()
    rtdetr = parse_rtdetr_results()
    faster_rcnn = parse_faster_rcnn_results()
    
    # Load existing research results
    existing_path = Path('../research_results/research_results_comprehensive.json')
    if existing_path.exists():
        with open(existing_path, 'r') as f:
            existing = json.load(f)
    else:
        existing = {}
    
    # Update with actual results
    updated = existing.copy()
    
    # Add YOLOv8 results
    if yolov8:
        if 'yolov8n' in updated['models']:
            updated['models']['yolov8n']['training_results'] = {
                'epochs_completed': yolov8['epochs'],
                'training_time_hours': yolov8['training_time_minutes'] / 60,
                'final_metrics': yolov8['final_metrics'],
                'best_metrics': yolov8['best_metrics']
            }
        else:
            updated['models']['yolov8n'] = {
                'model_config': {
                    'full_name': 'YOLOv8 Nano',
                    'architecture': 'Single-stage detector',
                    'backbone': 'CSPDarknet',
                    'pretrained': 'COCO',
                    'batch_size': 32,
                    'gradient_accumulation': 1
                },
                'training_results': {
                    'epochs_completed': yolov8['epochs'],
                    'training_time_hours': yolov8['training_time_minutes'] / 60,
                    'final_metrics': yolov8['final_metrics'],
                    'best_metrics': yolov8['best_metrics']
                }
            }
        print(f"✓ Added YOLOv8n results: mAP50={yolov8['final_metrics']['mAP50']:.4f}")
    
    # Add YOLOv13 results
    if yolov13:
        updated['models']['yolov13n'] = {
            'model_config': {
                'full_name': 'YOLOv13 Nano',
                'architecture': 'Single-stage with HyperACE',
                'backbone': 'HyperACE + FullPAD',
                'pretrained': 'COCO',
                'batch_size': 32,
                'gradient_accumulation': 1
            },
            'training_results': {
                'epochs_completed': yolov13['epochs'],
                'training_time_hours': yolov13['training_time_minutes'] / 60,
                'final_metrics': yolov13['final_metrics'],
                'best_metrics': yolov13['best_metrics']
            }
        }
        print(f"✓ Added YOLOv13n results: mAP50={yolov13['final_metrics']['mAP50']:.4f}")
    
    # Add RT-DETR results
    if rtdetr:
        if 'rtdetr-l' in updated['models']:
            updated['models']['rtdetr-l']['training_results'] = {
                'epochs_completed': rtdetr['epochs'],
                'training_time_hours': rtdetr['training_time_minutes'] / 60,
                'final_metrics': rtdetr['final_metrics'],
                'best_metrics': rtdetr['best_metrics']
            }
        else:
            updated['models']['rtdetr-l'] = {
                'model_config': {
                    'full_name': 'RT-DETR-L',
                    'architecture': 'Transformer-based detector',
                    'backbone': 'ResNet-L + AIFI',
                    'pretrained': 'COCO',
                    'batch_size': 8,
                    'gradient_accumulation': 4
                },
                'training_results': {
                    'epochs_completed': rtdetr['epochs'],
                    'training_time_hours': rtdetr['training_time_minutes'] / 60,
                    'final_metrics': rtdetr['final_metrics'],
                    'best_metrics': rtdetr['best_metrics']
                }
            }
        print(f"✓ Added RT-DETR-L results: mAP50={rtdetr['final_metrics']['mAP50']:.4f}")
    
    # Add Faster R-CNN results
    if faster_rcnn:
        updated['models']['faster_rcnn'] = {
            'model_config': {
                'full_name': 'Faster R-CNN ResNet50-FPN',
                'architecture': 'Two-stage detector',
                'backbone': 'ResNet50 + FPN',
                'pretrained': 'COCO',
                'batch_size': faster_rcnn['batch_size'],
                'gradient_accumulation': 4
            },
            'training_results': {
                'epochs_completed': faster_rcnn['epochs'],
                'training_time_hours': faster_rcnn['training_time_hours'],
                'final_metrics': faster_rcnn['final_metrics']
            }
        }
        print(f"✓ Added Faster R-CNN results: mAP50={faster_rcnn['final_metrics']['mAP50']:.2f}%")
    
    # Calculate total training time
    total_time = 0
    if yolov8:
        total_time += yolov8['training_time_minutes'] / 60
    if yolov13:
        total_time += yolov13['training_time_minutes'] / 60
    if rtdetr:
        total_time += rtdetr['training_time_minutes'] / 60
    if faster_rcnn:
        total_time += faster_rcnn['training_time_hours']
    
    updated['total_training_time_hours'] = total_time
    
    # Save updated results
    output_path = Path('research_results_with_actual_data.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(updated, f, indent=2)
    
    print(f"\n✓ Saved updated results to: {output_path}")
    print(f"  Total models: {len(updated.get('models', {}))}")
    print(f"  Total training time: {total_time:.2f} hours")
    
    return updated

def generate_comparison_table():
    """Generate a comparison table with actual results"""
    
    yolov8 = parse_yolov8_results()
    yolov13 = parse_yolov13_results()
    rtdetr = parse_rtdetr_results()
    faster_rcnn = parse_faster_rcnn_results()
    
    comparison = []
    
    if yolov8:
        comparison.append({
            'Model': 'YOLOv8n',
            'Epochs': yolov8['epochs'],
            'mAP50': yolov8['final_metrics']['mAP50'] * 100,
            'mAP50-95': yolov8['final_metrics']['mAP50-95'] * 100,
            'Precision': yolov8['final_metrics']['precision'] * 100,
            'Recall': yolov8['final_metrics']['recall'] * 100,
            'Training Time (hrs)': yolov8['training_time_minutes'] / 60
        })
    
    if rtdetr:
        comparison.append({
            'Model': 'RT-DETR-L',
            'Epochs': rtdetr['epochs'],
            'mAP50': rtdetr['final_metrics']['mAP50'] * 100,
            'mAP50-95': rtdetr['final_metrics']['mAP50-95'] * 100,
            'Precision': rtdetr['final_metrics']['precision'] * 100,
            'Recall': rtdetr['final_metrics']['recall'] * 100,
            'Training Time (hrs)': rtdetr['training_time_minutes'] / 60
        })
    
    if yolov13:
        comparison.append({
            'Model': 'YOLOv13n',
            'Epochs': yolov13['epochs'],
            'mAP50': yolov13['final_metrics']['mAP50'] * 100,
            'mAP50-95': yolov13['final_metrics']['mAP50-95'] * 100,
            'Precision': yolov13['final_metrics']['precision'] * 100,
            'Recall': yolov13['final_metrics']['recall'] * 100,
            'Training Time (hrs)': yolov13['training_time_minutes'] / 60
        })
    
    if faster_rcnn:
        comparison.append({
            'Model': 'Faster R-CNN',
            'Epochs': faster_rcnn['epochs'],
            'mAP50': faster_rcnn['final_metrics']['mAP50'],
            'mAP50-95': faster_rcnn['final_metrics']['mAP50-95'],
            'Precision': None,
            'Recall': None,
            'Training Time (hrs)': faster_rcnn['training_time_hours']
        })
    
    df = pd.DataFrame(comparison)
    
    # Save to CSV
    csv_path = Path('actual_training_comparison.csv')
    df.to_csv(csv_path, index=False, float_format='%.2f')
    print(f"✓ Saved comparison table to: {csv_path}")
    
    # Print formatted table
    print("\n" + "="*80)
    print("ACTUAL TRAINING RESULTS COMPARISON")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)
    
    return df

def main():
    print("="*80)
    print("Parsing Actual Training Results from Tar Files")
    print("="*80)
    print()
    
    # Parse results
    print("Parsing YOLOv13n results...")
    yolov13 = parse_yolov13_results()
    if yolov13:
        print(f"  Final mAP50: {yolov13['final_metrics']['mAP50']*100:.2f}%")
        print(f"  Final mAP50-95: {yolov13['final_metrics']['mAP50-95']*100:.2f}%")
        print(f"  Training time: {yolov13['training_time_minutes']:.1f} minutes")
    
    print()
    print("Parsing Faster R-CNN results...")
    faster_rcnn = parse_faster_rcnn_results()
    if faster_rcnn:
        print(f"  Final mAP50: {faster_rcnn['final_metrics']['mAP50']:.2f}%")
        print(f"  Final mAP50-95: {faster_rcnn['final_metrics']['mAP50-95']:.2f}%")
        print(f"  Training time: {faster_rcnn['training_time_hours']*60:.1f} minutes")
    
    print()
    print("="*80)
    
    # Generate updated JSON
    print("\nGenerating updated results JSON...")
    updated_data = generate_updated_json()
    
    # Generate comparison table
    print("\nGenerating comparison table...")
    comparison_df = generate_comparison_table()
    
    print("\n" + "="*80)
    print("✅ COMPLETE! Actual training results parsed and saved.")
    print("="*80)
    print("\nGenerated files:")
    print("  - research_results_with_actual_data.json")
    print("  - actual_training_comparison.csv")
    print()
    print("Next step: Run generate_report.py to create updated Word/Markdown reports")
    print()

if __name__ == '__main__':
    main()
