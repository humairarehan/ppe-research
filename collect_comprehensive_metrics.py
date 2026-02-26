#!/usr/bin/env python3
"""
Comprehensive Metrics Collection and Analysis
- Collects all metrics from trained models
- Generates comparison reports and visualizations
- Exports to multiple formats (JSON, CSV, HTML)
"""

import os
import json
import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import pandas as pd
import numpy as np


class ComprehensiveMetricsAnalyzer:
    """Collect and analyze all metrics from training"""
    
    def __init__(self):
        self.metrics_dir = 'results'
        self.output_dir = 'results/metrics_analysis'
        os.makedirs(self.output_dir, exist_ok=True)
    
    def collect_all_metrics(self) -> Dict[str, Any]:
        """Collect metrics from all models"""
        
        all_metrics = {
            'collection_date': datetime.now().isoformat(),
            'models': {},
            'summary': {}
        }
        
        # Collect from each model
        for model_name in ['yolov8n', 'yolov13n', 'rtdetr']:
            try:
                metrics = self._collect_model_metrics(model_name)
                all_metrics['models'][model_name] = metrics
            except Exception as e:
                print(f"Error collecting metrics for {model_name}: {e}")
                all_metrics['models'][model_name] = {'error': str(e)}
        
        # Generate summary
        all_metrics['summary'] = self._generate_summary(all_metrics['models'])
        
        return all_metrics
    
    def _collect_model_metrics(self, model_name: str) -> Dict[str, Any]:
        """Collect metrics for a single model"""
        
        metrics = {
            'model': model_name,
            'per_epoch': {},
            'final': {},
            'best': {},
            'training_info': {},
            'checkpoints': []
        }
        
        # Read results.csv
        results_csv = Path(f'outputs/{model_name}/train/results.csv')
        
        if not results_csv.exists():
            print(f"Warning: {results_csv} not found")
            return metrics
        
        df = pd.read_csv(results_csv)
        
        # Per-epoch metrics
        for idx, row in df.iterrows():
            epoch = int(row.get('epoch', idx))
            metrics['per_epoch'][epoch] = {
                'epoch': epoch,
                'loss/train': float(row.get('train/box_loss', 0)),
                'loss/cls': float(row.get('train/cls_loss', 0)),
                'loss/dfl': float(row.get('train/dfl_loss', 0)),
                'mAP50': float(row.get('metrics/mAP50(B)', 0)),
                'mAP50_95': float(row.get('metrics/mAP50-95(B)', 0)),
                'precision': float(row.get('metrics/precision(B)', 0)),
                'recall': float(row.get('metrics/recall(B)', 0)),
                'val/box_loss': float(row.get('val/box_loss', 0)),
                'val/cls_loss': float(row.get('val/cls_loss', 0)),
                'val/dfl_loss': float(row.get('val/dfl_loss', 0)),
            }
        
        # Final metrics
        last_row = df.iloc[-1]
        metrics['final'] = {
            'epoch': int(last_row.get('epoch', 0)),
            'mAP50': float(last_row.get('metrics/mAP50(B)', 0)),
            'mAP50_95': float(last_row.get('metrics/mAP50-95(B)', 0)),
            'precision': float(last_row.get('metrics/precision(B)', 0)),
            'recall': float(last_row.get('metrics/recall(B)', 0)),
            'loss_train': float(last_row.get('train/box_loss', 0)) + \
                         float(last_row.get('train/cls_loss', 0)) + \
                         float(last_row.get('train/dfl_loss', 0)),
            'loss_val': float(last_row.get('val/box_loss', 0)) + \
                       float(last_row.get('val/cls_loss', 0)) + \
                       float(last_row.get('val/dfl_loss', 0)),
        }
        
        # Best metrics
        best_map_idx = df['metrics/mAP50(B)'].idxmax()
        best_row = df.iloc[best_map_idx]
        metrics['best'] = {
            'epoch': int(best_row.get('epoch', 0)),
            'mAP50': float(best_row.get('metrics/mAP50(B)', 0)),
            'mAP50_95': float(best_row.get('metrics/mAP50-95(B)', 0)),
            'precision': float(best_row.get('metrics/precision(B)', 0)),
            'recall': float(best_row.get('metrics/recall(B)', 0)),
        }
        
        # Check for checkpoints
        weights_dir = Path(f'outputs/{model_name}/train/weights')
        if weights_dir.exists():
            checkpoints = sorted(weights_dir.glob('epoch*.pt'))
            metrics['checkpoints'] = [
                {
                    'name': cp.name,
                    'size_mb': cp.stat().st_size / 1e6,
                    'path': str(cp)
                }
                for cp in checkpoints
            ]
        
        return metrics
    
    def _generate_summary(self, models: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comparison summary"""
        
        summary = {
            'best_accuracy': {},
            'best_speed': {},
            'best_efficiency': {},
            'comparison_table': []
        }
        
        # Collect comparison data
        comparison_data = []
        for model_name, metrics in models.items():
            if 'error' not in metrics:
                final = metrics.get('final', {})
                best = metrics.get('best', {})
                comparison_data.append({
                    'model': model_name,
                    'mAP50': best.get('mAP50', 0),
                    'mAP50_95': best.get('mAP50_95', 0),
                    'precision': best.get('precision', 0),
                    'recall': best.get('recall', 0),
                    'best_epoch': best.get('epoch', 0),
                })
        
        # Sort by metrics
        if comparison_data:
            comparison_data_sorted = sorted(comparison_data, key=lambda x: x['mAP50'], reverse=True)
            summary['best_accuracy'] = comparison_data_sorted[0] if comparison_data_sorted else {}
            summary['comparison_table'] = comparison_data_sorted
        
        return summary
    
    def export_to_csv(self, all_metrics: Dict[str, Any]) -> None:
        """Export comparison to CSV"""
        
        csv_file = Path(self.output_dir) / 'model_comparison.csv'
        
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                'Model',
                'Best_mAP50',
                'Best_mAP50-95',
                'Best_Precision',
                'Best_Recall',
                'Best_Epoch',
                'Final_mAP50',
                'Final_Loss_Train',
                'Final_Loss_Val',
                'Checkpoints_Saved'
            ])
            
            # Data rows
            for model_name, metrics in all_metrics['models'].items():
                if 'error' not in metrics:
                    best = metrics.get('best', {})
                    final = metrics.get('final', {})
                    checkpoints = len(metrics.get('checkpoints', []))
                    
                    writer.writerow([
                        model_name,
                        f"{best.get('mAP50', 0):.4f}",
                        f"{best.get('mAP50_95', 0):.4f}",
                        f"{best.get('precision', 0):.4f}",
                        f"{best.get('recall', 0):.4f}",
                        best.get('epoch', 'N/A'),
                        f"{final.get('mAP50', 0):.4f}",
                        f"{final.get('loss_train', 0):.4f}",
                        f"{final.get('loss_val', 0):.4f}",
                        checkpoints
                    ])
        
        print(f"✓ CSV report saved to: {csv_file}")
    
    def export_to_json(self, all_metrics: Dict[str, Any]) -> None:
        """Export full metrics to JSON"""
        
        json_file = Path(self.output_dir) / 'full_metrics.json'
        
        with open(json_file, 'w') as f:
            json.dump(all_metrics, f, indent=2)
        
        print(f"✓ Full metrics JSON saved to: {json_file}")
    
    def generate_html_report(self, all_metrics: Dict[str, Any]) -> None:
        """Generate HTML report"""
        
        html_file = Path(self.output_dir) / 'training_report.html'
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>A100 80GB Training Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                th {{ background-color: #4CAF50; color: white; }}
                tr:nth-child(even) {{ background-color: #f2f2f2; }}
                .metric {{ font-weight: bold; color: #2196F3; }}
                h2 {{ color: #333; }}
            </style>
        </head>
        <body>
            <h1>A100 SXM 80GB Training Report</h1>
            <p>Generated: {datetime.now().isoformat()}</p>
            
            <h2>Summary</h2>
            <p>Models Trained: {len(all_metrics['models'])}</p>
            
            <h2>Model Comparison</h2>
            <table>
                <tr>
                    <th>Model</th>
                    <th>Best mAP@0.5</th>
                    <th>Best mAP@0.5:0.95</th>
                    <th>Best Precision</th>
                    <th>Best Recall</th>
                    <th>Best Epoch</th>
                    <th>Checkpoints</th>
                </tr>
        """
        
        for entry in all_metrics['summary'].get('comparison_table', []):
            html_content += f"""
                <tr>
                    <td>{entry['model']}</td>
                    <td class="metric">{entry['mAP50']:.4f}</td>
                    <td class="metric">{entry['mAP50_95']:.4f}</td>
                    <td>{entry['precision']:.4f}</td>
                    <td>{entry['recall']:.4f}</td>
                    <td>{entry['best_epoch']}</td>
                    <td>{len(all_metrics['models'][entry['model']].get('checkpoints', []))}</td>
                </tr>
            """
        
        html_content += """
            </table>
            
            <h2>Detailed Metrics</h2>
        """
        
        for model_name, metrics in all_metrics['models'].items():
            if 'error' not in metrics:
                best = metrics.get('best', {})
                final = metrics.get('final', {})
                
                html_content += f"""
                <h3>{model_name.upper()}</h3>
                <p>
                    <strong>Best Metrics (Epoch {best.get('epoch')})</strong><br>
                    mAP@0.5: {best.get('mAP50', 0):.4f}<br>
                    mAP@0.5:0.95: {best.get('mAP50_95', 0):.4f}<br>
                    Precision: {best.get('precision', 0):.4f}<br>
                    Recall: {best.get('recall', 0):.4f}
                </p>
                <p>
                    <strong>Final Metrics</strong><br>
                    Training Loss: {final.get('loss_train', 0):.4f}<br>
                    Validation Loss: {final.get('loss_val', 0):.4f}<br>
                    mAP@0.5: {final.get('mAP50', 0):.4f}
                </p>
                """
        
        html_content += """
        </body>
        </html>
        """
        
        with open(html_file, 'w') as f:
            f.write(html_content)
        
        print(f"✓ HTML report saved to: {html_file}")
    
    def print_summary(self, all_metrics: Dict[str, Any]) -> None:
        """Print summary to console"""
        
        print("\n" + "="*80)
        print("COMPREHENSIVE TRAINING METRICS SUMMARY")
        print("="*80)
        
        print("\n📊 Model Comparison (Best Results):")
        print("-" * 80)
        print(f"{'Model':<15} {'mAP@0.5':<12} {'mAP@0.5:0.95':<14} {'Precision':<12} {'Recall':<10} {'Epoch':<8} {'Checkpoints':<12}")
        print("-" * 80)
        
        for entry in all_metrics['summary'].get('comparison_table', []):
            model = entry['model']
            checkpoints = len(all_metrics['models'][model].get('checkpoints', []))
            print(f"{entry['model']:<15} {entry['mAP50']:<12.4f} {entry['mAP50_95']:<14.4f} {entry['precision']:<12.4f} {entry['recall']:<10.4f} {entry['best_epoch']:<8} {checkpoints:<12}")
        
        print("\n🏆 Best Performance:")
        if all_metrics['summary'].get('best_accuracy'):
            best = all_metrics['summary']['best_accuracy']
            print(f"  Accuracy: {best['model']} (mAP@0.5: {best['mAP50']:.4f})")
        
        print("\n📁 Output Files:")
        print(f"  - {Path(self.output_dir) / 'full_metrics.json'}")
        print(f"  - {Path(self.output_dir) / 'model_comparison.csv'}")
        print(f"  - {Path(self.output_dir) / 'training_report.html'}")
        
        print("\n✅ Metrics collection complete!")


def main():
    """Main execution"""
    
    analyzer = ComprehensiveMetricsAnalyzer()
    
    print("\n" + "="*80)
    print("COLLECTING COMPREHENSIVE METRICS FROM ALL MODELS")
    print("="*80)
    
    all_metrics = analyzer.collect_all_metrics()
    
    # Export to multiple formats
    analyzer.export_to_json(all_metrics)
    analyzer.export_to_csv(all_metrics)
    analyzer.generate_html_report(all_metrics)
    
    # Print summary
    analyzer.print_summary(all_metrics)


if __name__ == "__main__":
    main()
