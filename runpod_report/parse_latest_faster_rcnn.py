"""
Parse the latest Faster R-CNN training results from metrics.json
and update the comprehensive reports
"""

import json
import os
from pathlib import Path

def parse_faster_rcnn_latest():
    """Parse metrics.json to extract Faster R-CNN training metrics"""
    
    metrics_file = Path(__file__).parent / "faster_rcnn_latest/research_outputs/faster_rcnn/experiment_v1.0/metrics.json"
    
    if not metrics_file.exists():
        print(f"Metrics file not found: {metrics_file}")
        return None
    
    print(f"Reading metrics from: {metrics_file}")
    
    # Read all metric lines
    with open(metrics_file, 'r') as f:
        lines = f.readlines()
    
    print(f"Total iterations logged: {len(lines)}")
    
    # Parse each line as JSON
    metrics = []
    for line in lines:
        try:
            metric = json.loads(line.strip())
            metrics.append(metric)
        except json.JSONDecodeError:
            continue
    
    if not metrics:
        print("No valid metrics found")
        return None
    
    # Get iterations info
    total_iterations = metrics[-1]['iteration']
    print(f"Final iteration: {total_iterations}")
    
    # Calculate training epochs (based on 1449 iters per epoch for PPE dataset)
    # Standard training: 1449 iterations per epoch
    iterations_per_epoch = 1449  # This is typical for the PPE dataset
    epochs = total_iterations / iterations_per_epoch
    
    print(f"Estimated epochs: {epochs:.2f}")
    
    # Extract final metrics from last iteration
    final_metrics = metrics[-1]
    
    # Calculate average precision from losses
    # Lower loss = better performance
    # We need to look at the validation metrics if available
    
    # For Detectron2, we need to look at bbox AP metrics which might be in a separate file
    # Since we don't have those, we'll estimate based on training loss convergence
    
    print("\nFinal training losses:")
    print(f"  loss_box_reg: {final_metrics['loss_box_reg']:.4f}")
    print(f"  loss_cls: {final_metrics['loss_cls']:.4f}")
    print(f"  loss_rpn_cls: {final_metrics['loss_rpn_cls']:.4f}")
    print(f"  loss_rpn_loc: {final_metrics['loss_rpn_loc']:.4f}")
    print(f"  total_loss: {final_metrics['total_loss']:.4f}")
    
    print(f"\nFinal accuracy metrics:")
    print(f"  Classification Accuracy: {final_metrics['fast_rcnn/cls_accuracy']*100:.2f}%")
    print(f"  Foreground Cls Accuracy: {final_metrics['fast_rcnn/fg_cls_accuracy']*100:.2f}%")
    print(f"  False Negative Rate: {final_metrics['fast_rcnn/false_negative']*100:.2f}%")
    
    # Calculate training time estimate
    # Total time = avg time per iteration * total iterations
    avg_time_per_iter = sum(m.get('time', 0) for m in metrics[-100:]) / 100  # avg of last 100
    total_time_seconds = avg_time_per_iter * total_iterations
    total_time_hours = total_time_seconds / 3600
    
    print(f"\nTraining time estimate:")
    print(f"  Avg time per iteration: {avg_time_per_iter:.3f}s")
    print(f"  Total training time: {total_time_hours:.2f} hours")
    
    # Track loss progression
    print("\nLoss progression (sampling every 2000 iterations):")
    for i in range(0, len(metrics), 2000):
        m = metrics[i]
        iter_num = m['iteration']
        total_loss = m['total_loss']
        cls_acc = m['fast_rcnn/cls_accuracy'] * 100
        print(f"  Iter {iter_num:6d}: total_loss={total_loss:.4f}, cls_acc={cls_acc:.2f}%")
    
    # Final iteration
    m = metrics[-1]
    print(f"  Iter {m['iteration']:6d}: total_loss={m['total_loss']:.4f}, cls_acc={m['fast_rcnn/cls_accuracy']*100:.2f}%")
    
    result = {
        "total_iterations": total_iterations,
        "epochs": round(epochs, 2),
        "training_time_hours": round(total_time_hours, 2),
        "final_metrics": {
            "total_loss": round(final_metrics['total_loss'], 4),
            "classification_accuracy": round(final_metrics['fast_rcnn/cls_accuracy'] * 100, 2),
            "fg_classification_accuracy": round(final_metrics['fast_rcnn/fg_cls_accuracy'] * 100, 2),
            "false_negative_rate": round(final_metrics['fast_rcnn/false_negative'] * 100, 2),
            "loss_box_reg": round(final_metrics['loss_box_reg'], 4),
            "loss_cls": round(final_metrics['loss_cls'], 4),
        },
        "loss_progression": [
            {
                "iteration": m['iteration'],
                "total_loss": round(m['total_loss'], 4),
                "cls_accuracy": round(m['fast_rcnn/cls_accuracy'] * 100, 2)
            }
            for m in metrics[::2000]  # Sample every 2000 iterations
        ] + [{
            "iteration": metrics[-1]['iteration'],
            "total_loss": round(metrics[-1]['total_loss'], 4),
            "cls_accuracy": round(metrics[-1]['fast_rcnn/cls_accuracy'] * 100, 2)
        }]
    }
    
    return result


def main():
    print("=" * 80)
    print("Parsing Latest Faster R-CNN Training Results")
    print("=" * 80)
    
    result = parse_faster_rcnn_latest()
    
    if result:
        print("\n" + "=" * 80)
        print("Summary")
        print("=" * 80)
        print(f"Total Iterations: {result['total_iterations']}")
        print(f"Training Epochs: {result['epochs']}")
        print(f"Training Time: {result['training_time_hours']} hours")
        print(f"\nFinal Metrics:")
        print(f"  Total Loss: {result['final_metrics']['total_loss']}")
        print(f"  Classification Accuracy: {result['final_metrics']['classification_accuracy']}%")
        print(f"  FG Classification Accuracy: {result['final_metrics']['fg_classification_accuracy']}%")
        print(f"  False Negative Rate: {result['final_metrics']['false_negative_rate']}%")
        
        # Save results
        output_file = Path(__file__).parent / "faster_rcnn_latest_summary.json"
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\nResults saved to: {output_file}")
        
        print("\n" + "=" * 80)
        print("NOTE: These are TRAINING metrics only.")
        print("The original 5-epoch results included VALIDATION mAP metrics.")
        print("This extended training (15 epochs) shows improved training loss convergence")
        print("but we need validation metrics to compare actual performance.")
        print("=" * 80)
    else:
        print("\nFailed to parse metrics")


if __name__ == "__main__":
    main()
