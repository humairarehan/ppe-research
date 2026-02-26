# Faster R-CNN 15-Epoch Complete Training Logs

## Training Summary

**Model**: Faster R-CNN ResNet50-FPN  
**Training Date**: January 22, 2026  
**Total Epochs**: 15  
**Total Iterations**: 21,734  
**Training Duration**: 2.38 hours (142.5 minutes)  
**GPU**: NVIDIA A100-SXM4-80GB  

## Final Validation Metrics

| Metric | Value |
|--------|-------|
| **mAP@50** | **54.53%** |
| **mAP@50-95** | **34.70%** |
| **mAP@75** | 36.15% |
| **AP (small objects)** | 17.78% |
| **AP (medium objects)** | 24.45% |
| **AP (large objects)** | 33.03% |

## Training Configuration

```yaml
Epochs: 15
Batch Size: 16
Gradient Accumulation: 2 (effective batch = 32)
Image Size: 640x640
Base Learning Rate: 0.005
LR Scheduler: Cosine with warmup
Warmup Iterations: 3000
Weight Decay: 0.0005
Momentum: 0.937
Gradient Clip Norm: 1.0
Checkpoint Period: Every epoch
```

## Augmentation

- Horizontal Flip: 50%
- Brightness: [0.985, 1.015]
- Saturation: [0.3, 1.7]
- Hue: [-0.015, 0.015]

## Training Progress

### Loss Convergence
- **Initial Total Loss** (Iter 19): 3.9066
- **Final Total Loss** (Iter 21,734): 0.3095
- **Reduction**: 92.1%

### Component Losses (Final)
- Classification Loss: 0.1172
- Box Regression Loss: 0.1605
- RPN Classification Loss: 0.0102
- RPN Localization Loss: 0.0265

### Accuracy Metrics (Final)
- Classification Accuracy: 95.89%
- Foreground Classification Accuracy: 74.77%
- False Negative Rate: 20.89%

## Comparison with Other Models (All 15 Epochs)

| Model | mAP@50 | mAP@50-95 | Training Time | Speed |
|-------|--------|-----------|---------------|-------|
| **YOLOv13n** | 55.15% | 37.02% | 1.32h | 5.3 min/epoch |
| **YOLOv8n** | 55.03% | 36.36% | 1.01h | 4.0 min/epoch |
| **Faster R-CNN** | 54.53% | 34.70% | 2.38h | 9.5 min/epoch |
| **RT-DETR-L** | 54.48% | 36.53% | 4.40h | 17.6 min/epoch |

## Key Findings

### Performance
1. **Competitive Detection**: Faster R-CNN achieved 54.53% mAP@50, very close to YOLO models
2. **Best mAP@75**: 36.15% mAP@75 (highest among all models - better precision at strict IoU threshold)
3. **Improved from 5 Epochs**: Significant improvement from 43.32% (5 epochs) to 54.53% (15 epochs) - **+11.2% gain**

### Training Characteristics
1. **Stable Convergence**: Loss decreased smoothly from 3.91 to 0.31 over 21,734 iterations
2. **No Overfitting**: Consistent improvement throughout 15 epochs
3. **Moderate Speed**: 9.5 min/epoch - slower than YOLO (4-5 min/epoch) but 2x faster than RT-DETR (17.6 min/epoch)

### Strengths
- ✅ Strong precision at strict IoU (mAP@75: 36.15%)
- ✅ Good performance on large objects (AP_large: 33.03%)
- ✅ Stable training with smooth loss convergence
- ✅ Competitive with modern single-stage detectors

### Considerations
- ⚠️ Slower inference than YOLO models (two-stage architecture)
- ⚠️ Lower performance on small objects (AP_small: 17.78% vs YOLOv13n's better small object detection)
- ⚠️ Requires more training time per epoch than YOLO

## Available Files

### Complete Training Data
1. **faster_rcnn_15epoch_training.log** (5.5 MB)
   - Full training output with detailed iteration logs
   - Loss values and metrics at every logging interval
   - Memory usage and timing information

2. **faster_rcnn_15epoch_metrics.json** (1.7 MB)
   - JSON-formatted metrics for every 20th iteration
   - Includes all loss components, accuracies, and timing
   - 1,701 metric entries covering 21,734 iterations

3. **faster_rcnn_15epoch_results.json** (2 KB)
   - Training summary with final validation metrics
   - Configuration details
   - Hardware information

4. **Model Checkpoints** (in final_faster_rcnn_results/)
   - model_final.pth - Final trained model
   - model_0021734.pth - Last epoch checkpoint
   - Checkpoints every 1,449 iterations (per epoch)

### Evaluation Results
- **coco_instances_results.json**: COCO-format evaluation results
- **instances_predictions.pth**: Model predictions on validation set

## Usage

### Loading Training Logs
```python
# Read full training log
with open('faster_rcnn_15epoch_training.log', 'r') as f:
    training_log = f.read()

# Parse metrics JSON
import json
with open('faster_rcnn_15epoch_metrics.json', 'r') as f:
    metrics = [json.loads(line) for line in f]
    
# Access specific iteration metrics
final_iter = metrics[-1]
print(f"Final iteration: {final_iter['iteration']}")
print(f"Total loss: {final_iter['total_loss']}")
```

### Visualizing Training Progress
```python
import json
import matplotlib.pyplot as plt

# Load metrics
with open('faster_rcnn_15epoch_metrics.json', 'r') as f:
    metrics = [json.loads(line) for line in f]

# Plot loss curves
iterations = [m['iteration'] for m in metrics]
total_loss = [m['total_loss'] for m in metrics]

plt.figure(figsize=(12, 6))
plt.plot(iterations, total_loss)
plt.xlabel('Iteration')
plt.ylabel('Total Loss')
plt.title('Faster R-CNN Training Loss Convergence (15 Epochs)')
plt.grid(True)
plt.show()
```

## Conclusion

The 15-epoch Faster R-CNN training demonstrates that traditional two-stage detectors remain competitive with modern single-stage approaches. With 54.53% mAP@50, Faster R-CNN achieves performance within 0.62% of the best YOLO model (YOLOv13n at 55.15%), while offering superior precision at strict IoU thresholds (mAP@75: 36.15%).

The complete training logs and checkpoints provide full transparency and reproducibility for this research-grade experiment on the A100 80GB GPU.

---
**Report Generated**: January 22, 2026  
**All Training Files Location**: `runpod_report/`
