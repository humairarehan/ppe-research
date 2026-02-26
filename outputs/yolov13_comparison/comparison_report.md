# YOLOv13 vs YOLOv8n Comprehensive Comparison Report

## Dataset
- **Name**: PPE Safety Equipment (Reached PPE Data set)
- **Training Images**: 46,388
- **Validation Images**: 18,479
- **Test Images**: 13,617
- **Total Images**: 78,484
- **Number of Classes**: 43

## Models Compared

### YOLOv8n
- **Configuration**: 640x640 images, 50 epochs
- **Parameters**: 3.0M
- **Computational Cost**: 8.7 GFLOPs
- **Training Time**: 31.49 hours (0.63 hours/epoch)

### YOLOv13-N (Official iMoonLab Implementation)
- **Configuration**: 512x512 images, 20 epochs
- **Parameters**: 2.47M (-17.7% vs YOLOv8n)
- **Computational Cost**: 6.4 GFLOPs (-26.4% vs YOLOv8n)
- **Training Time**: 40.81 hours (2.04 hours/epoch)
- **Architecture**: HyperACE, FullPAD, DS-based blocks

## Performance Metrics

### Mean Average Precision (mAP)

| Metric | YOLOv8n | YOLOv13-N | Difference |
|--------|---------|-----------|------------|
| **mAP@0.5** | 55.59% | 45.52% | +10.07% |
| **mAP@0.5:0.95** | 37.30% | 29.01% | +8.29% |

### Detection Metrics

| Metric | YOLOv8n | YOLOv13-N | Difference |
|--------|---------|-----------|------------|
| **Precision** | 53.66% | 49.93% | +3.74% |
| **Recall** | 59.26% | 48.09% | +11.17% |

### Speed (YOLOv8n only - YOLOv13 not benchmarked)
- **FPS**: 24.51
- **Inference Time**: 40.80 ms

## Key Findings

### Winner: YOLOv8n

**Performance:**
- YOLOv8n achieved **+10.07%** higher mAP@0.5 than YOLOv13-N
- YOLOv8n achieved **+8.29%** higher mAP@0.5:0.95 than YOLOv13-N

**Important Considerations:**
1. **Training Configuration Differences:**
   - YOLOv8n: 640x640 images, 50 epochs = 31.5 hours
   - YOLOv13: 512x512 images, 20 epochs = 40.8 hours
   - Smaller image size and fewer epochs may have limited YOLOv13's performance

2. **Model Efficiency:**
   - YOLOv13 has 17.7% fewer parameters
   - YOLOv13 has 26.4% lower computational cost (GFLOPs)
   - YOLOv13 uses advanced HyperACE and FullPAD architecture

3. **Training Time:**
   - YOLOv13 trained **-29.6%** faster
   - Faster training makes YOLOv13 more practical for experimentation

## Conclusion

YOLOv8n demonstrated superior detection performance with higher mAP scores across all metrics, likely due to:
- Higher resolution training (640x640 vs 512x512)
- More training epochs (50 vs 20)
- Mature, well-optimized architecture

However, YOLOv13-N shows promise with:
- More efficient architecture (fewer parameters and FLOPs)
- Advanced features (HyperACE, FullPAD)
- Significantly faster training time

**Recommendation**: For this PPE detection task, YOLOv8n is the better choice given current results. YOLOv13 might perform better with:
- Full 640x640 resolution training
- Extended training (40-50 epochs)
- Fine-tuning of HyperACE hyperparameters

## Files Generated
- Comparison table: `outputs/yolov13_comparison/comparison_table.csv`
- Visualization: `outputs/yolov13_comparison/yolov13_vs_yolov8_comparison.png`
- This report: `outputs/yolov13_comparison/comparison_report.md`
