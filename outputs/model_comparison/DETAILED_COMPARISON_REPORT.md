# Object Detection Model Comparison Report

**Generated:** 2026-01-20 09:34:24  
**Dataset:** PPE Safety Equipment (Optimized)  
**Dataset Size:** ~10k images  
**Classes:** 2  

---

## Executive Summary


### 🏆 Key Findings

- **Best Accuracy:** YOLOv13 with mAP@0.5:0.95 of 0.1967
- **Fastest Training:** YOLOv13 completed in 1.65 hours
- **Most Efficient:** YOLOv13 achieved 0.1195 mAP per training hour

---

## Detailed Results


### YOLOv13

| Metric | Value |
|--------|-------|
| **Status** | ✅ SUCCESS |
| **mAP@0.5** | 0.3762 |
| **mAP@0.5:0.95** | 0.1967 |
| **Precision** | 0.4799 |
| **Recall** | 0.3780 |
| **F1 Score** | 0.4229 |
| **Training Time** | 1.65 hours (98.7 min) |
| **Epochs** | 10 |
| **Image Size** | 512x512 |
| **Batch Size** | 16 |
| **Efficiency** | 0.1195 mAP/hour |
| **Best Weights** | `outputs\model_comparison\yolov13\weights\best.pt` |


### RT-DETR

| Metric | Value |
|--------|-------|
| **Status** | ✅ SUCCESS |
| **mAP@0.5** | 0.3540 |
| **mAP@0.5:0.95** | 0.1872 |
| **Precision** | 0.4679 |
| **Recall** | 0.3615 |
| **F1 Score** | 0.4079 |
| **Training Time** | 54.72 hours (3283.5 min) |
| **Epochs** | 10 |
| **Image Size** | 512x512 |
| **Batch Size** | 8 |
| **Efficiency** | 0.0034 mAP/hour |
| **Best Weights** | `outputs\model_comparison\rtdetr\weights\best.pt` |


---

## Comparative Analysis

### Performance Metrics

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 Score | Time (h) | Efficiency |
|-------|---------|--------------|-----------|---------|----------|----------|------------|
| YOLOv13 | 0.3762 | 0.1967 | 0.4799 | 0.3780 | 0.4229 | 1.65 | 0.1195 |
| RT-DETR | 0.3540 | 0.1872 | 0.4679 | 0.3615 | 0.4079 | 54.72 | 0.0034 |

---

## Visualizations

All comparison charts have been generated in the `outputs/model_comparison/visualizations/` directory:

1. **map_comparison.png** - Side-by-side mAP comparison
2. **training_time_comparison.png** - Training duration analysis
3. **precision_recall_comparison.png** - Precision vs Recall metrics
4. **f1_score_comparison.png** - F1 score comparison
5. **efficiency_comparison.png** - Training efficiency analysis
6. **radar_comparison.png** - Multi-metric radar chart
7. **accuracy_vs_time_scatter.png** - Trade-off analysis
8. **summary_table.png** - Comprehensive metrics table
9. **metrics_dashboard.png** - All-in-one dashboard

---

## Recommendations

✅ **YOLOv13** is the clear winner - achieving both the highest accuracy and fastest training time.


## Conclusion

This comprehensive comparison provides insights into model performance across multiple dimensions. 
Consider your specific requirements (accuracy vs speed vs resource constraints) when selecting a model for deployment.

---

*Report generated automatically by the model comparison framework*
