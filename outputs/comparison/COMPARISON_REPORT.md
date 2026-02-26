# Object Detection Models Comparison Report

**Dataset:** PPE Safety Equipment (Reached PPE Data set)  
**Total Images:** 78,484 (46,388 train / 18,479 valid / 13,617 test)  
**Classes:** 43 PPE categories  
**Generated:** 2025-12-15 15:42:34

---

## Performance Metrics Comparison

| Model | mAP@0.5 (%) | mAP@0.5:0.95 (%) | Precision (%) | Recall (%) | FPS | Inference (ms) | Training Time (h) |
|-------|-------------|------------------|---------------|------------|-----|----------------|-------------------|
| YOLOv8n | 55.59 | 37.30 | 53.66 | 59.26 | 24.51 | 40.80 | 31.49 |

---

## Key Findings

### Best Accuracy
**YOLOv8n** - 37.30% mAP@0.5:0.95

### Fastest Inference
**YOLOv8n** - 24.51 FPS (40.80 ms/image)

### Best Balance (Accuracy + Speed)
**YOLOv8n** - Balanced performance for production use

---

## Detailed Analysis

### YOLOv8n

**Performance:**
- mAP@0.5: 55.59%
- mAP@0.5:0.95: 37.30%
- Precision: 53.66%
- Recall: 59.26%

**Speed:**
- FPS: 24.51
- Inference Time: 40.80 ms/image

**Training:**
- Total Time: 31.49 hours

---

## Recommendations

1. **For Production Deployment:** Choose model with best balance of accuracy and speed
2. **For High Accuracy Needs:** Use model with highest mAP@0.5:0.95
3. **For Real-time Applications:** Use model with highest FPS
4. **For Edge Devices:** Consider model size and inference speed

