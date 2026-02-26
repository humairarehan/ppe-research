# Quick Prototype Guide

## Overview
Optimized workflow for rapid experimentation with object detection models.

## Key Optimizations
- **Dataset**: 10k images (vs 78k original)
- **Classes**: Binary or top 3-4 (vs 43 original)
- **Image Size**: 512x512 (vs 640x640)
- **Epochs**: 10 (vs 50+)
- **Time**: ~30-60 min per model (vs 30+ hours)

---

## 🚀 Quick Start (3 Steps)

### Step 1: Optimize Dataset
```powershell
cd d:\vizura-research\object_detection_comparison
python optimize_dataset.py
```

Choose:
- **Option 1**: Binary classification (PPE vs NO-PPE)
- **Option 2**: Top 4 classes
- **Option 3**: Top 3 classes

This creates `datasets/ppe_optimized/` with ~10k images.

### Step 2: Quick Training (Single Model)
```powershell
python quick_prototype_train.py
```

Options:
1. YOLOv8n (fastest)
2. YOLOv11n (latest)
3. YOLOv13n (experimental)
4. Train all models

Training time: **5-10 minutes per model** (with GPU)

### Step 3: Full Comparison (All Models)
```powershell
python quick_comparison.py
```

Trains all models and generates:
- Comparison table (CSV)
- Performance charts (PNG)
- Detailed report (Markdown)

Total time: **30-60 minutes** (vs 90+ hours with full dataset)

---

## 📊 What You Get

### Metrics Compared
- mAP@0.5 and mAP@0.5:0.95
- Precision and Recall
- Inference speed (FPS)
- Training time

### Output Files
```
outputs/quick_comparison/
├── COMPARISON_REPORT.md      # Human-readable report
├── comparison_results.csv    # Data table
├── comparison_results.json   # Raw data
├── comparison_chart.png      # Visualizations
└── yolov8n/                  # Model-specific results
    ├── weights/
    │   ├── best.pt          # Best model checkpoint
    │   └── last.pt          # Last epoch
    └── training_info.json   # Training metrics
```

---

## 💡 Typical Workflow

### Phase 1: Rapid Prototyping (1 hour)
1. Optimize dataset → 10k images
2. Train 3 models → Compare results
3. Identify best architecture

### Phase 2: Refinement (Optional - 2-4 hours)
1. Increase to 20 epochs
2. Try different image sizes (416, 512, 640)
3. Adjust batch size

### Phase 3: Production Training (1-2 days)
1. Use full dataset (78k images)
2. Train 50+ epochs
3. Full hyperparameter tuning

---

## 🎯 Decision Guide

### After Quick Comparison:

**If YOLOv8n wins:**
- ✅ Most mature and stable
- ✅ Best ecosystem support
- → Train with full dataset

**If YOLOv11n wins:**
- ✅ Latest features
- ✅ Better performance
- → Train with full dataset

**If YOLOv13n wins:**
- ⚠️ Still experimental
- ✅ Cutting edge
- → Test more before production

**If results are close:**
- Consider inference speed
- Consider model size
- Test on real deployment hardware

---

## 📈 Expected Results (Approximate)

With 10k images, 10 epochs:

| Model | mAP@0.5 | Training Time | Size |
|-------|---------|---------------|------|
| YOLOv8n | 45-55% | 5-8 min | 6 MB |
| YOLOv11n | 45-60% | 6-10 min | 6 MB |
| YOLOv13n | 40-50% | 8-12 min | 5 MB |

*With full dataset (78k, 50 epochs), expect 55-70% mAP@0.5*

---

## 🔧 Configuration Reference

### Dataset Optimization
```python
# Binary classification
mode = 'binary'  # PPE vs NO-PPE

# Top N classes
mode = 'top_n'
top_n_classes = 4  # Top 4 most common

# Dataset size
target_train_images = 7000   # ~70%
target_val_images = 2000     # ~20%
target_test_images = 1000    # ~10%
```

### Training Configuration
```python
epochs = 10          # Quick iteration
imgsz = 512         # Reduced size
batch = 16          # Adjust based on GPU
patience = 5        # Early stopping
save_period = 5     # Checkpoint every 5 epochs
```

---

## 🐛 Troubleshooting

### "Optimized dataset not found"
```powershell
python optimize_dataset.py
```

### "Out of memory" error
Reduce batch size in script:
```python
batch = 8  # or even 4
```

### "GPU not available"
Script auto-detects and uses CPU (slower but works)

### Multiprocessing error on Windows
Add at top of script:
```python
if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
```

---

## 📚 File Reference

| File | Purpose |
|------|---------|
| `optimize_dataset.py` | Create reduced dataset |
| `quick_prototype_train.py` | Train single model quickly |
| `quick_comparison.py` | Train and compare all models |
| `datasets/ppe_optimized/` | Optimized dataset output |
| `outputs/quick_comparison/` | Comparison results |
| `outputs/quick_prototype/` | Individual training runs |

---

## 🎓 Best Practices

1. **Always optimize dataset first** - Don't skip this step
2. **Start with binary classification** - Simplest, fastest
3. **Use GPU if available** - 5-10x faster
4. **Review metrics carefully** - Don't just pick highest mAP
5. **Consider deployment constraints** - Speed vs accuracy tradeoff
6. **Validate on test set** - Don't overtrain
7. **Save checkpoints** - Resume if interrupted

---

## 🚦 Next Steps After Quick Comparison

### Option A: Scale Up (Recommended Winner)
```powershell
python train_yolo_full.py --model yolov8n --epochs 50 --data datasets/ppe_dataset/data.yaml
```

### Option B: Refine Parameters
```powershell
python quick_comparison.py  # Try different configs
```

### Option C: Test on Custom Data
```powershell
python test_model.py --model outputs/quick_comparison/yolov8n/weights/best.pt --source your_images/
```

---

## 📞 Support

Issues? Check:
1. Python environment activated
2. GPU drivers updated
3. PyTorch with CUDA installed
4. Sufficient disk space (10+ GB)
5. Optimized dataset exists

---

**Happy Prototyping! 🚀**
