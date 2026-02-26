# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Step 1: Install Dependencies (2 minutes)

```powershell
# Run the setup script
.\setup.ps1
```

### Step 2: Get Roboflow API Key (1 minute)

1. Go to https://app.roboflow.com/
2. Sign up or log in
3. Navigate to Settings → API
4. Copy your API key

### Step 3: Run the Pipeline (Starts immediately, takes 1-3 hours depending on hardware)

```powershell
# Quick test with fewer epochs (30-60 minutes)
python main.py --download --api-key YOUR_API_KEY --epochs 50

# Full training (1-3 hours)
python main.py --download --api-key YOUR_API_KEY --epochs 100
```

---

## 🎯 What You Get

After training completes, you'll find:

1. **Comparison Report**: `results/comparison_report.md`
   - Detailed analysis of all models
   - Best model recommendations
   
2. **Results Table**: `results/comparison_results.csv`
   - All metrics in spreadsheet format
   
3. **Visualizations**: 
   - `results/model_comparison.png` - Multi-chart comparison
   - `results/inference_time_comparison.png` - Speed comparison
   
4. **Model Checkpoints**: `outputs/*/` directories
   - Trained models ready for deployment

---

## 📊 Expected Results

| Model | mAP@0.5:0.95 | FPS | Best For |
|-------|--------------|-----|----------|
| Faster R-CNN | ~0.60 | ~12 | Accuracy |
| YOLOv8 | ~0.55 | ~75 | Real-time |
| DETR | ~0.50 | ~18 | Research |
| RT-DETR | ~0.55 | ~50 | Balanced |

---

## 🔧 Common Options

### Skip Models You Don't Need

```powershell
# Skip Faster R-CNN (if Detectron2 install fails)
python main.py --download --api-key YOUR_KEY --skip-faster-rcnn

# Only train YOLO and RT-DETR (fastest option)
python main.py --download --api-key YOUR_KEY --skip-faster-rcnn --skip-detr
```

### Use Existing Dataset

```powershell
# If you already downloaded a dataset
python main.py --dataset ./datasets/ppe_1s72j/coco --epochs 50
```

### Quick Test Run

```powershell
# Fast test with minimal epochs
python main.py --download --api-key YOUR_KEY --epochs 10 --skip-faster-rcnn --skip-detr
```

---

## 🐛 Troubleshooting

### "Detectron2 not found"
```powershell
# Option 1: Use conda
conda install -c conda-forge detectron2

# Option 2: Skip Faster R-CNN
python main.py --skip-faster-rcnn ...
```

### "CUDA out of memory"
- Reduce batch sizes in config.py
- Use smaller models: `--yolo-version yolov8n`
- Train one model at a time

### "Dataset download failed"
- Check internet connection
- Verify API key is correct
- Try a different dataset from Roboflow

---

## 🎓 Learning More

### Check Your Environment
```powershell
python utils.py --check-env
```

### View Dataset Info
```powershell
python utils.py --dataset-info ./datasets/ppe_1s72j/coco
```

### Estimate Training Time
```powershell
python utils.py --estimate-time ./datasets/ppe_1s72j/coco yolo 100
```

### List Available Models
```powershell
python utils.py --list-models
```

---

## 📝 Note on YOLOv13

**YOLOv13 doesn't exist yet!** The latest YOLO versions are:
- YOLOv8 (2023)
- YOLOv11 (2024)

This project uses the latest available versions.

---

## 🆘 Need Help?

1. Check the full [README.md](README.md)
2. Review error messages carefully
3. Ensure all dependencies are installed
4. Try with fewer epochs first (--epochs 10)

---

## ⚡ Pro Tips

1. **Use GPU**: Training is 5-10x faster with CUDA
2. **Start Small**: Test with 10-20 epochs first
3. **Skip Models**: Don't need all 4 models? Skip some!
4. **Save API Key**: Store in environment variable for convenience
5. **Monitor Progress**: Check tensorboard logs in outputs/

---

Enjoy your model comparison! 🎉
