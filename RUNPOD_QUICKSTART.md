# 🚀 Quick Start: RunPod A100 Setup

**Get training in 15 minutes!**

---

## Step-by-Step Quick Start

### 1️⃣ Create RunPod Account (5 minutes)
```
1. Go to https://www.runpod.io/
2. Sign up with email/GitHub/Google
3. Add $30-50 credits (Billing → Add Credits)
```

### 2️⃣ Deploy A100 Pod (2 minutes)
```
1. Click "Deploy" → "GPU Pods"
2. Filter: Select "A100 40GB" or "A100 80GB"
3. Template: Choose "RunPod PyTorch" 
4. Storage: 50GB container + 200GB volume
5. Enable: SSH Terminal Access + HTTP Ports
6. Click "Deploy On-Demand"
7. Wait 1-3 minutes for deployment
```

### 3️⃣ Connect to Pod (1 minute)
**Option A: Web Terminal (easiest)**
```
1. Click "Connect" button on your pod
2. Select "Start Web Terminal"
```

**Option B: SSH**
```powershell
# RunPod shows SSH command:
ssh root@X.tcp.runpod.net -p XXXXX
```

### 4️⃣ Run Setup Script (3 minutes)
```bash
# Create workspace
mkdir -p /workspace/ppe_detection
cd /workspace/ppe_detection

# Download setup files
wget https://raw.githubusercontent.com/YOUR_REPO/main/runpod_setup.sh
bash runpod_setup.sh

# Or manually paste the setup script
```

### 5️⃣ Download Dataset (10-20 minutes)
```bash
# Option 1: From Roboflow (need API key)
python3 runpod_download_dataset.py

# Option 2: Upload from local machine
# (From your Windows PC)
# Compress first:
Compress-Archive -Path "d:\vizura-research\object_detection_comparison\datasets\ppe_dataset" -DestinationPath "ppe_dataset.zip"

# Upload:
scp -P XXXXX ppe_dataset.zip root@X.tcp.runpod.net:/workspace/ppe_detection/

# Extract on RunPod:
unzip ppe_dataset.zip -d datasets/
```

### 6️⃣ Start Training (12-16 hours)
```bash
# Train all models (automatic)
python3 train_all_models_a100.py

# Or train individual models:
python3 -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.train(data='datasets/ppe_dataset/data.yaml', epochs=50, batch=64, imgsz=640, device=0)
"
```

### 7️⃣ Monitor Training
```bash
# Watch GPU usage
watch -n 1 nvidia-smi

# Check training progress
tail -f outputs/yolov8n/train/results.csv

# View TensorBoard (optional)
tensorboard --logdir outputs/ --host 0.0.0.0 --port 6006
# Access: https://YOUR_POD_ID-6006.proxy.runpod.net
```

### 8️⃣ Download Results
```bash
# After training completes, compress results
tar -czf training_results.tar.gz outputs/ results/

# Download to your PC (from Windows):
scp -P XXXXX root@X.tcp.runpod.net:/workspace/ppe_detection/training_results.tar.gz .
```

### 9️⃣ Stop Pod (Save Money!)
```
1. Download all results first!
2. In RunPod dashboard, click "Stop" button
3. Or "Terminate" if completely done (deletes everything)
```

---

## 📁 Files You Need

Copy these files to your RunPod instance:

```bash
# Upload training scripts
scp -P XXXXX -r *.py root@X.tcp.runpod.net:/workspace/ppe_detection/
```

Required files:
- ✅ `runpod_setup.sh` - Automated setup
- ✅ `runpod_download_dataset.py` - Dataset downloader  
- ✅ `train_all_models_a100.py` - Train all models
- ✅ `RUNPOD_SETUP_GUIDE.md` - Full documentation

---

## 💰 Cost Estimate

| Item | Cost |
|------|------|
| Setup + Data Transfer | $1-2 |
| Training (12-16 hours @ $1.39/h) | $17-22 |
| Monitoring + Download | $1-2 |
| **Total** | **$20-26** |

---

## ⏱️ Timeline

| Task | Duration |
|------|----------|
| Setup RunPod account | 5 min |
| Deploy pod | 2 min |
| Environment setup | 3 min |
| Dataset download | 10-20 min |
| **YOLOv8n training** | 2-3 hours |
| **YOLOv11n training** | 2-3 hours |
| **YOLOv13n training** | 2-3 hours |
| **RT-DETR training** | 3-4 hours |
| Results download | 10 min |
| **Total** | **~13-17 hours** |

*Most time is unattended training - you can walk away*

---

## 🔥 Pro Tips

1. **Start with one model first** to test everything works:
   ```bash
   python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt').train(data='datasets/ppe_dataset/data.yaml', epochs=5, batch=64)"
   ```

2. **Use `tmux` or `screen`** to keep training running if SSH disconnects:
   ```bash
   tmux new -s training
   python3 train_all_models_a100.py
   # Press Ctrl+B then D to detach
   # Reconnect with: tmux attach -t training
   ```

3. **Monitor costs** in RunPod dashboard → Billing

4. **Save checkpoints** - training auto-saves every 10 epochs

5. **Stop pod immediately** when not training (only pay for storage)

---

## 🐛 Common Issues

**GPU not detected:**
```bash
nvidia-smi  # Should show A100
# If not, try different pod or contact RunPod support
```

**Out of memory:**
```python
# Reduce batch size in training script
batch=32  # Instead of 64
```

**Dataset not found:**
```bash
# Check path
ls -la datasets/ppe_dataset/data.yaml
# Update path in training script if needed
```

**SSH connection refused:**
```bash
# Wait 2-3 minutes after pod deployment
# Check pod status is "Running" in dashboard
```

---

## 📞 Support

- **RunPod Discord:** https://discord.gg/runpod
- **RunPod Docs:** https://docs.runpod.io/
- **Your training logs:** Check `outputs/*/train/` folders

---

## ✅ Checklist

- [ ] RunPod account created + credits added
- [ ] A100 pod deployed and running
- [ ] Setup script completed successfully
- [ ] Dataset downloaded (78K images)
- [ ] Training started
- [ ] Monitoring GPU usage
- [ ] Results will download when complete
- [ ] Pod stopped/terminated when done

---

**Ready? Let's go! 🚀**

Start here: https://www.runpod.io/
