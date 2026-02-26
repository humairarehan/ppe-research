# 🚀 RunPod A100 Setup Guide

**Complete guide to set up and train your PPE detection models on RunPod A100 GPU**

---

## 📋 Table of Contents
1. [Prerequisites](#prerequisites)
2. [RunPod Account Setup](#runpod-account-setup)
3. [Deploy A100 Pod](#deploy-a100-pod)
4. [Environment Setup](#environment-setup)
5. [Data Transfer](#data-transfer)
6. [Training Execution](#training-execution)
7. [Results Download](#results-download)
8. [Cost Management](#cost-management)

---

## 1. Prerequisites

### ✅ What You Need:
- [ ] Credit card for RunPod account
- [ ] Your dataset ready (78,484 images, ~15-20GB)
- [ ] Training scripts (provided in this repo)
- [ ] SSH client (Windows: use PowerShell, WSL, or PuTTY)

### 💰 Budget Estimate:
- **A100 40GB:** ~$1.09-$1.39/hour
- **A100 80GB:** ~$1.89-$2.50/hour
- **Total project cost:** $20-35 (12-15 hours of training)

---

## 2. RunPod Account Setup

### Step 1: Create Account
1. Go to **https://www.runpod.io/**
2. Click **"Sign Up"** (top right)
3. Sign up with:
   - Email + Password, OR
   - GitHub account, OR
   - Google account
4. Verify your email

### Step 2: Add Credits
1. Click your **profile icon** (top right)
2. Select **"Billing"**
3. Click **"Add Credits"**
4. Add **$30-50** (recommended for initial training runs)
5. Payment methods: Credit card, PayPal, or crypto

### Step 3: (Optional) Set Up SSH Key
1. Generate SSH key on your local machine:
   ```powershell
   # On Windows PowerShell
   ssh-keygen -t ed25519 -C "your_email@example.com"
   # Press Enter for default location
   # Set a passphrase (optional)
   ```

2. Copy your public key:
   ```powershell
   Get-Content $HOME\.ssh\id_ed25519.pub | Set-Clipboard
   ```

3. In RunPod:
   - Go to **Settings** → **SSH Keys**
   - Click **"Add SSH Key"**
   - Paste your public key
   - Name it (e.g., "My Laptop")

---

## 3. Deploy A100 Pod

### Step 1: Choose GPU Template

1. Click **"Deploy"** in top navigation
2. Select **"GPU Pods"** (not Serverless)
3. Filter by GPU type:
   - **Recommended:** A100 40GB (sufficient for your models)
   - **Alternative:** A100 80GB (if you plan to train larger models later)

### Step 2: Select Pod Configuration

**Recommended Configuration:**
- **GPU:** A100 40GB or 80GB
- **vCPU:** 8-16 cores (usually bundled)
- **RAM:** 32-64GB (usually bundled)
- **Disk:** 100GB container disk + 200GB volume storage
- **Region:** Choose closest to you (or cheapest if price matters)

### Step 3: Choose Template

**Option A: PyTorch Template (Recommended)**
- Search for: **"RunPod Pytorch"** or **"PyTorch 2.x"**
- This includes: Python, PyTorch, CUDA pre-installed

**Option B: Jupyter Template**
- Search for: **"RunPod Jupyter"**
- Includes Jupyter for interactive work

**Option C: Start from scratch**
- Use **"Ubuntu 22.04 + CUDA"** base template

### Step 4: Configure Pod

1. **Container Disk:** 50GB (minimum)
2. **Volume Disk:** 200GB (for dataset + models)
3. **Expose HTTP Ports:** Enable (for Jupyter/TensorBoard)
4. **SSH Terminal Access:** Enable
5. **Pod Name:** "ppe-detection-training"

### Step 5: Deploy!

1. Review cost: Should show **$ per hour**
2. Click **"Deploy On-Demand"** 
   - **On-Demand:** Pay per hour, can stop anytime (recommended)
   - **Spot:** Cheaper but can be interrupted
3. Wait 1-3 minutes for deployment

---

## 4. Environment Setup

### Step 1: Connect to Pod

**Via SSH:**
```powershell
# RunPod will show SSH command like:
ssh root@X.tcp.runpod.net -p XXXXX -i ~/.ssh/id_ed25519
```

**Via Web Terminal:**
- Click **"Connect"** button on your pod
- Select **"Start Web Terminal"**

### Step 2: Verify GPU

```bash
# Check GPU is available
nvidia-smi

# Should show:
# - A100 40GB or 80GB
# - CUDA Version
# - 0% GPU utilization (ready to use)
```

### Step 3: Run Automated Setup

**I've created an automated setup script. Upload it and run:**

```bash
# Create workspace
mkdir -p /workspace/ppe_detection
cd /workspace/ppe_detection

# Download setup script (we'll create this)
# For now, paste the setup script manually
```

**Or manually install:**

```bash
# Update system
apt-get update
apt-get install -y git wget unzip

# Install Python packages
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics
pip install roboflow
pip install supervision
pip install opencv-python
pip install pandas matplotlib seaborn
pip install tensorboard

# Verify installations
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
python -c "import ultralytics; print(f'Ultralytics: {ultralytics.__version__}')"

# Optional: Install Detectron2 for Faster R-CNN
pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu121/torch2.1/index.html
```

---

## 5. Data Transfer

### Option A: Direct Download from Roboflow (Fastest)

```bash
# Your dataset is on Roboflow
cd /workspace/ppe_detection

# Create download script
cat > download_dataset.py << 'EOF'
from roboflow import Roboflow

# Initialize Roboflow
rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")
project = rf.workspace("flowstate-gncph").project("reached-ppe-data-set-dnmor")
dataset = project.version(1).download("yolov8")

print("Dataset downloaded successfully!")
EOF

# Run download
python download_dataset.py
```

### Option B: Upload from Local (If you have it locally)

**From your Windows machine:**

```powershell
# Compress dataset first
Compress-Archive -Path "d:\vizura-research\object_detection_comparison\datasets\ppe_dataset" -DestinationPath "ppe_dataset.zip"

# Upload via SCP
scp -P XXXXX -i ~/.ssh/id_ed25519 ppe_dataset.zip root@X.tcp.runpod.net:/workspace/ppe_detection/

# Then on RunPod, extract:
# unzip ppe_dataset.zip
```

### Option C: Use Cloud Storage (Recommended for large datasets)

**Via Google Drive:**
```bash
# Install gdown
pip install gdown

# Upload to Google Drive first, then:
gdown https://drive.google.com/uc?id=YOUR_FILE_ID
unzip ppe_dataset.zip
```

---

## 6. Training Execution

### Upload Training Scripts

**Copy your training scripts to RunPod:**

```powershell
# From your local machine
scp -P XXXXX -i ~/.ssh/id_ed25519 -r d:\vizura-research\object_detection_comparison\*.py root@X.tcp.runpod.net:/workspace/ppe_detection/
```

### Run Optimized Training (A100)

I've created optimized training scripts for A100. Use the ones provided in this repo:

```bash
cd /workspace/ppe_detection

# Train YOLOv8n (2-3 hours)
python train_yolo_a100.py --model yolov8n --epochs 50 --batch 64

# Train YOLOv11n (2-3 hours)
python train_yolo_a100.py --model yolo11n --epochs 50 --batch 64

# Train YOLOv13n (2-3 hours)
python train_yolo_a100.py --model yolov13n --epochs 50 --batch 64

# Train RT-DETR (3-4 hours)
python train_rtdetr_a100.py --model rtdetr-l --epochs 50 --batch 32

# Train Faster R-CNN (2-3 hours)
python train_faster_rcnn_a100.py --iterations 10000 --batch 16
```

### Monitor Training

**Option 1: Watch terminal output**
```bash
# Training progress shows in real-time
```

**Option 2: TensorBoard**
```bash
# Start TensorBoard
tensorboard --logdir outputs/ --host 0.0.0.0 --port 6006

# Access via: https://YOUR_POD_ID-6006.proxy.runpod.net
```

**Option 3: Check logs**
```bash
# View training logs
tail -f outputs/yolov8n/train/results.csv
```

---

## 7. Results Download

### After Training Completes

```bash
# Compress results
cd /workspace/ppe_detection
tar -czf training_results.tar.gz outputs/ results/

# Check size
ls -lh training_results.tar.gz
```

**Download to local machine:**

```powershell
# From your Windows machine
scp -P XXXXX -i ~/.ssh/id_ed25519 root@X.tcp.runpod.net:/workspace/ppe_detection/training_results.tar.gz .

# Extract
tar -xzf training_results.tar.gz
```

---

## 8. Cost Management

### 💰 Monitor Costs

1. **Check current balance:**
   - RunPod Dashboard → Billing
   - Shows remaining credits

2. **Estimate usage:**
   - Hourly rate × hours running
   - Example: $1.39/h × 15h = $20.85

### 🛑 Stop Pod When Not Training

**IMPORTANT:** Stop your pod when not using it!

```bash
# Before stopping, save your work:
# - Training should auto-save checkpoints
# - Download results if training is complete
```

**From RunPod Dashboard:**
1. Click **"Stop"** button on your pod
2. Pod data is preserved on volume storage
3. You only pay for storage ($0.10-0.20/GB/month)

**To Resume Later:**
1. Click **"Start"** button
2. Your data and environment are preserved
3. Billing resumes at hourly rate

### 🗑️ Terminate Pod When Done

**When training is 100% complete:**
1. Download all results
2. Click **"Terminate"** button
3. Volume storage is deleted
4. Credits are refunded for any unused time

---

## 📊 Expected Training Timeline

### On A100 40GB:

| Model | Epochs | Batch Size | Training Time | Cost @ $1.39/h |
|-------|--------|------------|---------------|----------------|
| YOLOv8n | 50 | 64 | 2-3 hours | $2.78-$4.17 |
| YOLOv11n | 50 | 64 | 2-3 hours | $2.78-$4.17 |
| YOLOv13n | 50 | 64 | 2-3 hours | $2.78-$4.17 |
| RT-DETR-l | 50 | 32 | 3-4 hours | $4.17-$5.56 |
| Faster R-CNN | 10k iter | 16 | 2-3 hours | $2.78-$4.17 |
| **TOTAL** | - | - | **12-16 hours** | **$16.67-$22.24** |

**Add 2-3 hours for setup, data transfer, results download:**
- **Grand Total: 15-20 hours**
- **Total Cost: $20-30**

---

## 🐛 Troubleshooting

### Issue: SSH Connection Refused
```bash
# Solution: Wait 2-3 minutes after pod deployment
# Check pod status is "Running"
```

### Issue: CUDA Out of Memory
```bash
# Solution: Reduce batch size in training script
# A100 40GB should handle:
#   - YOLO: batch=64
#   - RT-DETR: batch=32
#   - Faster R-CNN: batch=16
```

### Issue: Dataset Download Fails
```bash
# Solution: Use direct upload via SCP
# Or use wget/curl if dataset has direct URL
```

### Issue: Training Stops Unexpectedly
```bash
# Solution: Check logs
cat outputs/*/train/train.log

# Resume from checkpoint
python train_yolo_a100.py --model yolov8n --resume
```

---

## 📝 Quick Commands Cheat Sheet

```bash
# Check GPU
nvidia-smi

# Monitor GPU usage in real-time
watch -n 1 nvidia-smi

# Check disk space
df -h

# Monitor training progress
tail -f outputs/yolov8n/train/results.csv

# Kill training (if needed)
pkill -f python

# Check running processes
ps aux | grep python

# Compress results
tar -czf results.tar.gz outputs/ results/

# Download results (from local machine)
scp -P XXXXX -i ~/.ssh/id_ed25519 root@X.tcp.runpod.net:/workspace/ppe_detection/results.tar.gz .
```

---

## 🎯 Next Steps

1. ✅ **Create RunPod account** → Add $30-50 credits
2. ✅ **Deploy A100 pod** → Choose PyTorch template
3. ✅ **Run setup script** → Install dependencies
4. ✅ **Transfer dataset** → Download from Roboflow or upload
5. ✅ **Upload training scripts** → Use optimized A100 versions
6. ✅ **Start training** → Run all models (12-16 hours)
7. ✅ **Download results** → Compress and transfer back
8. ✅ **Stop/Terminate pod** → Save costs

---

## 📞 Support

- **RunPod Discord:** https://discord.gg/runpod
- **RunPod Docs:** https://docs.runpod.io/
- **This Project:** See training scripts in this repo

---

**Ready to start? Follow the automated setup scripts in the next files!**
