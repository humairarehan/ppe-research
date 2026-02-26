# SSH Commands Quick Reference

**Copy-paste commands for RunPod training via SSH**

---

## 🔐 SSH Connection

```powershell
# From Windows PowerShell - Replace YOUR values from RunPod dashboard

# Direct SSH
ssh root@YOUR_POD_ADDRESS -p YOUR_POD_PORT -i ~/.ssh/runpod_key

# Example (use your actual values):
ssh root@1.tcp.runpod.net -p 12345 -i ~/.ssh/runpod_key
```

---

## 📤 Upload Files

```powershell
# From Windows PowerShell - Upload all scripts

cd d:\vizura-research\object_detection_comparison

scp -r -P YOUR_POD_PORT -i ~/.ssh/runpod_key *.py *.sh root@YOUR_POD_ADDRESS:/workspace/ppe_detection/

# Example:
scp -r -P 12345 -i ~/.ssh/runpod_key *.py *.sh root@1.tcp.runpod.net:/workspace/ppe_detection/
```

---

## 🏗️ Setup Environment (On Pod)

```bash
# Create workspace
mkdir -p /workspace/ppe_detection
cd /workspace/ppe_detection

# Run setup
bash runpod_setup.sh
```

---

## 📥 Download Dataset (On Pod)

```bash
# Option 1: Roboflow (automatic)
python3 runpod_download_dataset.py
# Select option 1 and enter API key

# Option 2: Upload manually from local
# (Use SCP from Windows PowerShell)
scp -P YOUR_POD_PORT -i ~/.ssh/runpod_key ppe_dataset.zip root@YOUR_POD_ADDRESS:/workspace/ppe_detection/

# Then extract on pod
unzip -q ppe_dataset.zip
```

---

## 🚀 Start Training (On Pod)

```bash
cd /workspace/ppe_detection

# Option A: Train all models (recommended)
python3 train_all_models_a100.py

# Option B: Individual models
python3 train_single_model_a100.py --model yolov8n --epochs 50 --batch 64
python3 train_single_model_a100.py --model yolo11n --epochs 50 --batch 64
python3 train_single_model_a100.py --model yolov13n --epochs 50 --batch 64
python3 train_single_model_a100.py --model rtdetr-l --epochs 50 --batch 32

# Option C: Using tmux (keeps running if SSH disconnects)
tmux new -s training
python3 train_all_models_a100.py
# Press Ctrl+B then D to detach
# Reconnect with: tmux attach -t training
```

---

## 📊 Monitor Training (On Pod - Separate SSH Session)

```bash
# Real-time GPU monitoring
watch -n 1 nvidia-smi

# Check one model's progress
tail -f outputs/yolov8n/train/results.csv

# Check all models
for model in yolov8n yolo11n yolov13n rtdetr; do
    echo "=== $model ===" 
    tail -1 outputs/$model/train/results.csv 2>/dev/null || echo "Not started"
done

# Check disk usage
du -sh outputs/
df -h

# See running processes
ps aux | grep python
```

---

## 📥 Download Results (On Pod)

```bash
cd /workspace/ppe_detection

# Compress results
tar -czf results_final.tar.gz outputs/ results/

# Check size
ls -lh results_final.tar.gz
```

---

## 📥 Download to Local Machine (From Windows PowerShell)

```powershell
# From Windows machine - Download results

scp -P YOUR_POD_PORT -i ~/.ssh/runpod_key root@YOUR_POD_ADDRESS:/workspace/ppe_detection/results_final.tar.gz .

# Example:
scp -P 12345 -i ~/.ssh/runpod_key root@1.tcp.runpod.net:/workspace/ppe_detection/results_final.tar.gz .

# Extract locally
tar -xzf results_final.tar.gz
```

---

## 🛑 Stop/Cleanup (On RunPod Dashboard)

```
1. Go to: https://www.runpod.io/console/pods
2. Find your pod
3. Click "Stop" to pause (data preserved)
   OR
   Click "Terminate" to delete everything
```

---

## 🎯 Complete Workflow (Step-by-Step)

### Step 1: Connect
```powershell
# Windows PowerShell
ssh root@YOUR_POD_ADDRESS -p YOUR_POD_PORT -i ~/.ssh/runpod_key
```

### Step 2: Setup
```bash
# On Pod
mkdir -p /workspace/ppe_detection
cd /workspace/ppe_detection
bash runpod_setup.sh
```

### Step 3: Get Dataset
```bash
# On Pod
python3 runpod_download_dataset.py
# Or upload from local
```

### Step 4: Train
```bash
# On Pod (with tmux for persistence)
tmux new -s training
python3 train_all_models_a100.py
# Ctrl+B, D to detach
```

### Step 5: Monitor (New SSH session)
```bash
ssh root@YOUR_POD_ADDRESS -p YOUR_POD_PORT -i ~/.ssh/runpod_key
watch -n 1 nvidia-smi
```

### Step 6: Download Results
```bash
# On Pod (after training)
tar -czf results.tar.gz outputs/ results/

# On Windows
scp -P YOUR_POD_PORT -i ~/.ssh/runpod_key root@YOUR_POD_ADDRESS:/workspace/ppe_detection/results.tar.gz .
```

---

## 📝 Replace These in Your Commands

```
YOUR_POD_ADDRESS    → Copy from RunPod dashboard SSH command
YOUR_POD_PORT       → Copy from RunPod dashboard SSH command
YOUR_ROBOFLOW_KEY   → Your Roboflow API key (optional)

Example values:
YOUR_POD_ADDRESS  = 1.tcp.runpod.net
YOUR_POD_PORT     = 12345
```

---

## ✅ Status Checks

```bash
# GPU status
nvidia-smi

# Python version
python3 --version

# PyTorch check
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Dataset check
ls -lh datasets/ppe_dataset/

# Current directory
pwd

# Disk usage
df -h

# Memory usage
free -h
```

---

**Use this as a quick reference while working!** 🚀
