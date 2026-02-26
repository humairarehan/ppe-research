# 🚀 Complete SSH Guide: Run PPE Detection Training on RunPod

**Step-by-step guide to connect via SSH and run all model comparisons**

---

## 📋 Checklist Before Starting

- [ ] SSH key generated (`~/.ssh/runpod_key`)
- [ ] Public key added to RunPod account
- [ ] RunPod A100 40GB pod deployed
- [ ] Pod status is "Running" (not "Loading")
- [ ] SSH Terminal Access enabled on pod
- [ ] Your RunPod API key: `<YOUR_RUNPOD_API_KEY>`

---

## ✅ Step 1: Get Your Pod's SSH Connection Details

### From RunPod Dashboard:

1. Go to **https://www.runpod.io/console/pods**
2. Find your deployed pod (status should be **Running**)
3. Click **"Connect"** button
4. Copy the **SSH** command

**It will look like:**
```
ssh root@1.tcp.runpod.net -p 12345 -i ~/.ssh/runpod_key
```

---

## ✅ Step 2: Connect via SSH (Windows PowerShell)

### Option A: Direct SSH Connection

```powershell
# Replace with YOUR actual pod details from RunPod dashboard
ssh root@YOUR_POD_ADDRESS -p YOUR_POD_PORT -i ~/.ssh/runpod_key

# Example:
ssh root@1.tcp.runpod.net -p 12345 -i ~/.ssh/runpod_key
```

### Option B: Using SSH Config (Easier)

```powershell
# First, verify your SSH config exists:
Get-Content ~/.ssh/config

# Update it with your pod details:
$sshConfigPath = "$HOME\.ssh\config"

# Replace YOUR_POD_ADDRESS and YOUR_POD_PORT with your actual values:
@"
Host runpod
    HostName YOUR_POD_ADDRESS
    User root
    Port YOUR_POD_PORT
    IdentityFile ~/.ssh/runpod_key
    StrictHostKeyChecking no
    UserKnownHostsFile=/dev/null
"@ | Out-File -FilePath $sshConfigPath -Encoding UTF8 -Force

# Then simply connect:
ssh runpod
```

### Verify Connection:

```bash
# Once connected, you should see:
# root@YOUR_POD_ID:~#

# Verify GPU:
nvidia-smi
# Should show A100 with 40GB VRAM
```

---

## ✅ Step 3: Upload Training Scripts

### From Your Local Windows Machine (NEW PowerShell window):

```powershell
# Navigate to your project directory
cd d:\vizura-research\object_detection_comparison

# Upload all training scripts to RunPod
scp -r -P YOUR_POD_PORT -i ~/.ssh/runpod_key *.py *.sh root@YOUR_POD_ADDRESS:/workspace/ppe_detection/

# Example:
scp -r -P 12345 -i ~/.ssh/runpod_key *.py *.sh root@1.tcp.runpod.net:/workspace/ppe_detection/

# Verify upload:
scp -P 12345 -i ~/.ssh/runpod_key root@1.tcp.runpod.net:/workspace/ppe_detection/ls *.py

# Or via SSH:
ssh root@1.tcp.runpod.net -p 12345 -i ~/.ssh/runpod_key ls /workspace/ppe_detection/
```

---

## ✅ Step 4: Setup RunPod Environment (On Pod via SSH)

### Once Connected to Pod:

```bash
# Create workspace
mkdir -p /workspace/ppe_detection
cd /workspace/ppe_detection

# Run setup script
bash runpod_setup.sh

# Expected output: "Setup Complete! GPU: A100 (40GB)"
```

**Or manually install if needed:**

```bash
# Update system
apt-get update
apt-get install -y git wget curl htop tmux

# Install Python packages
pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -q ultralytics roboflow supervision opencv-python pandas matplotlib seaborn tensorboard

# Verify installations
python3 << 'EOF'
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
EOF
```

---

## ✅ Step 5: Download Dataset

### Option A: Direct Download from Roboflow

```bash
cd /workspace/ppe_detection

# Download dataset (automatic)
python3 runpod_download_dataset.py

# Select option 1 (Roboflow)
# Enter your Roboflow API key when prompted
```

### Option B: Upload Dataset from Local Machine

**From your Windows machine (NEW PowerShell window):**

```powershell
# Compress dataset
Compress-Archive -Path "d:\vizura-research\object_detection_comparison\datasets\ppe_dataset" -DestinationPath "ppe_dataset.zip" -Force

# Upload (takes 10-20 minutes)
scp -P YOUR_POD_PORT -i ~/.ssh/runpod_key ppe_dataset.zip root@YOUR_POD_ADDRESS:/workspace/ppe_detection/

# Example:
scp -P 12345 -i ~/.ssh/runpod_key ppe_dataset.zip root@1.tcp.runpod.net:/workspace/ppe_detection/
```

**Back on RunPod (via SSH):**

```bash
cd /workspace/ppe_detection

# Extract dataset
unzip -q ppe_dataset.zip

# Verify
ls -lh datasets/ppe_dataset/
ls datasets/ppe_dataset/data.yaml
```

---

## ✅ Step 6: Start Training (The Main Event!)

### Option A: Train All Models Automatically (Recommended)

```bash
cd /workspace/ppe_detection

# Start training all models
python3 train_all_models_a100.py

# Expected total time: 14-16 hours
# You can monitor in another SSH session
```

### Option B: Train Individual Models

```bash
# Train YOLOv8n
python3 train_single_model_a100.py --model yolov8n --epochs 50 --batch 64

# Train YOLOv11n
python3 train_single_model_a100.py --model yolo11n --epochs 50 --batch 64

# Train YOLOv13n
python3 train_single_model_a100.py --model yolov13n --epochs 50 --batch 64

# Train RT-DETR
python3 train_single_model_a100.py --model rtdetr-l --epochs 50 --batch 32

# Train Faster R-CNN (optional)
# python3 train_single_model_a100.py --model faster_rcnn --epochs 50
```

### Option C: Use tmux (Recommended - Survives SSH Disconnect)

```bash
# Create new tmux session
tmux new -s training

# Inside tmux, run training
python3 train_all_models_a100.py

# Detach with: Ctrl+B then D
# Reattach later with: tmux attach -t training
```

---

## ✅ Step 7: Monitor Training

### Open Another SSH Session (From new PowerShell window):

```powershell
ssh root@YOUR_POD_ADDRESS -p YOUR_POD_PORT -i ~/.ssh/runpod_key
```

### Monitor GPU Usage (In SSH Session):

```bash
# Real-time GPU monitoring
watch -n 1 nvidia-smi

# Check specific GPU
nvidia-smi -l 1

# Check processes
nvidia-smi | grep python
```

### Check Training Progress:

```bash
cd /workspace/ppe_detection

# Check current training (if in progress)
tail -f outputs/yolov8n/train/results.csv

# Or check all models
for model in yolov8n yolo11n yolov13n rtdetr; do
    echo "=== $model ==="
    if [ -f "outputs/$model/train/results.csv" ]; then
        tail -5 outputs/$model/train/results.csv
    else
        echo "Not started yet"
    fi
done
```

### Check Disk Usage:

```bash
# Overall disk usage
df -h

# Dataset size
du -sh datasets/ppe_dataset

# Outputs size
du -sh outputs/
```

### View Training Logs:

```bash
# YOLOv8n training log
cat outputs/yolov8n/train/train.log

# All recent files
ls -lh outputs/*/train/*.csv
```

---

## ✅ Step 8: TensorBoard Monitoring (Optional)

### Start TensorBoard on Pod:

```bash
cd /workspace/ppe_detection

# Start TensorBoard
tensorboard --logdir outputs/ --host 0.0.0.0 --port 6006

# It will show: TensorBoard started successfully
```

### Access from Your Local Machine:

RunPod provides a proxy URL. In your pod dashboard, look for the TensorBoard link, or:

```
https://YOUR_POD_ID-6006.proxy.runpod.net
```

---

## ✅ Step 9: Download Results

### After Training Completes:

**On RunPod (via SSH):**

```bash
cd /workspace/ppe_detection

# Compress all results
tar -czf training_results_$(date +%Y%m%d_%H%M%S).tar.gz outputs/ results/

# Check size
ls -lh training_results*.tar.gz

# List what's included
tar -tzf training_results*.tar.gz | head -20
```

**From Your Local Machine (NEW PowerShell window):**

```powershell
# Download results (takes 5-10 minutes)
scp -P YOUR_POD_PORT -i ~/.ssh/runpod_key root@YOUR_POD_ADDRESS:/workspace/ppe_detection/training_results*.tar.gz .

# Example:
scp -P 12345 -i ~/.ssh/runpod_key root@1.tcp.runpod.net:/workspace/ppe_detection/training_results*.tar.gz .

# Extract locally
tar -xzf training_results*.tar.gz

# Verify
ls -lh outputs/
```

---

## ✅ Step 10: Cleanup & Cost Management

### Stop Pod (Pause Billing):

**On RunPod Dashboard:**
1. Find your pod
2. Click **"Stop"** button
3. Pod is preserved, billing pauses
4. Data kept on volume storage (~$0.10/GB/month)

**Restart Later:**
1. Click **"Start"** button
2. Pod resumes with all data intact

### Terminate Pod (Delete Everything):

**On RunPod Dashboard:**
1. Click **"Terminate"** button
2. Pod deleted, volume storage deleted
3. Any unused credits refunded

---

## 🔧 Quick Command Reference

```bash
# SSH Connection
ssh root@YOUR_POD_ADDRESS -p YOUR_POD_PORT -i ~/.ssh/runpod_key

# Setup
bash runpod_setup.sh

# Download dataset
python3 runpod_download_dataset.py

# Train all models
python3 train_all_models_a100.py

# Train single model
python3 train_single_model_a100.py --model yolov8n --epochs 50

# Monitor GPU
watch -n 1 nvidia-smi

# Check training progress
tail -f outputs/yolov8n/train/results.csv

# Compress results
tar -czf results.tar.gz outputs/ results/

# Get disk usage
df -h

# Kill training (if needed)
pkill -f "python.*train"

# Restart training from checkpoint
python3 train_single_model_a100.py --model yolov8n --resume
```

---

## 📊 Expected Timeline

| Task | Duration | Notes |
|------|----------|-------|
| SSH Connection | 1 min | Immediate |
| Setup Environment | 3-5 min | One-time |
| Upload Scripts | 2 min | Fast |
| Download Dataset | 10-20 min | Depends on connection |
| YOLOv8n Training | 2-3 hours | Unattended |
| YOLOv11n Training | 2-3 hours | Unattended |
| YOLOv13n Training | 2-3 hours | Unattended |
| RT-DETR Training | 3-4 hours | Unattended |
| Results Download | 5-10 min | Fast on A100 |
| **TOTAL** | **14-16 hours** | Mostly unattended |

---

## 🐛 Troubleshooting

### SSH Connection Issues

```bash
# Connection refused
# → Wait 2-3 minutes after pod deployment
# → Check pod status is "Running"

# Permission denied
# → Verify correct SSH key: ~/.ssh/runpod_key
# → Check key is added to RunPod account
# → Try with verbose: ssh -vvv root@...

# Host key verification failed
ssh -o StrictHostKeyChecking=no root@YOUR_POD_ADDRESS -p YOUR_POD_PORT -i ~/.ssh/runpod_key
```

### Training Issues

```bash
# Training too slow
# → Check nvidia-smi (GPU should be at 100% utilization)
# → Reduce batch size if OOM

# Out of memory
# → Reduce batch size: --batch 32 (from 64)

# Dataset not found
cd /workspace/ppe_detection
ls datasets/ppe_dataset/data.yaml
# If not found, re-run download script
```

### File Transfer Issues

```bash
# SCP very slow
# → Normal on network transfers
# → If extremely slow, check network with: ping google.com

# SCP permission denied
# → May need to create directory first
# → Or use: scp -P ... file root@..:/path/to/file

# SSH session disconnected
# → Use tmux to keep processes running
# → Or leave session open while training
```

---

## 💡 Pro Tips

1. **Use tmux/screen** for long-running training:
   ```bash
   tmux new -s training
   python3 train_all_models_a100.py
   # Detach: Ctrl+B, D
   # Reattach: tmux attach -t training
   ```

2. **Keep monitoring session open:**
   ```bash
   # Terminal 1: Training
   python3 train_all_models_a100.py
   
   # Terminal 2: Monitoring
   watch -n 1 nvidia-smi
   ```

3. **Check progress hourly:**
   ```bash
   # Quick status check
   tail outputs/*/train/results.csv | head -20
   ```

4. **Download checkpoints during training** (don't wait for completion):
   ```bash
   # On local machine, mid-training:
   scp -r -P 12345 -i ~/.ssh/runpod_key root@1.tcp.runpod.net:/workspace/ppe_detection/outputs/yolov8n/train/weights/last.pt .
   ```

5. **Keep SSH connection alive:**
   ```bash
   # Add to ~/.ssh/config:
   ServerAliveInterval 60
   ServerAliveCountMax 10
   ```

---

## ✅ Full Workflow (Copy-Paste Ready)

```bash
# 1. Connect via SSH (from Windows PowerShell)
ssh root@YOUR_POD_ADDRESS -p YOUR_POD_PORT -i ~/.ssh/runpod_key

# 2. Setup (on Pod)
cd /workspace/ppe_detection
bash runpod_setup.sh

# 3. Download Dataset
python3 runpod_download_dataset.py
# Select option 1 and enter Roboflow API key

# 4. Verify Dataset
ls -lh datasets/ppe_dataset/
ls datasets/ppe_dataset/data.yaml

# 5. Start Training (in tmux for persistence)
tmux new -s training
python3 train_all_models_a100.py

# 6. Detach tmux (Ctrl+B, D)

# 7. Open new SSH session to monitor
ssh root@YOUR_POD_ADDRESS -p YOUR_POD_PORT -i ~/.ssh/runpod_key
watch -n 1 nvidia-smi

# 8. After training completes, compress results
tar -czf training_results.tar.gz outputs/ results/

# 9. Download results (from local Windows machine)
scp -P YOUR_POD_PORT -i ~/.ssh/runpod_key root@YOUR_POD_ADDRESS:/workspace/ppe_detection/training_results.tar.gz .

# 10. Stop pod to save costs
# (Go to RunPod dashboard and click Stop)
```

---

## 📞 Need Help?

**Check pod status:**
```bash
# On pod
nvidia-smi
ps aux | grep python
df -h
```

**Check RunPod docs:**
https://docs.runpod.io/pod-types/on-demand/connect-to-pod

---

**Ready to run? Let's do it!** 🚀
