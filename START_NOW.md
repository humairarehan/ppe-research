# 🚀 START NOW: Deploy & Train PPE Models

**Complete step-by-step to get training in 30 minutes**

---

## ✅ STEP 1: Deploy A100 Pod on RunPod (5 minutes)

### Go to RunPod:
1. Open: **https://www.runpod.io/console/pods**
2. Login with your account (email/GitHub/Google)
3. Click **"Deploy"** button (top right)

### Select GPU:
4. Click **"GPU Pods"**
5. Filter: Search for **"A100 40GB"**
6. Choose any A100 40GB option (pick cheapest location)
7. Click **"Select"** or **"Deploy On-Demand"**

### Configure Pod:
8. **Template:** Select **"RunPod PyTorch"** (or similar with CUDA)
9. **Container Disk:** 50GB ✅
10. **Volume Disk:** 100GB ✅
11. **Enable:** Check ✅ **"SSH Terminal Access"**
12. **Enable:** Check ✅ **"Expose HTTP Ports"**
13. Click **"Deploy On-Demand"**
14. Wait 1-3 minutes for pod to start (status: "Running")

### ✅ Pod is Deployed! 

---

## ✅ STEP 2: Get Your SSH Connection (2 minutes)

Once pod says **"Running"**:

1. Click **"Connect"** button on your pod
2. Click **"SSH"** tab
3. Copy the SSH command (looks like):
   ```
   ssh root@1.tcp.runpod.net -p 12345 -i ~/.ssh/runpod_key
   ```
4. Save this somewhere (you'll need it)

---

## ✅ STEP 3: Open PowerShell & Connect (2 minutes)

### Open PowerShell on your computer:
```powershell
# Paste your SSH command from Step 2
# Example:
ssh root@1.tcp.runpod.net -p 12345 -i ~/.ssh/runpod_key

# Press Enter
# If prompted about authenticity, type: yes
```

### ✅ You're now connected to the pod!

**You should see:**
```
root@pod-xxxxxx:~#
```

---

## ✅ STEP 4: Create Workspace (1 minute)

```bash
# Copy and paste this entire block:

mkdir -p /workspace/ppe_detection
cd /workspace/ppe_detection
echo "Workspace created!"
```

---

## ✅ STEP 5: Download & Setup (10 minutes)

### Download setup files from your computer:

**Open a NEW PowerShell window** (keep the SSH session open):

```powershell
# Navigate to your project
cd d:\vizura-research\object_detection_comparison

# Get your SSH details from pod (example: 1.tcp.runpod.net, port 12345)
# Replace YOUR_ADDRESS and YOUR_PORT below

$POD_ADDRESS = "1.tcp.runpod.net"
$POD_PORT = "12345"

# Upload all training scripts
scp -r -P $POD_PORT -i ~/.ssh/runpod_key *.py *.sh root@${POD_ADDRESS}:/workspace/ppe_detection/

# Verify upload (should show file list)
ssh -p $POD_PORT -i ~/.ssh/runpod_key root@${POD_ADDRESS} ls /workspace/ppe_detection/
```

### Back to your SSH session:

```bash
# Run setup (installs PyTorch, Ultralytics, etc)
cd /workspace/ppe_detection
bash runpod_setup.sh

# Wait 5-10 minutes for setup to complete
```

### ✅ Environment is set up!

---

## ✅ STEP 6: Get Your Dataset (5-20 minutes)

### Option A: Download from Roboflow (Easiest)

```bash
# In your SSH session:
python3 runpod_download_dataset.py

# Select option 1 (Roboflow)
# Enter your Roboflow API key if you have one
# Or skip if you don't have it
```

### Option B: Upload from Your Computer

**In NEW PowerShell window:**

```powershell
# Compress dataset first
cd d:\vizura-research\object_detection_comparison
Compress-Archive -Path "datasets\ppe_dataset" -DestinationPath "ppe_dataset.zip" -Force

# Upload (takes 10-20 min, grab coffee!)
$POD_ADDRESS = "1.tcp.runpod.net"
$POD_PORT = "12345"
scp -P $POD_PORT -i ~/.ssh/runpod_key ppe_dataset.zip root@${POD_ADDRESS}:/workspace/ppe_detection/
```

**Back in SSH session:**

```bash
# Extract dataset
cd /workspace/ppe_detection
unzip -q ppe_dataset.zip

# Verify
ls -lh datasets/ppe_dataset/
```

### ✅ Dataset is ready!

---

## ✅ STEP 7: START TRAINING NOW! 🚀

### In your SSH session:

```bash
# Use tmux so training continues if you disconnect
tmux new -s training

# Start training (14-16 hours, mostly unattended)
python3 train_all_models_a100.py

# Wait for it to start, then:
# Press Ctrl+B, then D (to detach)
# Training continues in background!
```

### Training Started!
- ✅ YOLOv8n: 2-3 hours
- ✅ YOLOv11n: 2-3 hours  
- ✅ YOLOv13n: 2-3 hours
- ✅ RT-DETR-l: 3-4 hours
- **Total: 14-16 hours**

---

## ✅ STEP 8: Monitor Training (Optional)

### Open ANOTHER PowerShell window:

```powershell
# Connect to pod again
$POD_ADDRESS = "1.tcp.runpod.net"
$POD_PORT = "12345"
ssh -p $POD_PORT -i ~/.ssh/runpod_key root@${POD_ADDRESS}

# Check GPU usage
watch -n 1 nvidia-smi

# Or check progress
tail -f outputs/yolov8n/train/results.csv
```

---

## ✅ STEP 9: Download Results (When Training Completes)

### After ~16 hours, check SSH session:

```bash
# Reattach to training session
tmux attach -t training

# Should see "Training Complete!"
```

### Compress and download:

**In SSH session:**
```bash
cd /workspace/ppe_detection
tar -czf results_final.tar.gz outputs/ results/
ls -lh results_final.tar.gz
```

**In NEW PowerShell window:**
```powershell
$POD_ADDRESS = "1.tcp.runpod.net"
$POD_PORT = "12345"

# Download results
scp -P $POD_PORT -i ~/.ssh/runpod_key root@${POD_ADDRESS}:/workspace/ppe_detection/results_final.tar.gz .

# Extract
tar -xzf results_final.tar.gz

# View results
ls -lh outputs/
```

---

## ✅ STEP 10: Stop Pod to Save Money

### Go back to RunPod Dashboard:
1. Find your pod
2. Click **"Stop"** button
3. ✅ Pod paused, billing stopped
4. Data preserved for later

---

## 📋 CHECKLIST - Ready to Start?

- [ ] RunPod account created: **https://www.runpod.io**
- [ ] Added $30-50 credits to account (Billing → Add Credits)
- [ ] SSH key generated: `~/.ssh/runpod_key` ✅
- [ ] Public key added to RunPod account ✅
- [ ] A100 40GB pod deploying or running
- [ ] Can SSH into pod
- [ ] Ready to start?

---

## 🎯 QUICK START SCRIPT (Copy-Paste Everything)

### PowerShell - Deploy Pod:
1. Go to: https://www.runpod.io/console/pods
2. Deploy → GPU Pods → A100 40GB → PyTorch → Deploy On-Demand

### PowerShell - Upload Scripts:
```powershell
cd d:\vizura-research\object_detection_comparison

# Get your pod address and port from RunPod dashboard
# Example: 1.tcp.runpod.net, port 12345

$POD = "1.tcp.runpod.net"
$PORT = "12345"

scp -r -P $PORT -i ~/.ssh/runpod_key *.py *.sh root@${POD}:/workspace/ppe_detection/
```

### SSH Session - Setup & Train:
```bash
# Connect via SSH first!

mkdir -p /workspace/ppe_detection
cd /workspace/ppe_detection

# Run setup
bash runpod_setup.sh

# Download dataset
python3 runpod_download_dataset.py
# Choose option 1 (Roboflow) or upload manually

# Start training with tmux
tmux new -s training
python3 train_all_models_a100.py

# Ctrl+B, D to detach and let training run
```

### PowerShell - Monitor (Optional):
```powershell
$POD = "1.tcp.runpod.net"
$PORT = "12345"
ssh -p $PORT -i ~/.ssh/runpod_key root@${POD}
# Then: watch -n 1 nvidia-smi
```

---

## ⏱️ TOTAL TIME TO START TRAINING:

| Task | Time |
|------|------|
| Deploy pod | 5 min |
| Setup scripts upload | 2 min |
| Environment setup | 10 min |
| Dataset download/upload | 10-20 min |
| **Start training** | **~30 minutes** |

---

## 💡 YOU CAN CLOSE YOUR COMPUTER AFTER STARTING!

✅ Training runs in tmux session  
✅ Pod keeps running  
✅ Come back in 16 hours to download results  
✅ Stop pod to save money

---

## 🆘 SOMETHING NOT WORKING?

**Can't SSH:**
- Wait 2-3 minutes after pod deployment
- Check pod status is "Running"
- Verify SSH key is in `~/.ssh/runpod_key`

**Dataset download fails:**
- Upload manually instead (see Step 6 Option B)

**Training too slow:**
- Check `nvidia-smi` - GPU should be 100% utilized
- Check internet connection

**Need help:**
- Check: SSH_TRAINING_GUIDE.md
- Check: SSH_COMMANDS_REFERENCE.md

---

## ✅ LET'S GO!

Ready to start? Follow these steps:

1. ✅ Deploy A100 40GB pod
2. ✅ SSH into pod
3. ✅ Upload scripts
4. ✅ Download dataset  
5. ✅ Run: `python3 train_all_models_a100.py`
6. ✅ Sit back and relax!

**Estimated results in 16 hours** 🚀

---

**Any questions? Let me know and I'll help!**
