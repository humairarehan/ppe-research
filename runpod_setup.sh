#!/bin/bash
#
# RunPod A100 Setup Script
# Automated environment setup for PPE detection model training
#
# Usage: bash runpod_setup.sh
#

set -e  # Exit on error

echo "=========================================="
echo "RunPod A100 Environment Setup"
echo "PPE Detection Model Training"
echo "=========================================="
echo ""

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

# Step 1: Verify GPU
echo "Step 1: Verifying GPU..."
if nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader)
    GPU_MEMORY=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader)
    print_status "GPU detected: $GPU_NAME ($GPU_MEMORY)"
else
    print_error "No GPU detected! Please check your pod configuration."
    exit 1
fi

# Step 2: Create workspace
echo ""
echo "Step 2: Creating workspace directory..."
WORKSPACE="/workspace/ppe_detection"
mkdir -p $WORKSPACE
cd $WORKSPACE
print_status "Workspace created: $WORKSPACE"

# Step 3: Update system
echo ""
echo "Step 3: Updating system packages..."
apt-get update > /dev/null 2>&1
apt-get install -y git wget unzip curl htop > /dev/null 2>&1
print_status "System packages updated"

# Step 4: Check Python version
echo ""
echo "Step 4: Checking Python version..."
PYTHON_VERSION=$(python3 --version)
print_status "Python version: $PYTHON_VERSION"

# Step 5: Install PyTorch (if not already installed)
echo ""
echo "Step 5: Checking PyTorch installation..."
if python3 -c "import torch" &> /dev/null; then
    TORCH_VERSION=$(python3 -c "import torch; print(torch.__version__)")
    CUDA_AVAILABLE=$(python3 -c "import torch; print(torch.cuda.is_available())")
    print_status "PyTorch already installed: $TORCH_VERSION"
    print_status "CUDA available: $CUDA_AVAILABLE"
else
    print_warning "Installing PyTorch..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    print_status "PyTorch installed"
fi

# Step 6: Install Ultralytics (YOLO)
echo ""
echo "Step 6: Installing Ultralytics (YOLOv8/v11/v13)..."
pip install -q ultralytics
YOLO_VERSION=$(python3 -c "import ultralytics; print(ultralytics.__version__)")
print_status "Ultralytics installed: $YOLO_VERSION"

# Step 7: Install additional dependencies
echo ""
echo "Step 7: Installing additional dependencies..."
pip install -q roboflow supervision opencv-python pandas matplotlib seaborn tensorboard pillow tqdm pyyaml
print_status "Additional packages installed"

# Step 8: Install Detectron2 (for Faster R-CNN)
echo ""
echo "Step 8: Installing Detectron2 (Faster R-CNN)..."
print_warning "This may take a few minutes..."

# Get PyTorch and CUDA versions
TORCH_VERSION=$(python3 -c "import torch; print(torch.__version__.split('+')[0])")
CUDA_VERSION=$(python3 -c "import torch; print(torch.version.cuda)")

# Install Detectron2
if python3 -c "import detectron2" &> /dev/null; then
    print_status "Detectron2 already installed"
else
    pip install -q 'git+https://github.com/facebookresearch/detectron2.git'
    if [ $? -eq 0 ]; then
        print_status "Detectron2 installed successfully"
    else
        print_warning "Detectron2 installation failed (optional, can skip Faster R-CNN)"
    fi
fi

# Step 9: Create directory structure
echo ""
echo "Step 9: Creating directory structure..."
mkdir -p datasets
mkdir -p outputs/yolov8n outputs/yolov11n outputs/yolov13n
mkdir -p outputs/rtdetr outputs/faster_rcnn
mkdir -p results
mkdir -p scripts
print_status "Directory structure created"

# Step 10: Download pretrained models
echo ""
echo "Step 10: Downloading pretrained model weights..."
cd $WORKSPACE

# YOLO models
if [ ! -f "yolov8n.pt" ]; then
    wget -q https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt
    print_status "Downloaded yolov8n.pt"
fi

if [ ! -f "yolo11n.pt" ]; then
    wget -q https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
    print_status "Downloaded yolo11n.pt"
fi

# Note: YOLOv13 will be downloaded automatically by ultralytics if not present

# RT-DETR models
if [ ! -f "rtdetr-l.pt" ]; then
    wget -q https://github.com/ultralytics/assets/releases/download/v8.2.0/rtdetr-l.pt
    print_status "Downloaded rtdetr-l.pt"
fi

# Step 11: Verify installation
echo ""
echo "Step 11: Verifying installation..."
python3 << 'EOF'
import sys

try:
    import torch
    print(f"✓ PyTorch {torch.__version__}")
    print(f"✓ CUDA Available: {torch.cuda.is_available()}")
    print(f"✓ CUDA Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
except Exception as e:
    print(f"✗ PyTorch error: {e}")
    sys.exit(1)

try:
    import ultralytics
    print(f"✓ Ultralytics {ultralytics.__version__}")
except Exception as e:
    print(f"✗ Ultralytics error: {e}")
    sys.exit(1)

try:
    import cv2
    print(f"✓ OpenCV {cv2.__version__}")
except Exception as e:
    print(f"✗ OpenCV error: {e}")

try:
    import detectron2
    print(f"✓ Detectron2 installed")
except:
    print(f"! Detectron2 not installed (Faster R-CNN will not work)")

print(f"✓ All essential packages installed successfully!")
EOF

if [ $? -eq 0 ]; then
    print_status "All installations verified successfully!"
else
    print_error "Some installations failed. Please check errors above."
    exit 1
fi

# Step 12: Display summary
echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Workspace: $WORKSPACE"
echo "GPU: $GPU_NAME"
echo ""
echo "Next Steps:"
echo "1. Download dataset: python3 scripts/download_dataset.py"
echo "2. Start training: python3 scripts/train_all_models_a100.py"
echo "3. Monitor with: watch -n 1 nvidia-smi"
echo ""
echo "Pretrained models available:"
ls -1 *.pt 2>/dev/null | sed 's/^/  - /'
echo ""
echo "=========================================="

# Create a status file
cat > $WORKSPACE/setup_status.txt << EOF
Setup completed: $(date)
GPU: $GPU_NAME ($GPU_MEMORY)
Workspace: $WORKSPACE
PyTorch: $TORCH_VERSION
CUDA: $CUDA_AVAILABLE
EOF

print_status "Setup status saved to: $WORKSPACE/setup_status.txt"
