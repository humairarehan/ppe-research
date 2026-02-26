#!/bin/bash
# RunPod A100 Auto Setup Script
# Creates virtual environment and installs all dependencies

set -e

echo "======================================"
echo "RunPod A100 Training Environment Setup"
echo "======================================"

# Check GPU
echo -e "\n[1/6] Verifying GPU..."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Check Python
echo -e "\n[2/6] Checking Python..."
python3 --version

# Create virtual environment
echo -e "\n[3/6] Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate and upgrade pip
echo -e "\n[4/6] Activating environment and upgrading pip..."
source venv/bin/activate
pip install --upgrade pip

# Install packages
echo -e "\n[5/6] Installing required packages..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install ultralytics roboflow pandas numpy scipy pillow pyyaml tqdm

# Verify installation
echo -e "\n[6/6] Verifying installation..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
python3 -c "import ultralytics; print(f'Ultralytics: {ultralytics.__version__}')"

echo -e "\n======================================"
echo "✓ Setup Complete!"
echo "======================================"
echo -e "\nTo activate virtual environment:"
echo "  source venv/bin/activate"
echo -e "\nTo start training:"
echo "  python3 train_research_grade.py"
echo "======================================"
