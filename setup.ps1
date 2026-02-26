# Quick Setup Script for Object Detection Comparison
# Run this script to set up your environment

Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host "Object Detection Model Comparison - Setup Script" -ForegroundColor Green
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host ""

# Check Python version
Write-Host "[1/6] Checking Python version..." -ForegroundColor Yellow
python --version
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Python not found. Please install Python 3.8 or higher." -ForegroundColor Red
    exit 1
}
Write-Host "✓ Python found" -ForegroundColor Green
Write-Host ""

# Create virtual environment
Write-Host "[2/6] Creating virtual environment..." -ForegroundColor Yellow
if (-not (Test-Path "venv")) {
    python -m venv venv
    Write-Host "✓ Virtual environment created" -ForegroundColor Green
} else {
    Write-Host "✓ Virtual environment already exists" -ForegroundColor Green
}
Write-Host ""

# Activate virtual environment
Write-Host "[3/6] Activating virtual environment..." -ForegroundColor Yellow
& .\venv\Scripts\Activate.ps1
Write-Host "✓ Virtual environment activated" -ForegroundColor Green
Write-Host ""

# Upgrade pip
Write-Host "[4/6] Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip
Write-Host "✓ pip upgraded" -ForegroundColor Green
Write-Host ""

# Install dependencies
Write-Host "[5/6] Installing dependencies..." -ForegroundColor Yellow
Write-Host "This may take several minutes..." -ForegroundColor Cyan

# Install PyTorch first (CPU version - users can upgrade to CUDA later)
Write-Host "`nInstalling PyTorch..." -ForegroundColor Cyan
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install other requirements
Write-Host "`nInstalling other dependencies..." -ForegroundColor Cyan
pip install -r requirements.txt

Write-Host "✓ Dependencies installed" -ForegroundColor Green
Write-Host ""

# Check CUDA availability
Write-Host "[6/6] Checking CUDA availability..." -ForegroundColor Yellow
$cudaCheck = python -c "import torch; print('CUDA available' if torch.cuda.is_available() else 'CUDA not available'); print(f'PyTorch version: {torch.__version__}')"
Write-Host $cudaCheck -ForegroundColor Cyan

if ($cudaCheck -like "*CUDA not available*") {
    Write-Host "`nNote: CUDA not detected. Training will use CPU (slower)." -ForegroundColor Yellow
    Write-Host "To enable GPU acceleration:" -ForegroundColor Yellow
    Write-Host "  1. Install CUDA toolkit from NVIDIA" -ForegroundColor Yellow
    Write-Host "  2. Reinstall PyTorch with CUDA support:" -ForegroundColor Yellow
    Write-Host "     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118" -ForegroundColor Yellow
} else {
    Write-Host "✓ CUDA is available for GPU acceleration!" -ForegroundColor Green
}
Write-Host ""

# Detectron2 installation note
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host "IMPORTANT: Detectron2 Installation" -ForegroundColor Yellow
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host ""
Write-Host "Detectron2 (for Faster R-CNN) requires special installation:" -ForegroundColor Yellow
Write-Host ""
Write-Host "Option 1 (Recommended for Windows with conda):" -ForegroundColor Cyan
Write-Host "  conda install -c conda-forge detectron2" -ForegroundColor White
Write-Host ""
Write-Host "Option 2 (Build from source):" -ForegroundColor Cyan
Write-Host "  pip install 'git+https://github.com/facebookresearch/detectron2.git'" -ForegroundColor White
Write-Host ""
Write-Host "Option 3 (Skip Faster R-CNN):" -ForegroundColor Cyan
Write-Host "  Use --skip-faster-rcnn flag when running main.py" -ForegroundColor White
Write-Host ""

Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host "Setup Complete!" -ForegroundColor Green
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 79) -ForegroundColor Cyan
Write-Host ""
Write-Host "Next Steps:" -ForegroundColor Yellow
Write-Host "  1. Get your Roboflow API key from: https://app.roboflow.com/settings/api" -ForegroundColor White
Write-Host "  2. Run: python main.py --download --api-key YOUR_API_KEY --epochs 50" -ForegroundColor White
Write-Host "  3. Or use existing dataset: python main.py --dataset ./datasets/your_dataset --epochs 50" -ForegroundColor White
Write-Host ""
Write-Host "For help: python main.py --help" -ForegroundColor Cyan
Write-Host ""
