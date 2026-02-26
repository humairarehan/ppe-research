@echo off
echo Checking NVIDIA Driver...
nvidia-smi
echo.
echo Checking PyTorch GPU Support...
venv_gpu\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
pause
