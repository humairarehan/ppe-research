# Object Detection Model Comparison Project

A comprehensive comparison of state-of-the-art object detection models for safety equipment detection (PPE, hard hats, safety vests, etc.).

## Models Compared

1. **Faster R-CNN** - Two-stage detector with high accuracy
2. **YOLOv8/v11** - Fast single-stage detector (Note: YOLOv13 doesn't exist yet, using latest YOLOv8/v11)
3. **DETR** - Detection Transformer using attention mechanisms
4. **RT-DETR** - Real-Time Detection Transformer for fast inference

## Evaluation Metrics

- **mAP@0.5** - Mean Average Precision at IoU 0.5
- **mAP@0.5:0.95** - Mean Average Precision averaged over IoU 0.5-0.95
- **FPS** - Frames Per Second (inference speed)
- **Precision** - True Positives / (True Positives + False Positives)
- **Recall** - True Positives / (True Positives + False Negatives)
- **Inference Time** - Average time per image in milliseconds

## Project Structure

```
object_detection_comparison/
├── main.py                      # Main orchestration script
├── download_dataset.py          # Dataset downloader
├── requirements.txt             # Dependencies
├── models/
│   ├── faster_rcnn_trainer.py  # Faster R-CNN training
│   ├── yolo_trainer.py          # YOLOv8/v11 training
│   ├── detr_trainer.py          # DETR training
│   └── rtdetr_trainer.py        # RT-DETR training
├── evaluation/
│   └── evaluator.py             # Evaluation and comparison
├── datasets/                    # Downloaded datasets
├── outputs/                     # Model outputs and checkpoints
└── results/                     # Comparison results and reports
```

## Installation

### 1. Clone or setup the repository

```powershell
cd c:\Users\Admin\object_detection_comparison
```

### 2. Install dependencies

```powershell
# Install main dependencies
pip install -r requirements.txt

# Install Detectron2 for Faster R-CNN (Windows)
# Option 1: Using conda (recommended for Windows)
conda install -c conda-forge detectron2

# Option 2: Build from source
pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

### 3. Install PyTorch with CUDA (if you have GPU)

```powershell
# Visit https://pytorch.org/ and install PyTorch with CUDA support
# Example for CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Usage

### Quick Start - Full Pipeline

Run the complete pipeline with dataset download and training:

```powershell
python main.py --download --api-key YOUR_ROBOFLOW_API_KEY --epochs 100
```

### Using Existing Dataset

If you already have a dataset downloaded:

```powershell
python main.py --dataset ./datasets/ppe_1s72j/coco --epochs 50
```

### Selective Training

Skip certain models if needed:

```powershell
# Skip Faster R-CNN (if Detectron2 installation fails)
python main.py --dataset ./datasets/ppe_1s72j/coco --skip-faster-rcnn --epochs 100

# Train only YOLO and RT-DETR
python main.py --dataset ./datasets/ppe_1s72j --skip-faster-rcnn --skip-detr --epochs 100
```

### Generate Report Only

If you've already trained models and just want to regenerate the report:

```powershell
python main.py --report-only
```

### Advanced Options

```powershell
# Use specific YOLO version
python main.py --dataset ./datasets/ppe_1s72j --yolo-version yolov11s --epochs 100

# Use larger RT-DETR model
python main.py --dataset ./datasets/ppe_1s72j --rtdetr-version rtdetr-x --epochs 100

# Full help
python main.py --help
```

## Individual Model Training

You can also train models individually:

### Faster R-CNN

```powershell
python models/faster_rcnn_trainer.py ./datasets/ppe_1s72j/coco 3000
```

### YOLOv8

```powershell
python models/yolo_trainer.py ./datasets/ppe_1s72j/yolo yolov8n 100
```

### DETR

```powershell
python models/detr_trainer.py ./datasets/ppe_1s72j/coco 100
```

### RT-DETR

```powershell
python models/rtdetr_trainer.py ./datasets/ppe_1s72j/yolo rtdetr-l 100
```

## Dataset Download

To download safety datasets only:

```powershell
python download_dataset.py
```

Available datasets:
- PPE Detection
- Hard Hat Detection
- Safety Vest Detection

You'll need a Roboflow API key: https://app.roboflow.com/settings/api

## Results

After training, results will be saved in:

- `./results/comparison_report.md` - Detailed markdown report
- `./results/comparison_results.csv` - CSV with all metrics
- `./results/model_comparison.png` - Visualization charts
- `./results/comparison_results.json` - Raw JSON results

Model checkpoints:
- `./outputs/faster_rcnn/` - Faster R-CNN weights
- `./outputs/yolo/` - YOLO weights
- `./outputs/detr/` - DETR weights
- `./outputs/rtdetr/` - RT-DETR weights

## Expected Performance

Typical results on safety equipment detection:

| Model | mAP@0.5:0.95 | FPS | Use Case |
|-------|--------------|-----|----------|
| Faster R-CNN | ~0.55-0.65 | 10-15 | High accuracy, offline |
| YOLOv8 | ~0.50-0.60 | 60-100 | Real-time, balanced |
| DETR | ~0.45-0.55 | 15-20 | Research, attention-based |
| RT-DETR | ~0.50-0.60 | 40-80 | Real-time transformer |

*Note: Actual results depend on dataset quality and training parameters*

## Troubleshooting

### Detectron2 Installation Issues (Windows)

If Detectron2 installation fails:

1. Use conda: `conda install -c conda-forge detectron2`
2. Or skip Faster R-CNN: `--skip-faster-rcnn` flag
3. Check Visual Studio C++ build tools are installed

### CUDA Out of Memory

Reduce batch sizes in individual trainer files or use smaller models:
- YOLOv8n instead of YOLOv8l
- Reduce batch size in code

### Dataset Download Fails

- Verify Roboflow API key is correct
- Check internet connection
- Try different datasets (some may be private)

## Model Selection Guide

### For Real-Time Applications (Video Surveillance)
- **Recommended**: RT-DETR or YOLOv8
- Fast inference speed (>30 FPS)
- Good accuracy trade-off

### For High Accuracy (Safety Auditing)
- **Recommended**: Faster R-CNN
- Best detection accuracy
- Can process offline

### For Research (Transformer Architecture)
- **Recommended**: DETR or RT-DETR
- Attention-based detection
- Latest architectural innovations

### For Embedded Devices
- **Recommended**: YOLOv8n (nano)
- Smallest model size
- Fast inference on edge devices

## Citation

If you use this project, please cite the original papers:

```bibtex
@article{faster-rcnn,
  title={Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks},
  author={Ren, Shaoqing and He, Kaiming and Girshick, Ross and Sun, Jian},
  journal={NeurIPS},
  year={2015}
}

@article{yolo,
  title={YOLOv8: Ultralytics},
  author={Jocher, Glenn and Chaurasia, Ayush and Qiu, Jing},
  year={2023}
}

@article{detr,
  title={End-to-End Object Detection with Transformers},
  author={Carion, Nicolas and Massa, Francisco and Synnaeve, Gabriel and others},
  journal={ECCV},
  year={2020}
}

@article{rtdetr,
  title={DETRs Beat YOLOs on Real-time Object Detection},
  author={Zhao, Yian and Lv, Wenyu and Xu, Shangliang and others},
  journal={arXiv},
  year={2023}
}
```

## License

This project is for educational and research purposes. Please check individual model licenses:
- Detectron2: Apache 2.0
- Ultralytics (YOLO): AGPL-3.0
- Transformers: Apache 2.0

## Support

For issues or questions:
1. Check the troubleshooting section
2. Verify all dependencies are installed
3. Ensure CUDA is properly configured (if using GPU)

## Note on YOLOv13

**Important**: YOLOv13 does not exist yet. The latest YOLO versions are:
- YOLOv8 (released 2023)
- YOLOv11 (released 2024)

This project uses YOLOv8/v11, which are the most recent and stable versions available.
