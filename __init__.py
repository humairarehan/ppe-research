"""
Object Detection Model Comparison Project
==========================================

A comprehensive comparison framework for state-of-the-art object detection models
focused on safety equipment detection (PPE, hard hats, safety vests, etc.).

Quick Links
-----------
📖 Documentation:
  - README.md         : Complete documentation
  - QUICKSTART.md     : Get started in 5 minutes
  - PROJECT_SUMMARY.md: Detailed project overview
  
🚀 Main Scripts:
  - main.py              : Run full pipeline
  - download_dataset.py  : Download datasets
  - setup.ps1           : Setup environment
  
🔧 Configuration:
  - config.py  : Training parameters
  - utils.py   : Utility functions
  
📦 Model Trainers:
  - models/faster_rcnn_trainer.py : Faster R-CNN (two-stage)
  - models/yolo_trainer.py        : YOLOv8/v11 (one-stage)
  - models/detr_trainer.py        : DETR (transformer)
  - models/rtdetr_trainer.py      : RT-DETR (real-time transformer)
  
📊 Evaluation:
  - evaluation/evaluator.py : Comparison framework

Models Compared
---------------
1. Faster R-CNN  - High accuracy, two-stage detector
2. YOLOv8/v11    - Fast single-stage detector (Note: YOLOv13 doesn't exist)
3. DETR          - Transformer-based detection
4. RT-DETR       - Real-time transformer detection

Evaluation Metrics
------------------
- mAP@0.5 and mAP@0.5:0.95 (Mean Average Precision)
- FPS (Frames Per Second)
- Precision and Recall
- Inference Time
- Training Time

Quick Start
-----------
1. Setup environment:
   > .\setup.ps1

2. Get Roboflow API key from:
   https://app.roboflow.com/settings/api

3. Run pipeline:
   > python main.py --download --api-key YOUR_KEY --epochs 100

4. View results:
   - results/comparison_report.md
   - results/comparison_results.csv
   - results/model_comparison.png

Usage Examples
--------------
# Full pipeline
python main.py --download --api-key YOUR_KEY --epochs 100

# Use existing dataset
python main.py --dataset ./datasets/ppe_1s72j/coco --epochs 50

# Skip certain models
python main.py --dataset ./datasets/ppe --skip-faster-rcnn --epochs 100

# Quick test
python main.py --dataset ./datasets/ppe --epochs 10 --skip-detr

# Check environment
python utils.py --check-env

# View dataset info
python utils.py --dataset-info ./datasets/ppe_1s72j/coco

# Individual model training
python models/yolo_trainer.py ./datasets/ppe/yolo yolov8n 100

Dependencies
------------
Core:
  - torch, torchvision
  - ultralytics (YOLO, RT-DETR)
  - transformers (DETR)
  - detectron2 (Faster R-CNN)
  - roboflow (dataset download)
  - pycocotools (evaluation)

Additional:
  - opencv-python, pillow
  - matplotlib, seaborn
  - pandas, numpy
  - pyyaml

Project Structure
-----------------
object_detection_comparison/
├── main.py                    # Main orchestration
├── download_dataset.py        # Dataset downloader
├── config.py                  # Configuration
├── utils.py                   # Utilities
├── requirements.txt           # Dependencies
├── setup.ps1                  # Setup script
├── models/                    # Training scripts
│   ├── faster_rcnn_trainer.py
│   ├── yolo_trainer.py
│   ├── detr_trainer.py
│   └── rtdetr_trainer.py
├── evaluation/                # Evaluation framework
│   └── evaluator.py
├── datasets/                  # Downloaded datasets
├── outputs/                   # Model checkpoints
└── results/                   # Comparison results

Expected Results
----------------
Model         | mAP@0.5:0.95 | FPS   | Use Case
--------------|--------------|-------|------------------
Faster R-CNN  | ~0.60        | ~12   | High accuracy
YOLOv8        | ~0.55        | ~75   | Real-time
DETR          | ~0.50        | ~18   | Research
RT-DETR       | ~0.55        | ~50   | Balanced

Notes:
* Actual results depend on dataset and hardware
* GPU recommended (5-10x faster than CPU)
* Training time: 30 min - 3 hours per model

Important Note: YOLOv13
-----------------------
YOLOv13 DOES NOT EXIST. The latest YOLO versions are:
  - YOLOv8 (released 2023)
  - YOLOv11 (released 2024)

This project uses the most recent stable versions (YOLOv8/v11).

Troubleshooting
---------------
Issue: Detectron2 installation fails
  → Use: conda install -c conda-forge detectron2
  → Or: --skip-faster-rcnn

Issue: CUDA out of memory
  → Reduce batch sizes in config.py
  → Use smaller models (yolov8n)

Issue: Dataset download fails
  → Check API key
  → Verify internet connection
  → Try different dataset

Resources
---------
Documentation:
  - Faster R-CNN: https://github.com/facebookresearch/detectron2
  - YOLO: https://docs.ultralytics.com/
  - DETR: https://huggingface.co/docs/transformers/model_doc/detr
  - Roboflow: https://roboflow.com/

Support:
  1. Read README.md and QUICKSTART.md
  2. Check PROJECT_SUMMARY.md
  3. Review error messages
  4. Verify dependencies installed

License
-------
Educational and research use. Check individual model licenses.

Contact
-------
For questions or issues, refer to the documentation files.

Happy training! 🚀
"""

__version__ = "1.0.0"
__author__ = "Object Detection Comparison Project"
__models__ = ["Faster R-CNN", "YOLOv8/v11", "DETR", "RT-DETR"]
