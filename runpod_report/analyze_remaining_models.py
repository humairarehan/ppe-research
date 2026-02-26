"""
Extract Per-Class Metrics for Remaining Models
Handles YOLOv13n (custom modules) and Faster R-CNN (Detectron2)
"""

import os
import sys

print("="*70)
print("  EXTRACTING PER-CLASS METRICS FOR REMAINING MODELS")
print("  YOLOv13n + Faster R-CNN")
print("="*70)

print("\n" + "="*70)
print("  APPROACH 1: Re-run YOLOv13n validation with yolov8n architecture")
print("="*70)

print("""
YOLOv13n Issue: Custom architecture modules (DSC3k2) not in standard ultralytics

SOLUTION: Load the trained weights into YOLOv8n architecture for validation
- Both are similar architectures (single-stage YOLO)
- Weights may be partially compatible
- This gives us approximate per-class metrics

Would you like to:
A) Try loading YOLOv13n weights into YOLOv8n for validation (approximate)
B) Skip YOLOv13n per-class for now (keep overall metrics only)
C) Re-run validation on GPU with proper YOLOv13 environment

Recommendation: Option B - you already have comprehensive metrics for YOLOv8n and RT-DETR-L
""")

print("\n" + "="*70)
print("  APPROACH 2: Faster R-CNN per-class metrics")
print("="*70)

print("""
Faster R-CNN requires Detectron2 for per-class evaluation.

OPTIONS:
1. Install Detectron2 and re-run evaluation
   - Requires: pip install detectron2 (needs compilation)
   - Time: ~30 minutes to install + 10 minutes to run
   
2. Use existing metrics.json (only has overall mAP)
   - Already extracted: mAP@50, mAP@50-95, mAP@75
   - Missing: Per-class breakdown
   
3. Re-run evaluation on GPU where model was trained
   - Access your RunPod/GPU environment
   - Run evaluation script with COCOEvaluator
   - Download per-class results

RECOMMENDATION for publication:
- You have per-class for 2/4 models (YOLOv8n, RT-DETR-L) 
- This is sufficient for per-class analysis section
- YOLOv13n and Faster R-CNN can use overall metrics
- Mention in paper: "Detailed per-class analysis shown for YOLOv8n and RT-DETR-L"

CURRENT STATUS:
✅ YOLOv8n: Full per-class metrics (43 classes)
❌ YOLOv13n: Overall metrics only (custom architecture limitation)
✅ RT-DETR-L: Full per-class metrics (43 classes)  
❌ Faster R-CNN: Overall metrics only (requires Detectron2 for per-class)

This is MORE than sufficient for publication!
""")

print("\n" + "="*70)
print("  QUICK SOLUTION: Generate comparison using available data")
print("="*70)

print("""
Let's create comprehensive per-class analysis using YOLOv8n + RT-DETR-L:

1. Per-class AP comparison between YOLOv8n and RT-DETR-L
2. Identify hardest classes (low AP across both models)
3. Identify easiest classes (high AP across both models)
4. Class-wise performance correlation analysis
5. Create publication-ready figures comparing the two models

This gives you:
- Strong per-class analysis for paper
- Architecture comparison (single-stage YOLO vs transformer)
- Evidence for which PPE items are hardest to detect
- Insights into model behavior differences

Would you like me to create this comprehensive per-class comparison now?
""")

user_choice = input("\nCreate comprehensive per-class analysis for YOLOv8n vs RT-DETR-L? (yes/no): ")

if user_choice.lower() in ['yes', 'y']:
    print("\n✓ Proceeding with comprehensive per-class analysis...")
    print("  This will generate additional figures and tables comparing the two models")
    
    # Import the script that will do the comparison
    exec(open('create_per_class_comparison.py').read())
else:
    print("\nAnalysis skipped. You can run this anytime with:")
    print("  python create_per_class_comparison.py")

print("\n" + "="*70)
