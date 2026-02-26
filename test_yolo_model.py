"""
Test YOLOv8 trained model on PPE images
"""
import os
from ultralytics import YOLO
import cv2
import numpy as np

def main():
    print("="*70)
    print("Testing YOLOv8 PPE Detection Model")
    print("="*70)
    
    # Load the best model
    model_path = "./outputs/yolo_ppe/train/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"\n❌ Model not found at: {model_path}")
        return
    
    print(f"\n✓ Loading model from: {model_path}")
    model = YOLO(model_path)
    print("✓ Model loaded successfully")
    
    # Test on validation images
    test_images_dir = "./datasets/ppe_dataset/valid/images"
    output_dir = "./outputs/yolo_test_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Get first 10 test images
    test_images = [os.path.join(test_images_dir, f) for f in os.listdir(test_images_dir)[:10]]
    
    print(f"\n✓ Testing on {len(test_images)} validation images")
    print("="*70)
    
    for i, img_path in enumerate(test_images, 1):
        print(f"\nProcessing image {i}/{len(test_images)}: {os.path.basename(img_path)}")
        
        # Run inference
        results = model(img_path, conf=0.25)
        
        # Get detections
        for result in results:
            boxes = result.boxes
            print(f"  Detected {len(boxes)} objects")
            
            # Save annotated image
            annotated = result.plot()
            output_path = os.path.join(output_dir, f"result_{i}_{os.path.basename(img_path)}")
            cv2.imwrite(output_path, annotated)
            print(f"  Saved to: {output_path}")
    
    print("\n" + "="*70)
    print("Testing Complete!")
    print("="*70)
    print(f"\n✓ Results saved to: {os.path.abspath(output_dir)}")
    print(f"✓ Total images processed: {len(test_images)}")
    print("\nYou can now review the annotated images with detected PPE equipment.")

if __name__ == '__main__':
    main()
