"""
Convert YOLO dataset to COCO format for Faster R-CNN training
"""
import os
import json
import yaml
from pathlib import Path
from PIL import Image
from tqdm import tqdm

def convert_yolo_to_coco(dataset_path, output_path, split='train'):
    """Convert YOLO format annotations to COCO format"""
    
    # Load data.yaml
    with open(os.path.join(dataset_path, 'data.yaml'), 'r') as f:
        data = yaml.safe_load(f)
    
    # Get class names
    class_names = data['names']
    num_classes = len(class_names)
    
    # Paths
    images_dir = os.path.join(dataset_path, split, 'images')
    labels_dir = os.path.join(dataset_path, split, 'labels')
    
    print(f"Converting {split} set...")
    print(f"Images: {images_dir}")
    print(f"Labels: {labels_dir}")
    
    # Initialize COCO structure
    coco_output = {
        "images": [],
        "annotations": [],
        "categories": []
    }
    
    # Add categories
    for i, name in enumerate(class_names):
        coco_output["categories"].append({
            "id": i + 1,  # COCO categories start from 1
            "name": name,
            "supercategory": "ppe"
        })
    
    # Process images and annotations
    annotation_id = 1
    image_files = sorted(Path(images_dir).glob('*.jpg'))
    
    for image_id, img_path in enumerate(tqdm(image_files, desc=f"Processing {split}")):
        # Get image info
        img = Image.open(img_path)
        width, height = img.size
        
        # Add image entry
        coco_output["images"].append({
            "id": image_id + 1,
            "file_name": img_path.name,
            "width": width,
            "height": height
        })
        
        # Read YOLO labels
        label_path = os.path.join(labels_dir, img_path.stem + '.txt')
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        bbox_width = float(parts[3])
                        bbox_height = float(parts[4])
                        
                        # Convert YOLO bbox (normalized) to COCO bbox (absolute x,y,w,h)
                        x = (x_center - bbox_width / 2) * width
                        y = (y_center - bbox_height / 2) * height
                        w = bbox_width * width
                        h = bbox_height * height
                        
                        # Add annotation
                        coco_output["annotations"].append({
                            "id": annotation_id,
                            "image_id": image_id + 1,
                            "category_id": class_id + 1,  # COCO categories start from 1
                            "bbox": [x, y, w, h],
                            "area": w * h,
                            "iscrowd": 0
                        })
                        annotation_id += 1
    
    # Save COCO JSON
    output_file = os.path.join(output_path, f'{split}_annotations.json')
    os.makedirs(output_path, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(coco_output, f, indent=2)
    
    print(f"✓ Saved: {output_file}")
    print(f"  Images: {len(coco_output['images'])}")
    print(f"  Annotations: {len(coco_output['annotations'])}")
    print(f"  Categories: {len(coco_output['categories'])}")
    
    return output_file

def main():
    print("="*80)
    print("YOLO → COCO Dataset Conversion for Faster R-CNN")
    print("="*80)
    
    dataset_path = "ppe_dataset"
    output_path = "ppe_dataset_coco"
    
    # Convert train, valid, test
    for split in ['train', 'valid']:
        convert_yolo_to_coco(dataset_path, output_path, split)
        print()
    
    print("="*80)
    print("✓ Conversion complete!")
    print(f"✓ COCO annotations saved to: {output_path}/")
    print("="*80)

if __name__ == '__main__':
    main()
