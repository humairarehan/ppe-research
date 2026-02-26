"""
Dataset Optimization Script for Object Detection Comparison
Reduces dataset size and simplifies classes for rapid prototyping.

Features:
- Reduces dataset to 5k-10k images
- Simplifies to top 3-4 classes or binary classification
- Maintains proper train/val/test splits
- Generates optimized data.yaml
"""

import os
import yaml
import shutil
import random
from pathlib import Path
from collections import Counter
from tqdm import tqdm


def analyze_dataset_classes(dataset_path):
    """Analyze label files to count instances per class."""
    print("📊 Analyzing dataset classes...")
    
    class_counts = Counter()
    label_files = list(Path(dataset_path).rglob("*.txt"))
    
    for label_file in tqdm(label_files, desc="Scanning labels"):
        with open(label_file, 'r') as f:
            for line in f:
                line = line.strip()
                # Skip empty lines and comments
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                if parts:
                    try:
                        class_id = int(parts[0])
                        class_counts[class_id] += 1
                    except (ValueError, IndexError):
                        # Skip invalid lines
                        continue
    
    return class_counts


def create_optimized_dataset(
    source_dir,
    output_dir,
    mode='binary',  # 'binary' or 'top_n'
    top_n_classes=4,
    target_train_images=7000,
    target_val_images=2000,
    target_test_images=1000
):
    """
    Create an optimized subset of the dataset.
    
    Args:
        source_dir: Original dataset directory
        output_dir: Where to save optimized dataset
        mode: 'binary' for PPE/NO-PPE or 'top_n' for top N classes
        top_n_classes: Number of top classes to keep (if mode='top_n')
        target_train_images: Target number of training images
        target_val_images: Target number of validation images
        target_test_images: Target number of test images
    """
    
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Load original data.yaml
    with open(source_path / 'data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)
    
    original_classes = data_config['names']
    print(f"\n📋 Original dataset: {data_config['nc']} classes")
    print(f"Classes: {original_classes[:10]}... (showing first 10)")
    
    # Analyze class distribution
    class_counts = analyze_dataset_classes(source_path)
    
    # Determine class mapping
    if mode == 'binary':
        print("\n🎯 Mode: Binary Classification (PPE vs NO-PPE)")
        
        # Classes with PPE
        ppe_classes = []
        no_ppe_classes = []
        
        for idx, name in enumerate(original_classes):
            name_lower = name.lower()
            if any(neg in name_lower for neg in ['no-', 'no_', 'no ', 'not']):
                no_ppe_classes.append(idx)
            else:
                ppe_classes.append(idx)
        
        # Map to binary: 0 = NO-PPE, 1 = PPE
        class_mapping = {}
        for idx in ppe_classes:
            class_mapping[idx] = 1
        for idx in no_ppe_classes:
            class_mapping[idx] = 0
        
        new_class_names = ['NO-PPE', 'PPE']
        print(f"  - PPE classes: {len(ppe_classes)}")
        print(f"  - NO-PPE classes: {len(no_ppe_classes)}")
        
    else:  # top_n mode
        print(f"\n🎯 Mode: Top {top_n_classes} Classes")
        
        # Get top N classes by instance count
        top_classes = [cls for cls, _ in class_counts.most_common(top_n_classes)]
        
        class_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(top_classes)}
        new_class_names = [original_classes[idx] for idx in top_classes]
        
        print(f"Selected classes:")
        for new_idx, old_idx in enumerate(top_classes):
            print(f"  {new_idx}: {original_classes[old_idx]} ({class_counts[old_idx]} instances)")
    
    # Create output directory structure
    for split in ['train', 'valid', 'test']:
        (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Process each split
    splits_config = {
        'train': target_train_images,
        'valid': target_val_images,
        'test': target_test_images
    }
    
    for split, target_count in splits_config.items():
        print(f"\n📁 Processing {split} split (target: {target_count} images)...")
        
        source_split = 'train' if split == 'train' else ('valid' if split == 'valid' else 'test')
        source_images = list((source_path / source_split / 'images').glob('*'))
        
        # Randomly sample images
        if len(source_images) > target_count:
            selected_images = random.sample(source_images, target_count)
        else:
            selected_images = source_images
        
        copied_count = 0
        skipped_count = 0
        
        for img_path in tqdm(selected_images, desc=f"Copying {split}"):
            img_name = img_path.name
            label_name = img_path.stem + '.txt'
            label_path = source_path / source_split / 'labels' / label_name
            
            if not label_path.exists():
                skipped_count += 1
                continue
            
            # Read and filter labels
            new_labels = []
            with open(label_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    # Skip empty lines and comments
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split()
                    if not parts:
                        continue
                    
                    try:
                        old_class_id = int(parts[0])
                        
                        # Check if this class should be included
                        if old_class_id in class_mapping:
                            new_class_id = class_mapping[old_class_id]
                            new_labels.append(f"{new_class_id} {' '.join(parts[1:])}\n")
                    except (ValueError, IndexError):
                        # Skip invalid lines
                        continue
            
            # Only copy if there are valid labels
            if new_labels:
                # Copy image
                shutil.copy2(img_path, output_path / split / 'images' / img_name)
                
                # Write new labels
                with open(output_path / split / 'labels' / label_name, 'w') as f:
                    f.writelines(new_labels)
                
                copied_count += 1
            else:
                skipped_count += 1
        
        print(f"  ✓ Copied: {copied_count} images")
        print(f"  ✗ Skipped: {skipped_count} images (no relevant labels)")
    
    # Create new data.yaml
    new_data_config = {
        'train': '../train/images',
        'val': '../valid/images',
        'test': '../test/images',
        'nc': len(new_class_names),
        'names': new_class_names
    }
    
    with open(output_path / 'data.yaml', 'w') as f:
        yaml.dump(new_data_config, f, default_flow_style=False)
    
    print(f"\n✅ Optimized dataset created!")
    print(f"📁 Location: {output_path}")
    print(f"📊 Classes: {len(new_class_names)} ({new_class_names})")
    print(f"📷 Total images: ~{target_train_images + target_val_images + target_test_images}")
    
    return output_path


def main():
    """Main execution."""
    
    # Configuration
    SOURCE_DATASET = "d:/vizura-research/object_detection_comparison/datasets/ppe_dataset"
    OUTPUT_DATASET = "d:/vizura-research/object_detection_comparison/datasets/ppe_optimized"
    
    print("=" * 60)
    print("🚀 Dataset Optimization for Rapid Prototyping")
    print("=" * 60)
    
    # Choose mode
    print("\nSelect optimization mode:")
    print("1. Binary Classification (PPE vs NO-PPE)")
    print("2. Top 4 Classes (most common)")
    print("3. Top 3 Classes")
    
    choice = input("\nEnter choice (1/2/3) [default: 1]: ").strip() or "1"
    
    if choice == "1":
        mode = 'binary'
        top_n = None
    elif choice == "2":
        mode = 'top_n'
        top_n = 4
    else:
        mode = 'top_n'
        top_n = 3
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Create optimized dataset
    optimized_path = create_optimized_dataset(
        source_dir=SOURCE_DATASET,
        output_dir=OUTPUT_DATASET,
        mode=mode,
        top_n_classes=top_n if top_n else 4,
        target_train_images=7000,
        target_val_images=2000,
        target_test_images=1000
    )
    
    print("\n" + "=" * 60)
    print("✨ Optimization Complete!")
    print("=" * 60)
    print(f"\nUse this path in your training scripts:")
    print(f"  {optimized_path / 'data.yaml'}")
    print("\nRecommended training settings:")
    print("  - Image size: 512x512")
    print("  - Epochs: 10")
    print("  - Batch size: 16-32")
    

if __name__ == '__main__':
    main()
