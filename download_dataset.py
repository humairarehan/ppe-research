"""
Download annotated dataset from Roboflow
"""
from roboflow import Roboflow
import os

def download_roboflow_dataset(api_key=None, workspace=None, project=None, version=1):
    """
    Download dataset from Roboflow
    
    Parameters:
    - api_key: Your Roboflow API key
    - workspace: Workspace name
    - project: Project name
    - version: Dataset version
    """
    
    if api_key is None:
        # Prompt user for API key if not provided
        print("Please provide your Roboflow API key.")
        print("You can find it at: https://app.roboflow.com/settings/api")
        api_key = input("Enter your Roboflow API key: ").strip()
    
    # Initialize Roboflow
    rf = Roboflow(api_key=api_key)
    
    if workspace is None or project is None:
        print("\nAvailable workspaces and projects:")
        print("Example: workspace='my-workspace', project='my-project'")
        workspace = input("Enter workspace name: ").strip()
        project = input("Enter project name: ").strip()
    
    # Get the project
    project_obj = rf.workspace(workspace).project(project)
    
    # Download dataset in multiple formats for different models
    print(f"\nDownloading dataset version {version}...")
    
    # COCO format for Fast R-CNN and DETR
    print("\n1. Downloading COCO format...")
    dataset_coco = project_obj.version(version).download("coco", location="./datasets/coco")
    
    # YOLO format for YOLO models
    print("\n2. Downloading YOLO format...")
    dataset_yolo = project_obj.version(version).download("yolov8", location="./datasets/yolo")
    
    print("\n✓ Dataset downloaded successfully!")
    print(f"COCO format: {os.path.abspath('./datasets/coco')}")
    print(f"YOLO format: {os.path.abspath('./datasets/yolo')}")
    
    return dataset_coco, dataset_yolo

def download_safety_datasets(api_key):
    """
    Download PPE and Oil & Gas safety-related datasets
    """
    rf = Roboflow(api_key=api_key)
    
    datasets = []
    
    # Popular Safety/PPE Datasets on Roboflow
    safety_projects = [
        {
            "name": "PPE Detection",
            "workspace": "roboflow-universe",
            "project": "ppe-1s72j",
            "version": 1,
            "description": "Personal Protective Equipment detection"
        },
        {
            "name": "Hard Hat Detection",
            "workspace": "roboflow-100",
            "project": "hard-hat-sample",
            "version": 2,
            "description": "Hard hat safety detection"
        },
        {
            "name": "Safety Vest Detection",
            "workspace": "roboflow-universe",
            "project": "safety-equipment",
            "version": 1,
            "description": "Safety vest and equipment detection"
        }
    ]
    
    print("\n" + "=" * 70)
    print("Available Safety Datasets:")
    print("=" * 70)
    for idx, ds in enumerate(safety_projects, 1):
        print(f"{idx}. {ds['name']} - {ds['description']}")
    
    choice = input("\nSelect dataset (1-3) or 'all' to download all: ").strip().lower()
    
    if choice == 'all':
        selected_datasets = safety_projects
    else:
        try:
            idx = int(choice) - 1
            selected_datasets = [safety_projects[idx]]
        except (ValueError, IndexError):
            print("Invalid choice. Using first dataset.")
            selected_datasets = [safety_projects[0]]
    
    for ds_info in selected_datasets:
        print(f"\n{'='*70}")
        print(f"Downloading: {ds_info['name']}")
        print(f"{'='*70}")
        
        try:
            project = rf.workspace(ds_info['workspace']).project(ds_info['project'])
            
            # Create dataset-specific directories
            dataset_name = ds_info['project'].replace('-', '_')
            coco_path = f"./datasets/{dataset_name}/coco"
            yolo_path = f"./datasets/{dataset_name}/yolo"
            
            print(f"\nDownloading COCO format...")
            dataset_coco = project.version(ds_info['version']).download("coco", location=coco_path)
            
            print(f"\nDownloading YOLO format...")
            dataset_yolo = project.version(ds_info['version']).download("yolov8", location=yolo_path)
            
            datasets.append({
                'name': ds_info['name'],
                'coco_path': os.path.abspath(coco_path),
                'yolo_path': os.path.abspath(yolo_path),
                'dataset_coco': dataset_coco,
                'dataset_yolo': dataset_yolo
            })
            
            print(f"\n✓ {ds_info['name']} downloaded successfully!")
            print(f"  COCO: {os.path.abspath(coco_path)}")
            print(f"  YOLO: {os.path.abspath(yolo_path)}")
            
        except Exception as e:
            print(f"\n✗ Error downloading {ds_info['name']}: {str(e)}")
            print("Skipping this dataset...")
            continue
    
    return datasets

if __name__ == "__main__":
    print("=" * 70)
    print("Safety Dataset Downloader - PPE & Oil/Gas Detection")
    print("=" * 70)
    
    print("\nThis script downloads safety-related datasets for object detection.")
    print("Supported datasets: PPE, Hard Hats, Safety Vests, and more.")
    
    api_key = input("\nEnter your Roboflow API key: ").strip()
    
    if not api_key:
        print("Error: API key is required!")
        print("Get your API key at: https://app.roboflow.com/settings/api")
        exit(1)
    
    datasets = download_safety_datasets(api_key)
    
    print("\n" + "=" * 70)
    print("Download Summary")
    print("=" * 70)
    print(f"Total datasets downloaded: {len(datasets)}")
    for ds in datasets:
        print(f"\n{ds['name']}:")
        print(f"  COCO: {ds['coco_path']}")
        print(f"  YOLO: {ds['yolo_path']}")
    
    print("\n✓ All downloads complete!")
    print("\nNext steps:")
    print("1. Run training scripts for each model architecture")
    print("2. Evaluate models using the evaluation framework")
    print("3. Compare results")
