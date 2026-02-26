"""
Download PPE Dataset to RunPod from Roboflow
Optimized for A100 GPU training
"""
import os
import sys
from pathlib import Path

def download_from_roboflow():
    """Download dataset directly from Roboflow"""
    print("="*70)
    print("Downloading PPE Dataset from Roboflow")
    print("="*70)
    print()
    
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Installing roboflow package...")
        os.system("pip install -q roboflow")
        from roboflow import Roboflow
    
    # Get API key from user
    api_key = input("Enter your Roboflow API key (or press Enter to skip): ").strip()
    
    if not api_key:
        print("\n⚠️  No API key provided.")
        print("\nTo get your Roboflow API key:")
        print("1. Go to: https://app.roboflow.com/")
        print("2. Sign up or log in")
        print("3. Go to Settings → API Key")
        print("4. Copy your API key")
        print("\nDataset URL: https://universe.roboflow.com/flowstate-gncph/reached-ppe-data-set-dnmor")
        print("\nAlternatively, upload your dataset manually via SCP.")
        return False
    
    print("\n✓ API key provided")
    print("\nDownloading dataset...")
    print("This may take 10-20 minutes depending on connection speed...")
    
    try:
        # Initialize Roboflow
        rf = Roboflow(api_key=api_key)
        
        # Access the project
        project = rf.workspace("flowstate-gncph").project("reached-ppe-data-set-dnmor")
        
        # Download dataset in YOLOv8 format
        dataset = project.version(1).download("yolov8", location="datasets/ppe_dataset")
        
        print("\n" + "="*70)
        print("Dataset Downloaded Successfully!")
        print("="*70)
        
        # Verify dataset
        dataset_path = Path("datasets/ppe_dataset")
        if dataset_path.exists():
            data_yaml = dataset_path / "data.yaml"
            if data_yaml.exists():
                print(f"\n✓ Dataset location: {dataset_path.absolute()}")
                print(f"✓ Data config: {data_yaml.absolute()}")
                
                # Count images
                train_images = len(list((dataset_path / "train" / "images").glob("*")))
                valid_images = len(list((dataset_path / "valid" / "images").glob("*")))
                test_images = len(list((dataset_path / "test" / "images").glob("*")))
                
                print(f"\n📊 Dataset Statistics:")
                print(f"   Train images: {train_images:,}")
                print(f"   Valid images: {valid_images:,}")
                print(f"   Test images: {test_images:,}")
                print(f"   Total: {train_images + valid_images + test_images:,}")
                
                # Display data.yaml content
                print(f"\n📄 Dataset Configuration:")
                with open(data_yaml, 'r') as f:
                    print(f.read())
                
                return True
        
        return False
        
    except Exception as e:
        print(f"\n❌ Error downloading dataset: {e}")
        print("\nPlease check:")
        print("- Your API key is correct")
        print("- You have internet connection")
        print("- The dataset URL is accessible")
        return False


def download_from_url():
    """Alternative: Download from direct URL if available"""
    print("="*70)
    print("Download from Direct URL")
    print("="*70)
    print()
    
    url = input("Enter dataset download URL (if you have one): ").strip()
    
    if not url:
        print("No URL provided.")
        return False
    
    print(f"\nDownloading from: {url}")
    
    import wget
    try:
        filename = wget.download(url)
        print(f"\n✓ Downloaded: {filename}")
        
        # Extract if zip
        if filename.endswith('.zip'):
            import zipfile
            print("Extracting...")
            with zipfile.ZipFile(filename, 'r') as zip_ref:
                zip_ref.extractall("datasets/ppe_dataset")
            print("✓ Extracted successfully")
            os.remove(filename)
            return True
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def check_existing_dataset():
    """Check if dataset already exists"""
    dataset_paths = [
        Path("datasets/ppe_dataset"),
        Path("datasets/ppe_optimized"),
        Path("/workspace/ppe_detection/datasets/ppe_dataset"),
    ]
    
    for path in dataset_paths:
        if path.exists() and (path / "data.yaml").exists():
            print(f"✓ Found existing dataset at: {path.absolute()}")
            
            # Count images
            train_images = len(list((path / "train" / "images").glob("*"))) if (path / "train" / "images").exists() else 0
            valid_images = len(list((path / "valid" / "images").glob("*"))) if (path / "valid" / "images").exists() else 0
            test_images = len(list((path / "test" / "images").glob("*"))) if (path / "test" / "images").exists() else 0
            
            if train_images > 0:
                print(f"   Train: {train_images:,} | Valid: {valid_images:,} | Test: {test_images:,}")
                return str(path.absolute())
    
    return None


def main():
    print("\n" + "="*70)
    print("PPE Dataset Download for RunPod A100")
    print("="*70)
    print()
    
    # Check if dataset already exists
    existing = check_existing_dataset()
    if existing:
        response = input("\nDataset already exists. Download again? (y/N): ").strip().lower()
        if response != 'y':
            print(f"\nUsing existing dataset: {existing}")
            return
    
    # Download options
    print("\nDownload Options:")
    print("1. Download from Roboflow (recommended)")
    print("2. Download from direct URL")
    print("3. Manual upload instructions")
    print("4. Skip (dataset already uploaded)")
    
    choice = input("\nSelect option (1-4): ").strip()
    
    if choice == "1":
        success = download_from_roboflow()
        if success:
            print("\n✅ Ready to start training!")
            print("\nNext step: python3 train_all_models_a100.py")
    
    elif choice == "2":
        success = download_from_url()
        if success:
            print("\n✅ Ready to start training!")
    
    elif choice == "3":
        print("\n" + "="*70)
        print("Manual Upload Instructions")
        print("="*70)
        print()
        print("From your local machine (Windows PowerShell):")
        print()
        print("1. Compress dataset:")
        print('   Compress-Archive -Path "d:\\vizura-research\\object_detection_comparison\\datasets\\ppe_dataset" -DestinationPath "ppe_dataset.zip"')
        print()
        print("2. Upload to RunPod:")
        print("   scp -P XXXXX -i ~/.ssh/id_ed25519 ppe_dataset.zip root@X.tcp.runpod.net:/workspace/ppe_detection/datasets/")
        print()
        print("3. On RunPod, extract:")
        print("   cd /workspace/ppe_detection/datasets")
        print("   unzip ppe_dataset.zip")
        print()
        print("Note: Replace XXXXX with your pod's SSH port")
        print("      Replace X.tcp.runpod.net with your pod's address")
        
    elif choice == "4":
        print("\n✓ Skipping download")
        existing = check_existing_dataset()
        if existing:
            print(f"Using: {existing}")
        else:
            print("⚠️  No dataset found. Please download or upload first.")
    
    else:
        print("Invalid option")


if __name__ == "__main__":
    main()
