"""
Download and prepare a sample PPE dataset using direct dataset
"""
import os
import sys

# Setup environment
try:
    import pillow_heif
    sys.modules['pi_heif'] = pillow_heif
except:
    class MockModule:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    sys.modules['pi_heif'] = MockModule()

try:
    import pillow_avif
except:
    class MockModule:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    sys.modules['pillow_avif'] = MockModule()

from roboflow import Roboflow

api_key = "yJ6xocibbMSmXc9PUiZ4"

print("Testing Roboflow API connection...")
print(f"API Key: {api_key[:10]}...")

rf = Roboflow(api_key=api_key)

# Try to list workspaces or get a known public dataset
print("\nSearching for accessible PPE datasets...")

# Try the Hard Hat Workers dataset (this is a known public dataset)
try:
    print("\n1. Trying: Hard Hat Workers dataset...")
    workspace = rf.workspace("roboflow-100")
    print(f"   Workspace loaded: roboflow-100")
    
    # List available projects if possible
    try:
        project = workspace.project("hard-hat-workers")
        print(f"   Project found: hard-hat-workers")
        
        # Try version 1
        version = project.version(1)
        print(f"   Version 1 found")
        
        # Download dataset
        print(f"   Downloading...")
        dataset = version.download("yolov8", location="./datasets/hardhat_test")
        print(f"   ✓ SUCCESS!")
        print(f"   Location: {dataset.location}")
        
    except Exception as e:
        print(f"   Error with project: {str(e)[:80]}")
        
except Exception as e:
    print(f"   Error: {str(e)[:80]}")

# Try alternative approach - browse your own account
print("\n2. Trying: Your account datasets...")
try:
    # This will use your API key to access your own workspace
    workspace = rf.workspace()
    print(f"   Workspace loaded successfully")
    
    # Try to list projects (if API supports it)
    print(f"   Checking for available projects...")
    
except Exception as e:
    print(f"   Error: {str(e)[:80]}")

print("\nDone testing. Check output above for successful downloads.")
