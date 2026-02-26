"""
Create ultra-compact GIF with minimal file size (in KBs)
"""

from pathlib import Path
from PIL import Image
import re

def create_mini_gif():
    """Create very small GIF in KBs"""
    
    print("\n" + "="*60)
    print("CREATING ULTRA-COMPACT GIF (KILOBYTES)")
    print("="*60)
    
    # Paths
    frames_dir = Path(r"D:\vizura-research\object_detection_comparison\runpod_report\annotated_detections\gif_frames")
    output_dir = frames_dir.parent
    
    if not frames_dir.exists():
        print(f"❌ Folder not found: {frames_dir}")
        return
    
    # Get all image files
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(list(frames_dir.glob(ext)))
    
    if not image_files:
        print(f"❌ No images found")
        return
    
    # Sort files naturally
    def natural_sort_key(path):
        numbers = re.findall(r'\d+', path.stem)
        if numbers:
            return int(numbers[0])
        return 0
    
    image_files.sort(key=natural_sort_key)
    
    print(f"📁 Found {len(image_files)} images")
    
    # Create multiple ultra-compact versions
    versions = [
        {
            "name": "micro",
            "resolution": 200,
            "sample": 2,  # Use every 2nd frame
            "duration": 300,
            "colors": 64,
            "description": "Ultra-tiny (200x200, every 2nd frame)"
        },
        {
            "name": "tiny",
            "resolution": 240,
            "sample": 2,
            "duration": 400,
            "colors": 128,
            "description": "Very tiny (240x240, every 2nd frame)"
        },
        {
            "name": "mini",
            "resolution": 320,
            "sample": 1,  # Use every frame
            "duration": 500,
            "colors": 256,
            "description": "Mini (320x320, all frames)"
        },
    ]
    
    for version in versions:
        print(f"\n{'='*60}")
        print(f"Creating {version['name'].upper()} GIF")
        print(f"{'='*60}")
        
        # Sample frames
        sampled_files = image_files[::version['sample']]
        print(f"📊 Using {len(sampled_files)} frames (sampled every {version['sample']})")
        
        # Load and process images
        processed_images = []
        
        for img_path in sampled_files:
            try:
                img = Image.open(img_path)
                
                # Convert to RGB
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize to target resolution
                img = img.resize(
                    (version['resolution'], version['resolution']),
                    Image.Resampling.LANCZOS
                )
                
                # Reduce colors for smaller file size
                img = img.quantize(colors=version['colors'])
                
                processed_images.append(img)
                
            except Exception as e:
                print(f"   ⚠️ Skipping: {e}")
        
        if len(processed_images) < 2:
            print(f"❌ Need at least 2 images")
            continue
        
        print(f"✅ Processed {len(processed_images)} images")
        
        # Save GIF
        gif_path = output_dir / f"custom_showcase_{version['name']}.gif"
        
        print(f"\n🎬 Creating GIF...")
        print(f"   - Resolution: {version['resolution']}x{version['resolution']}")
        print(f"   - Duration: {len(processed_images) * version['duration'] / 1000:.1f}s")
        print(f"   - Speed: {version['duration']}ms/frame")
        print(f"   - Colors: {version['colors']}")
        
        processed_images[0].save(
            gif_path,
            save_all=True,
            append_images=processed_images[1:],
            duration=version['duration'],
            loop=0,
            optimize=True
        )
        
        file_size_kb = gif_path.stat().st_size / 1024
        file_size_mb = gif_path.stat().st_size / (1024 * 1024)
        
        if file_size_kb < 1024:
            print(f"✅ Saved: {gif_path.name}")
            print(f"   Size: {file_size_kb:.1f} KB")
        else:
            print(f"✅ Saved: {gif_path.name}")
            print(f"   Size: {file_size_mb:.2f} MB")
    
    # Create ultra-compressed version
    print(f"\n{'='*60}")
    print("CREATING ULTRA-COMPRESSED VERSION")
    print(f"{'='*60}")
    
    # Use only every 3rd frame
    sampled_files = image_files[::3]
    print(f"📊 Using {len(sampled_files)} frames (every 3rd frame)")
    
    processed_images = []
    
    for img_path in sampled_files:
        try:
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Very small resolution
            img = img.resize((160, 160), Image.Resampling.LANCZOS)
            
            # Reduce colors significantly
            img = img.quantize(colors=32)
            
            processed_images.append(img)
            
        except Exception as e:
            pass
    
    if len(processed_images) >= 2:
        gif_path = output_dir / "custom_showcase_ultra.gif"
        
        print(f"\n🎬 Creating ultra-compact GIF...")
        print(f"   - Resolution: 160x160")
        print(f"   - Colors: 32")
        print(f"   - Frame interval: Every 3rd frame")
        print(f"   - Duration: {len(processed_images) * 250 / 1000:.1f}s")
        
        processed_images[0].save(
            gif_path,
            save_all=True,
            append_images=processed_images[1:],
            duration=250,
            loop=0,
            optimize=True
        )
        
        file_size_kb = gif_path.stat().st_size / 1024
        print(f"✅ Saved: {gif_path.name}")
        print(f"   Size: {file_size_kb:.1f} KB ⭐")
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY - COMPACT GIFS")
    print(f"{'='*60}")
    
    all_gifs = list(output_dir.glob("custom_showcase_*.gif"))
    all_gifs.sort(key=lambda x: x.stat().st_size)
    
    print(f"\n📊 All GIFs (sorted by size):\n")
    for gif in all_gifs:
        size_kb = gif.stat().st_size / 1024
        size_mb = gif.stat().st_size / (1024 * 1024)
        
        if size_kb < 1024:
            print(f"   📦 {gif.name:40} | {size_kb:8.1f} KB")
        else:
            print(f"   📦 {gif.name:40} | {size_mb:8.2f} MB")
    
    print(f"\n✅ Smallest version: {all_gifs[0].name}")
    smallest_kb = all_gifs[0].stat().st_size / 1024
    print(f"   Size: {smallest_kb:.1f} KB")
    
    print(f"\n🎯 Perfect for:")
    print(f"   - Email attachments")
    print(f"   - Instant messaging")
    print(f"   - Fast loading on slow networks")
    print(f"   - Quick social media posts")

if __name__ == "__main__":
    create_mini_gif()
