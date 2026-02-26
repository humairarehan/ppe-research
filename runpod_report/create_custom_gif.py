"""
Create animated GIF from images in gif_frames folder
"""

from pathlib import Path
from PIL import Image
import re

def create_gif_from_folder():
    """Create GIF from images in gif_frames folder"""
    
    print("\n" + "="*60)
    print("CREATING GIF FROM YOUR IMAGES")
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
        print(f"❌ No images found in {frames_dir}")
        return
    
    print(f"📁 Found {len(image_files)} images")
    
    # Sort files naturally (frame_001, frame_002, etc.)
    def natural_sort_key(path):
        # Extract numbers from filename
        numbers = re.findall(r'\d+', path.stem)
        if numbers:
            return int(numbers[0])
        return 0
    
    image_files.sort(key=natural_sort_key)
    
    print(f"\n📋 Image order:")
    for idx, img in enumerate(image_files[:5], 1):
        print(f"   {idx}. {img.name}")
    if len(image_files) > 5:
        print(f"   ... and {len(image_files) - 5} more")
    
    # Load and process images
    print(f"\n🎨 Processing images...")
    processed_images = []
    
    for img_path in image_files:
        try:
            img = Image.open(img_path)
            
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize to consistent dimensions (important for GIF)
            # Use the first image size as reference
            if not processed_images:
                target_size = img.size
                print(f"   Target size: {target_size[0]}x{target_size[1]}")
            else:
                if img.size != target_size:
                    img = img.resize(target_size, Image.Resampling.LANCZOS)
            
            processed_images.append(img)
            
        except Exception as e:
            print(f"   ⚠️ Skipping {img_path.name}: {e}")
    
    print(f"✅ Processed {len(processed_images)} images")
    
    if len(processed_images) < 2:
        print("❌ Need at least 2 images to create GIF")
        return
    
    # Create multiple GIF versions
    print(f"\n{'='*60}")
    print("CREATING ANIMATED GIFS")
    print(f"{'='*60}")
    
    # Version 1: Standard speed
    gif_path = output_dir / "custom_showcase.gif"
    duration = 800  # ms per frame
    
    print(f"\n🎬 Creating standard GIF...")
    print(f"   - Frames: {len(processed_images)}")
    print(f"   - Duration: {len(processed_images) * duration / 1000:.1f} seconds")
    print(f"   - Speed: {duration}ms per frame")
    
    processed_images[0].save(
        gif_path,
        save_all=True,
        append_images=processed_images[1:],
        duration=duration,
        loop=0,
        optimize=True
    )
    
    file_size = gif_path.stat().st_size / (1024 * 1024)
    print(f"✅ Saved: {gif_path.name} ({file_size:.2f} MB)")
    
    # Version 2: Fast version
    gif_fast_path = output_dir / "custom_showcase_fast.gif"
    duration_fast = 500
    
    print(f"\n🎬 Creating fast GIF...")
    print(f"   - Duration: {len(processed_images) * duration_fast / 1000:.1f} seconds")
    print(f"   - Speed: {duration_fast}ms per frame")
    
    processed_images[0].save(
        gif_fast_path,
        save_all=True,
        append_images=processed_images[1:],
        duration=duration_fast,
        loop=0,
        optimize=True
    )
    
    file_size_fast = gif_fast_path.stat().st_size / (1024 * 1024)
    print(f"✅ Saved: {gif_fast_path.name} ({file_size_fast:.2f} MB)")
    
    # Version 3: LinkedIn square version
    print(f"\n🎬 Creating LinkedIn-optimized GIF...")
    
    linkedin_images = []
    for img in processed_images:
        # Create square crop (1:1 ratio)
        width, height = img.size
        
        # Center crop to square
        if width > height:
            left = (width - height) // 2
            square_img = img.crop((left, 0, left + height, height))
        else:
            top = (height - width) // 2
            square_img = img.crop((0, top, width, top + width))
        
        # Resize to 600x600 (LinkedIn-friendly)
        square_img = square_img.resize((600, 600), Image.Resampling.LANCZOS)
        linkedin_images.append(square_img)
    
    gif_linkedin_path = output_dir / "custom_showcase_linkedin.gif"
    duration_linkedin = 600
    
    print(f"   - Size: 600x600 (square)")
    print(f"   - Duration: {len(linkedin_images) * duration_linkedin / 1000:.1f} seconds")
    print(f"   - Speed: {duration_linkedin}ms per frame")
    
    linkedin_images[0].save(
        gif_linkedin_path,
        save_all=True,
        append_images=linkedin_images[1:],
        duration=duration_linkedin,
        loop=0,
        optimize=True
    )
    
    file_size_linkedin = gif_linkedin_path.stat().st_size / (1024 * 1024)
    print(f"✅ Saved: {gif_linkedin_path.name} ({file_size_linkedin:.2f} MB)")
    
    # Version 4: Slow version (for detailed viewing)
    gif_slow_path = output_dir / "custom_showcase_slow.gif"
    duration_slow = 1200
    
    print(f"\n🎬 Creating slow GIF (detailed viewing)...")
    print(f"   - Duration: {len(processed_images) * duration_slow / 1000:.1f} seconds")
    print(f"   - Speed: {duration_slow}ms per frame")
    
    processed_images[0].save(
        gif_slow_path,
        save_all=True,
        append_images=processed_images[1:],
        duration=duration_slow,
        loop=0,
        optimize=True
    )
    
    file_size_slow = gif_slow_path.stat().st_size / (1024 * 1024)
    print(f"✅ Saved: {gif_slow_path.name} ({file_size_slow:.2f} MB)")
    
    # Summary
    print(f"\n{'='*60}")
    print("GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"\n📁 Output directory: {output_dir}")
    print(f"\n📊 Generated 4 GIF versions:")
    print(f"\n   1. custom_showcase.gif ({file_size:.2f} MB)")
    print(f"      - Standard speed (800ms/frame)")
    print(f"      - Best for: General use")
    
    print(f"\n   2. custom_showcase_fast.gif ({file_size_fast:.2f} MB)")
    print(f"      - Fast speed (500ms/frame)")
    print(f"      - Best for: Social media, attention-grabbing")
    
    print(f"\n   3. custom_showcase_linkedin.gif ({file_size_linkedin:.2f} MB) ⭐")
    print(f"      - Square 600x600 (LinkedIn-optimized)")
    print(f"      - Best for: LinkedIn posts, mobile")
    
    print(f"\n   4. custom_showcase_slow.gif ({file_size_slow:.2f} MB)")
    print(f"      - Slow speed (1200ms/frame)")
    print(f"      - Best for: Presentations, detailed analysis")
    
    print(f"\n✅ All GIFs ready to use! 🚀")

if __name__ == "__main__":
    create_gif_from_folder()
