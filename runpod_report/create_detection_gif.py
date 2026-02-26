"""
Create animated GIF showcasing multiple detection results
"""

import os
import sys
from pathlib import Path
import random

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

def create_detection_gif():
    """Generate more detection images and create animated GIF"""
    
    print("\n" + "="*60)
    print("CREATING DETECTION GIF")
    print("="*60)
    
    # Check if ultralytics is available
    try:
        from ultralytics import YOLO
        import cv2
        from PIL import Image
        print("✅ Libraries available")
    except ImportError as e:
        print(f"❌ Missing library: {e}")
        return
    
    # Paths
    base_dir = Path(__file__).parent.parent
    dataset_dir = base_dir / "datasets" / "ppe_optimized"
    test_images_dir = dataset_dir / "test" / "images"
    output_dir = base_dir / "runpod_report" / "annotated_detections"
    output_dir.mkdir(exist_ok=True)
    
    # Load best model (YOLOv8n trained)
    model_path = base_dir / "outputs" / "yolo_ppe" / "train" / "weights" / "best.pt"
    if not model_path.exists():
        model_path = base_dir / "yolov8n.pt"
    
    print(f"📦 Loading model: {model_path.name}")
    model = YOLO(str(model_path))
    
    # Get more test images
    all_test_images = list(test_images_dir.glob("*.jpg"))
    print(f"📁 Found {len(all_test_images)} test images")
    
    # Select 15-20 diverse images
    num_images = min(20, len(all_test_images))
    selected_images = random.sample(all_test_images, num_images)
    print(f"🖼️ Selected {num_images} images for GIF")
    
    # Process all images
    print(f"\n{'='*60}")
    print("PROCESSING IMAGES")
    print(f"{'='*60}")
    
    processed_images = []
    
    for idx, img_path in enumerate(selected_images, 1):
        print(f"\rProcessing {idx}/{num_images}...", end="", flush=True)
        
        try:
            # Run inference
            results = model(str(img_path), conf=0.25, verbose=False)
            result = results[0]
            
            # Get annotated image
            annotated = result.plot()  # Returns numpy array with annotations
            
            # Convert BGR to RGB
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            pil_img = Image.fromarray(annotated_rgb)
            
            # Resize to consistent size for GIF (720p width)
            target_width = 720
            aspect_ratio = pil_img.height / pil_img.width
            target_height = int(target_width * aspect_ratio)
            pil_img = pil_img.resize((target_width, target_height), Image.Resampling.LANCZOS)
            
            # Add frame number and info overlay
            from PIL import ImageDraw, ImageFont
            draw = ImageDraw.Draw(pil_img)
            
            # Try to load font
            try:
                font = ImageFont.truetype("arial.ttf", 24)
                small_font = ImageFont.truetype("arial.ttf", 18)
            except:
                font = ImageFont.load_default()
                small_font = ImageFont.load_default()
            
            # Add semi-transparent overlay at top
            overlay = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            overlay_draw.rectangle([(0, 0), (pil_img.width, 80)], fill=(0, 0, 0, 160))
            pil_img = Image.alpha_composite(pil_img.convert('RGBA'), overlay).convert('RGB')
            
            draw = ImageDraw.Draw(pil_img)
            
            # Get detection info
            num_detections = len(result.boxes)
            
            # Add text
            title = f"YOLOv8n Detection | Frame {idx}/{num_images}"
            draw.text((15, 15), title, fill=(255, 255, 255), font=font)
            
            details = f"{num_detections} objects detected | 55.03% mAP@50 | Trained on A100"
            draw.text((15, 48), details, fill=(46, 204, 113), font=small_font)
            
            processed_images.append(pil_img)
            
        except Exception as e:
            print(f"\n❌ Error processing image {idx}: {e}")
    
    print(f"\n✅ Processed {len(processed_images)} images")
    
    # Create animated GIF
    print(f"\n{'='*60}")
    print("CREATING ANIMATED GIF")
    print(f"{'='*60}")
    
    if len(processed_images) < 2:
        print("❌ Need at least 2 images to create GIF")
        return
    
    # Save as GIF
    gif_path = output_dir / "detection_showcase.gif"
    
    print("🎬 Generating GIF...")
    print(f"   - Frames: {len(processed_images)}")
    print(f"   - Duration: {len(processed_images) * 0.8:.1f} seconds")
    print(f"   - Frame rate: 1.25 fps (800ms per frame)")
    
    processed_images[0].save(
        gif_path,
        save_all=True,
        append_images=processed_images[1:],
        duration=800,  # 800ms per frame
        loop=0,  # Loop forever
        optimize=True
    )
    
    file_size = gif_path.stat().st_size / (1024 * 1024)
    print(f"✅ GIF created: {gif_path.name}")
    print(f"   Size: {file_size:.2f} MB")
    
    # Create faster version (for social media)
    print(f"\n{'='*60}")
    print("CREATING FAST VERSION")
    print(f"{'='*60}")
    
    gif_fast_path = output_dir / "detection_showcase_fast.gif"
    
    print("🎬 Generating fast GIF...")
    print(f"   - Duration: {len(processed_images) * 0.5:.1f} seconds")
    print(f"   - Frame rate: 2 fps (500ms per frame)")
    
    processed_images[0].save(
        gif_fast_path,
        save_all=True,
        append_images=processed_images[1:],
        duration=500,  # 500ms per frame (faster)
        loop=0,
        optimize=True
    )
    
    file_size_fast = gif_fast_path.stat().st_size / (1024 * 1024)
    print(f"✅ Fast GIF created: {gif_fast_path.name}")
    print(f"   Size: {file_size_fast:.2f} MB")
    
    # Create LinkedIn-optimized version (smaller, square crop)
    print(f"\n{'='*60}")
    print("CREATING LINKEDIN-OPTIMIZED VERSION")
    print(f"{'='*60}")
    
    linkedin_images = []
    
    for img in processed_images:
        # Create square crop (1:1 ratio for LinkedIn)
        width, height = img.size
        
        # Center crop to square
        if width > height:
            left = (width - height) // 2
            square_img = img.crop((left, 0, left + height, height))
        else:
            top = (height - width) // 2
            square_img = img.crop((0, top, width, top + width))
        
        # Resize to 600x600 (good for LinkedIn)
        square_img = square_img.resize((600, 600), Image.Resampling.LANCZOS)
        linkedin_images.append(square_img)
    
    gif_linkedin_path = output_dir / "detection_showcase_linkedin.gif"
    
    print("🎬 Generating LinkedIn GIF...")
    print(f"   - Size: 600x600 (square)")
    print(f"   - Duration: {len(linkedin_images) * 0.6:.1f} seconds")
    print(f"   - Frame rate: 1.67 fps (600ms per frame)")
    
    linkedin_images[0].save(
        gif_linkedin_path,
        save_all=True,
        append_images=linkedin_images[1:],
        duration=600,
        loop=0,
        optimize=True
    )
    
    file_size_linkedin = gif_linkedin_path.stat().st_size / (1024 * 1024)
    print(f"✅ LinkedIn GIF created: {gif_linkedin_path.name}")
    print(f"   Size: {file_size_linkedin:.2f} MB")
    
    # Save individual frames (useful for debugging)
    frames_dir = output_dir / "gif_frames"
    frames_dir.mkdir(exist_ok=True)
    
    print(f"\n{'='*60}")
    print("SAVING INDIVIDUAL FRAMES")
    print(f"{'='*60}")
    
    for idx, img in enumerate(processed_images, 1):
        frame_path = frames_dir / f"frame_{idx:03d}.jpg"
        img.save(frame_path, quality=90)
    
    print(f"✅ Saved {len(processed_images)} frames to: {frames_dir.name}/")
    
    # Summary
    print(f"\n{'='*60}")
    print("GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"\n📁 Output directory: {output_dir}")
    print(f"\n📊 Generated files:")
    print(f"   1. detection_showcase.gif ({file_size:.2f} MB)")
    print(f"      - {len(processed_images)} frames")
    print(f"      - 800ms per frame (slower, detailed viewing)")
    print(f"      - Best for: Desktop viewing, presentations")
    print(f"\n   2. detection_showcase_fast.gif ({file_size_fast:.2f} MB)")
    print(f"      - {len(processed_images)} frames")
    print(f"      - 500ms per frame (faster, more dynamic)")
    print(f"      - Best for: Social media, attention-grabbing")
    print(f"\n   3. detection_showcase_linkedin.gif ({file_size_linkedin:.2f} MB)")
    print(f"      - {len(linkedin_images)} frames")
    print(f"      - 600x600 square (LinkedIn-optimized)")
    print(f"      - 600ms per frame")
    print(f"      - Best for: LinkedIn posts, mobile viewing")
    print(f"\n   4. Individual frames: {len(processed_images)} images in gif_frames/")
    
    print(f"\n✅ Ready for LinkedIn!")
    print(f"\n💡 Usage recommendations:")
    print(f"   - LinkedIn Post: Use detection_showcase_linkedin.gif")
    print(f"   - Twitter/X: Use detection_showcase_fast.gif")
    print(f"   - Presentation: Use detection_showcase.gif")
    print(f"   - Blog/Article: Any version works, or use individual frames")
    
    print(f"\n🎯 Next steps:")
    print(f"   1. Preview GIFs to select your favorite")
    print(f"   2. Upload to LinkedIn with your post text")
    print(f"   3. Watch the engagement roll in! 🚀")

if __name__ == "__main__":
    create_detection_gif()
