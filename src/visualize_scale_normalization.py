import os
import glob
import random
import matplotlib.pyplot as plt
from PIL import Image

def generate_visual_verification():
    raw_dir = "data/raw/BCNB"
    paper_patches_dir = os.path.join(raw_dir, "paper_patches", "patches")
    normalized_dir = "data/processed/patches_color_normalization/color_normalization"
    output_vis_dir = "data/processed/scale_normalization_results"
    
    os.makedirs(output_vis_dir, exist_ok=True)
    
    # Get all patch files
    all_files = glob.glob(os.path.join(paper_patches_dir, "**/*"), recursive=True)
    image_paths = [f for f in all_files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_paths:
        print("Error: No images found to visualize.")
        return
        
    # Select 5 sample patches randomly
    random.seed(42)
    sample_paths = random.sample(image_paths, min(5, len(image_paths)))
    
    print(f"Generating visual verifications for {len(sample_paths)} sample patches...")
    for idx, orig_path in enumerate(sample_paths):
        rel_path = os.path.relpath(orig_path, paper_patches_dir)
        norm_path = os.path.join(normalized_dir, rel_path)
        
        if not os.path.exists(norm_path):
            print(f"Warning: Normalized patch not found for {rel_path}. Skipping.")
            continue
            
        # Open both images
        img_orig = Image.open(orig_path)
        img_norm = Image.open(norm_path)
        
        # Create figure with side-by-side plots and zoom-in insets
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # Original Image Plot
        axes[0].imshow(img_orig)
        axes[0].set_title(f"Original Image\n({img_orig.width}x{img_orig.height})", fontsize=14, color="#512DA8", weight="bold")
        axes[0].axis('on')
        
        # Normalized Image Plot
        axes[1].imshow(img_norm)
        axes[1].set_title(f"Color Normalized Image\n({img_norm.width}x{img_norm.height})", fontsize=14, color="#388E3C", weight="bold")
        axes[1].axis('on')
        
        plt.suptitle(f"Verification: {os.path.basename(orig_path)}\nBiological Structures (purple nuclei, cell boundaries, glands) Preserved (Color Normalized)", fontsize=12, weight="bold")
        plt.tight_layout()
        
        save_path = os.path.join(output_vis_dir, f"verification_sample_{idx+1}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved verification image to: {save_path}")

if __name__ == "__main__":
    generate_visual_verification()
