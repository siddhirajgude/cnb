import os
import glob
import numpy as np
from PIL import Image
from tqdm import tqdm

from skimage import color


def load_image(path):
    """Load image as RGB float image in range 0-1."""
    img = Image.open(path).convert("RGB")
    img = np.asarray(img).astype(np.float32) / 255.0
    return img


def reinhard_normalize(source, target):
    """
    Reinhard color normalization.

    source: source RGB image, values 0-1
    target: reference RGB image, values 0-1
    """

    # Convert RGB → LAB
    source_lab = color.rgb2lab(source)
    target_lab = color.rgb2lab(target)

    # Source statistics
    source_mean = np.mean(source_lab, axis=(0, 1))
    source_std = np.std(source_lab, axis=(0, 1))

    # Target statistics
    target_mean = np.mean(target_lab, axis=(0, 1))
    target_std = np.std(target_lab, axis=(0, 1))

    # Avoid division by zero
    source_std = np.maximum(source_std, 1e-6)

    # Normalize source
    normalized_lab = (
        (source_lab - source_mean)
        / source_std
    ) * target_std + target_mean

    # LAB → RGB
    normalized_rgb = color.lab2rgb(normalized_lab)

    # Keep valid range
    normalized_rgb = np.clip(normalized_rgb, 0, 1)

    return normalized_rgb


def save_image(image, output_path):
    """Save RGB image."""
    image_uint8 = (image * 255).astype(np.uint8)
    Image.fromarray(image_uint8).save(output_path, quality=95)


def main():

    source_dir = "data/raw/BCNB/paper_patches"

    output_dir = "data/processed/patches_color_normalization"

    reference_path = (
        "data/raw/BCNB/normalization_reference/reference.jpg"
    )

    os.makedirs(output_dir, exist_ok=True)

    # Find all available source images first
    image_paths = glob.glob(
        os.path.join(source_dir, "**", "*.jpg"),
        recursive=True
    )

    image_paths += glob.glob(
        os.path.join(source_dir, "**", "*.jpeg"),
        recursive=True
    )

    image_paths += glob.glob(
        os.path.join(source_dir, "**", "*.png"),
        recursive=True
    )

    print("Total images:", len(image_paths))

    if not os.path.exists(reference_path):
        print(f"Reference image not found at {reference_path}.")
        if image_paths:
            reference_path = image_paths[0]
            print(f"Falling back to using the first available image as reference: {reference_path}")
        else:
            raise FileNotFoundError(f"No reference image found and no source images available in {source_dir}")

    print("Loading reference image...")

    reference = load_image(reference_path)

    print("Reference image:", reference.shape)

    for img_path in tqdm(image_paths):

        # Preserve folder structure
        relative_path = os.path.relpath(
            img_path,
            source_dir
        )

        output_path = os.path.join(
            output_dir,
            relative_path
        )

        os.makedirs(
            os.path.dirname(output_path),
            exist_ok=True
        )

        try:

            # Load source image
            source = load_image(img_path)

            # Color normalization
            normalized = reinhard_normalize(
                source,
                reference
            )

            # Save result
            save_image(
                normalized,
                output_path
            )

        except Exception as e:

            print(
                f"Failed: {img_path} -> {e}"
            )

    print("\nColor normalization completed.")
    print("Output:", output_dir)


if __name__ == "__main__":
    main()