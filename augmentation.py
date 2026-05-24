"""
========================================================
URDU DATASET AUGMENTATION PIPELINE
========================================================

Purpose:
--------
Ye script:
✅ processed_urdu folder se images uthata hai
✅ Har Urdu character ka separate folder banata hai
✅ Har image ki realistic augmentation karta hai
✅ Total 100 images per character generate karta hai
✅ Original image bhi include hoti hai
✅ CNN-friendly healthy dataset banata hai

========================================================
INSTALL REQUIRED LIBRARIES
========================================================

pip install opencv-python numpy albumentations pillow tqdm

========================================================
FOLDER STRUCTURE
========================================================

INPUT:
processed_urdu/
    چ.png
    ج.png
    ح.png

OUTPUT:
augmented_dataset/
    چ/
        چ_000.png   <- original
        چ_001.png
        ...
        چ_099.png

    ج/
    ح/

========================================================
"""

import cv2
import numpy as np
from pathlib import Path
import albumentations as A
from tqdm import tqdm
import random

# ======================================================
# CONFIGURATION
# ======================================================

INPUT_DIR = r"E:\mailScraping\ml_project\processed_urdu"
OUTPUT_DIR = r"E:\mailScraping\ml_project\augmented_dataset"

TOTAL_IMAGES_PER_CLASS = 100
IMAGE_SIZE = 128

# ======================================================
# SAFE URDU AUGMENTATION PIPELINE
# ======================================================

augment_pipeline = A.Compose([

    # --------------------------------------------------
    # SMALL ROTATION
    # --------------------------------------------------
    A.Rotate(
        limit=5,
        border_mode=cv2.BORDER_CONSTANT,
        value=255,
        p=0.8
    ),

    # --------------------------------------------------
    # SMALL SCALING + TRANSLATION
    # --------------------------------------------------
    A.Affine(
        scale=(0.95, 1.05),
        translate_percent=(-0.03, 0.03),
        rotate=0,
        shear=(-2, 2),
        cval=255,
        p=0.9
    ),

    # --------------------------------------------------
    # BRIGHTNESS / CONTRAST
    # --------------------------------------------------
    A.RandomBrightnessContrast(
        brightness_limit=0.08,
        contrast_limit=0.08,
        p=0.5
    ),

    # --------------------------------------------------
    # VERY LIGHT BLUR
    # --------------------------------------------------
    A.OneOf([

        A.GaussianBlur(
            blur_limit=(3, 3),
            p=1.0
        ),

        A.MotionBlur(
            blur_limit=3,
            p=1.0
        )

    ], p=0.25),

    # --------------------------------------------------
    # VERY LIGHT NOISE
    # --------------------------------------------------
    A.GaussNoise(
        var_limit=(5.0, 15.0),
        p=0.2
    ),

], p=1.0)

# ======================================================
# READ IMAGE
# ======================================================

def read_grayscale(image_path):

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise Exception(f"Cannot read image: {image_path}")

    return img

# ======================================================
# SAVE IMAGE
# ======================================================

def save_image(path, image):

    cv2.imwrite(
        str(path),
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )

# ======================================================
# CREATE AUGMENTATIONS
# ======================================================

def generate_augmentations(image, total_needed):

    augmented_images = []

    for _ in range(total_needed):

        transformed = augment_pipeline(image=image)

        aug_img = transformed["image"]

        # Ensure uint8
        aug_img = np.clip(aug_img, 0, 255).astype(np.uint8)

        augmented_images.append(aug_img)

    return augmented_images

# ======================================================
# PROCESS SINGLE CHARACTER
# ======================================================

def process_character(image_path):

    char_name = image_path.stem

    print(f"\n📌 Processing Character: {char_name}")

    # Create output folder
    char_output_dir = Path(OUTPUT_DIR) / char_name
    char_output_dir.mkdir(parents=True, exist_ok=True)

    # Read original image
    original = read_grayscale(image_path)

    # --------------------------------------------------
    # SAVE ORIGINAL IMAGE
    # --------------------------------------------------

    original_name = f"{char_name}_000.png"

    save_image(
        char_output_dir / original_name,
        original
    )

    # --------------------------------------------------
    # GENERATE AUGMENTATIONS
    # --------------------------------------------------

    augment_count = TOTAL_IMAGES_PER_CLASS - 1

    augmented_images = generate_augmentations(
        original,
        augment_count
    )

    # --------------------------------------------------
    # SAVE AUGMENTED IMAGES
    # --------------------------------------------------

    for idx, img in enumerate(augmented_images, start=1):

        filename = f"{char_name}_{idx:03d}.png"

        save_image(
            char_output_dir / filename,
            img
        )

    print(f"   ✅ Total Images Created: {TOTAL_IMAGES_PER_CLASS}")

# ======================================================
# MAIN FUNCTION
# ======================================================

def main():

    input_dir = Path(INPUT_DIR)

    if not input_dir.exists():
        print("❌ Input folder not found.")
        return

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    image_extensions = [".png", ".jpg", ".jpeg", ".bmp", ".webp"]

    image_files = []

    for ext in image_extensions:
        image_files.extend(input_dir.glob(f"*{ext}"))

    if len(image_files) == 0:
        print("❌ No images found.")
        return

    print("\n================================================")
    print("URDU DATASET AUGMENTATION STARTED")
    print("================================================")

    print(f"📁 Input Folder : {INPUT_DIR}")
    print(f"📂 Output Folder: {OUTPUT_DIR}")
    print(f"🔢 Classes Found: {len(image_files)}")
    print(f"🖼️ Images/Class : {TOTAL_IMAGES_PER_CLASS}")

    total_images = len(image_files) * TOTAL_IMAGES_PER_CLASS

    print(f"📦 Total Dataset : {total_images} images")

    print("================================================")

    # --------------------------------------------------
    # PROCESS ALL IMAGES
    # --------------------------------------------------

    for image_path in tqdm(sorted(image_files)):

        try:
            process_character(image_path)

        except Exception as e:

            print(f"\n❌ Error processing {image_path.name}")
            print("ERROR:", e)

    print("\n================================================")
    print("✅ DATASET CREATION COMPLETE")
    print("================================================")
    print(f"📂 Saved to: {OUTPUT_DIR}")
    print("================================================")

# ======================================================
# RUN
# ======================================================

if __name__ == "__main__":
    main()