"""
========================================================
URDU CHARACTER PREPROCESSOR (SAFE OCR VERSION)
========================================================

Purpose:
--------
Ye script specially handwritten Urdu isolated characters
ke liye design ki gayi hai.

Features:
---------
✅ Background ko white-ish karta hai
✅ Horizontal shady lines reduce karta hai
✅ Character structure preserve karta hai
✅ Dots / Hamza / Maddah safe rakhta hai
✅ Same framing + same size output
✅ Aspect ratio preserve karta hai
✅ Soft grayscale output deta hai (BEST for CNN)

Recommended For:
----------------
- Urdu OCR
- CNN Character Classification
- Handwritten Urdu Dataset Cleaning

========================================================
INSTALL THESE LIBRARIES:
========================================================

pip install opencv-python numpy pillow

========================================================
"""

import cv2
import numpy as np
from pathlib import Path

# ======================================================
# CONFIGURATION
# ======================================================

INPUT_DIR = r"E:\mailScraping\ml_project\urdu"
OUTPUT_DIR = r"E:\mailScraping\ml_project\processed_urdu"

OUTPUT_SIZE = 128        # Final square image size
PADDING = 22             # Space around character
DEBUG = False            # True = save intermediate images

# ======================================================
# STEP 1 — BACKGROUND NORMALIZATION
# ======================================================

def normalize_background(gray):
    """
    Background ko smooth + white-ish karta hai
    WITHOUT damaging Urdu strokes.
    """

    # Large blur = estimate paper illumination
    background = cv2.GaussianBlur(gray, (51, 51), 0)

    # Divide normalization
    normalized = cv2.divide(gray, background, scale=255)

    # Light contrast improvement
    normalized = cv2.normalize(
        normalized,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return normalized


# ======================================================
# STEP 2 — SAFE CONTRAST ENHANCEMENT
# ======================================================

def enhance_character(gray):
    """
    Character ko darker aur clearer karta hai
    bina dots destroy kiye.
    """

    # CLAHE = safe local contrast enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Very light denoise
    enhanced = cv2.fastNlMeansDenoising(
        enhanced,
        None,
        h=4
    )

    return enhanced


# ======================================================
# STEP 3 — CHARACTER MASK
# ======================================================

def create_soft_mask(gray):
    """
    Sirf cropping ke liye mask banata hai.
    Final output grayscale hi rehega.
    """

    # OTSU threshold (SAFE)
    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Tiny cleanup ONLY
    kernel = np.ones((2, 2), np.uint8)

    thresh = cv2.morphologyEx(
        thresh,
        cv2.MORPH_OPEN,
        kernel
    )

    return thresh


# ======================================================
# STEP 4 — SMART CROP
# ======================================================

def smart_crop(original_gray, mask, padding=PADDING):
    """
    Character + dots ko safely crop karta hai.
    """

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return original_gray

    # Small noise ignore
    valid_contours = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # IMPORTANT:
        # dots ko remove nahi karna
        if area > 8:
            valid_contours.append(cnt)

    if len(valid_contours) == 0:
        return original_gray

    # Merge all contours
    x_min = 999999
    y_min = 999999
    x_max = 0
    y_max = 0

    for cnt in valid_contours:

        x, y, w, h = cv2.boundingRect(cnt)

        x_min = min(x_min, x)
        y_min = min(y_min, y)

        x_max = max(x_max, x + w)
        y_max = max(y_max, y + h)

    # Add padding
    h_img, w_img = original_gray.shape

    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)

    x_max = min(w_img, x_max + padding)
    y_max = min(h_img, y_max + padding)

    cropped = original_gray[y_min:y_max, x_min:x_max]

    return cropped


# ======================================================
# STEP 5 — RESIZE WITH ASPECT RATIO
# ======================================================

def resize_and_center(img, output_size=OUTPUT_SIZE):
    """
    Character ko center karta hai
    without distortion.
    """

    h, w = img.shape

    # White square canvas
    canvas = np.full(
        (output_size, output_size),
        255,
        dtype=np.uint8
    )

    # Preserve aspect ratio
    scale = min(
        (output_size - 20) / w,
        (output_size - 20) / h
    )

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        img,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # Center placement
    x_offset = (output_size - new_w) // 2
    y_offset = (output_size - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    return canvas


# ======================================================
# MAIN PREPROCESSING PIPELINE
# ======================================================

def preprocess_image(image_path):

    # Read image
    img = cv2.imread(str(image_path))

    if img is None:
        raise Exception("Image not found")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # STEP 1
    normalized = normalize_background(gray)

    # STEP 2
    enhanced = enhance_character(normalized)

    # STEP 3
    mask = create_soft_mask(enhanced)

    # STEP 4
    cropped = smart_crop(enhanced, mask)

    # STEP 5
    final = resize_and_center(cropped)

    return final


# ======================================================
# PROCESS ALL IMAGES
# ======================================================

def process_dataset():

    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)

    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

    images = []

    for ext in extensions:
        images.extend(input_dir.glob(f"*{ext}"))

    if len(images) == 0:
        print("❌ No images found.")
        return

    print("\n================================================")
    print("URDU DATASET PREPROCESSING STARTED")
    print("================================================")

    success = 0

    for idx, img_path in enumerate(images, start=1):

        try:

            final = preprocess_image(img_path)

            output_path = output_dir / f"{img_path.stem}.png"

            cv2.imwrite(str(output_path), final)

            print(f"[{idx}/{len(images)}] ✅ {img_path.name}")

            success += 1

        except Exception as e:

            print(f"[{idx}/{len(images)}] ❌ {img_path.name}")
            print("    ERROR:", e)

    print("\n================================================")
    print("PROCESSING COMPLETE")
    print("================================================")
    print(f"Successful: {success}/{len(images)}")
    print(f"Saved to: {OUTPUT_DIR}")
    print("================================================")


# ======================================================
# RUN
# ======================================================

if __name__ == "__main__":
    process_dataset()