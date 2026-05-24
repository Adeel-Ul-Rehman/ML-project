"""
========================================================
DATASET LOADER FOR URDU OCR
========================================================

This script:
✅ Loads all images
✅ Removes numeric prefixes from labels
✅ Converts images to arrays
✅ Normalizes pixel values
✅ Encodes labels
✅ Splits dataset into:
    - Train
    - Validation
    - Test

========================================================
"""

import cv2
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ======================================================
# CONFIGURATION
# ======================================================

DATASET_DIR = r"E:\mailScraping\ml_project\augmented_dataset"

IMAGE_SIZE = 128

# ======================================================
# LOAD DATASET
# ======================================================

images = []
labels = []

dataset_path = Path(DATASET_DIR)

# Loop through all folders
for class_folder in sorted(dataset_path.iterdir()):

    # Ignore non-folders
    if not class_folder.is_dir():
        continue

    # --------------------------------------------------
    # REMOVE NUMERIC PREFIX
    # Example:
    # 1.alif -> alif
    # --------------------------------------------------

    folder_name = class_folder.name

    if "." in folder_name:
        label = folder_name.split(".", 1)[1]
    else:
        label = folder_name

    print(f"\nProcessing Label: {label}")

    # --------------------------------------------------
    # LOAD ALL IMAGES
    # --------------------------------------------------

    for image_path in class_folder.glob("*"):

        try:

            # Read grayscale image
            img = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE
            )

            if img is None:
                continue

            # Resize safety
            img = cv2.resize(
                img,
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            # Normalize pixels
            img = img.astype("float32") / 255.0

            # Add channel dimension
            # (128,128) -> (128,128,1)
            img = np.expand_dims(img, axis=-1)

            images.append(img)
            labels.append(label)

        except Exception as e:

            print(f"Error loading {image_path.name}")
            print(e)

# ======================================================
# CONVERT TO NUMPY ARRAYS
# ======================================================

X = np.array(images, dtype="float32")
y = np.array(labels)

print("\n================================================")
print("DATA LOADING COMPLETE")
print("================================================")

print("X Shape:", X.shape)
print("y Shape:", y.shape)

# ======================================================
# LABEL ENCODING
# ======================================================

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

# Show mapping
print("\n================================================")
print("LABEL ENCODING")
print("================================================")

for idx, label in enumerate(label_encoder.classes_):
    print(f"{idx} -> {label}")

# ======================================================
# TRAIN / TEST SPLIT
# ======================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y_encoded,
    test_size=0.30,
    stratify=y_encoded,
    random_state=42
)

# ======================================================
# VALIDATION / TEST SPLIT
# ======================================================

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)

# ======================================================
# FINAL INFO
# ======================================================

print("\n================================================")
print("DATASET SPLIT COMPLETE")
print("================================================")

print(f"Train Images      : {len(X_train)}")
print(f"Validation Images : {len(X_val)}")
print(f"Test Images       : {len(X_test)}")


np.save("X_train.npy", X_train)
np.save("X_val.npy", X_val)
np.save("X_test.npy", X_test)

np.save("y_train.npy", y_train)
np.save("y_val.npy", y_val)
np.save("y_test.npy", y_test)

print("\n================================================")
print("FINAL SHAPES")
print("================================================")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


print("\n================================================")
print("DATASET SAVED SUCCESSFULLY")
print("================================================")

print("\n================================================")
print("READY FOR CNN TRAINING")
print("================================================")