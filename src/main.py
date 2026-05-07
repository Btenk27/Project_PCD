from pathlib import Path

from preprocessing import *
from segmentation import *
from watershed import *
from visualization import *
from evaluation import *

# ====================================
# BASE DIRECTORY
# ====================================

BASE_DIR = Path(__file__).resolve().parent.parent

# ====================================
# DATASET DIRECTORY
# ====================================

DATASET_DIR = BASE_DIR / "dataset"

# ====================================
# MENCARI SEMUA FILE GAMBAR
# ====================================

image_extensions = ["*.jpeg", "*.jpg", "*.png"]

image_paths = []

for ext in image_extensions:
    image_paths.extend(DATASET_DIR.rglob(ext))

# ====================================
# VALIDASI DATASET
# ====================================

if len(image_paths) == 0:
    raise ValueError("Tidak ada file gambar ditemukan dalam dataset!")

print(f"[INFO] Total gambar ditemukan: {len(image_paths)}")

# ====================================
# LOOP SELURUH GAMBAR
# ====================================

for image_path in image_paths:

    print("\\n===================================")
    print(f"[INFO] Memproses: {image_path.name}")
    print("===================================")

    # ====================================
    # PREPROCESSING
    # ====================================

    image = load_image(str(image_path))

    image = resize_image(image)

    gray = convert_grayscale(image)

    gaussian = apply_gaussian(gray)

    # ====================================
    # SEGMENTATION
    # ====================================

    threshold = apply_otsu(gaussian)

    morphology = apply_morphology(threshold)

    # ====================================
    # WATERSHED
    # ====================================

    watershed_result, markers = apply_watershed(
        image,
        morphology
    )

    # ====================================
    # VISUALIZATION
    # ====================================

    show_pipeline(
        image,
        gray,
        gaussian,
        threshold,
        morphology,
        watershed_result
    )

    # ====================================
    # EVALUATION
    # ====================================

    analyze_segmentation(morphology)

print("\\n[INFO] Seluruh proses selesai.")