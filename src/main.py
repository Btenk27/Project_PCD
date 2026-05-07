from preprocessing import *
from segmentation import *
from watershed import *
from visualization import *
from evaluation import *


# ====================================
# PATH GAMBAR
# ====================================

image_path = '../dataset/NORMAL/normal1.jpeg'


# ====================================
# PREPROCESSING
# ====================================

print("[INFO] Membaca gambar...")
image = load_image(image_path)

print("[INFO] Resize gambar...")
image = resize_image(image)

print("[INFO] Convert grayscale...")
gray = convert_grayscale(image)

print("[INFO] Gaussian filtering...")
gaussian = apply_gaussian(gray)


# ====================================
# SEGMENTATION
# ====================================

print("[INFO] Otsu thresholding...")
threshold = apply_otsu(gaussian)

print("[INFO] Morphology operation...")
morphology = apply_morphology(threshold)


# ====================================
# WATERSHED
# ====================================

print("[INFO] Watershed segmentation...")
watershed_result, markers = apply_watershed(
    image,
    morphology
)


# ====================================
# VISUALIZATION
# ====================================

print("[INFO] Menampilkan hasil...")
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

print("\n[INFO] Program selesai.")