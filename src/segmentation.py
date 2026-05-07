import cv2
import numpy as np


# Otsu Thresholding

def apply_otsu(gray_image):
    _, thresh = cv2.threshold(
        gray_image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return thresh


# Morphological operation
# untuk membersihkan noise

def apply_morphology(binary_image):
    kernel = np.ones((3, 3), np.uint8)

    opening = cv2.morphologyEx(
        binary_image,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2
    )

    closing = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    return closing