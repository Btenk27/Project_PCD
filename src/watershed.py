import cv2
import numpy as np


# Watershed segmentation

def apply_watershed(original_image, binary_image):

    # Noise removal
    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(binary_image, kernel, iterations=3)

    # Transformasi jarak untuk menemukan foreground
    dist_transform = cv2.distanceTransform(binary_image, cv2.DIST_L2, 5)

    # Foreground
    _, sure_fg = cv2.threshold(
        dist_transform,
        0.3 * dist_transform.max(),
        255,
        0
    )

    sure_fg = np.uint8(sure_fg)

    # Unknown region
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Marker labeling
    _, markers = cv2.connectedComponents(sure_fg)

    markers = markers + 1

    markers[unknown == 255] = 0

    # Watershed
    watershed_result = cv2.watershed(original_image, markers)

    result_image = original_image.copy()

    # Boundary merah
    result_image[watershed_result == -1] = [0, 0, 255]

    return result_image, watershed_result