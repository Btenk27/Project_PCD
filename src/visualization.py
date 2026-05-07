import matplotlib
matplotlib.use("TkAgg")

import cv2
import matplotlib.pyplot as plt

from pathlib import Path

# MENAMPILKAN SATU GAMBAR

def show_image(title, image, cmap='gray'):

    plt.figure(figsize=(6, 6))

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plt.imshow(image)
    else:
        plt.imshow(image, cmap=cmap)

    plt.title(title)
    plt.axis('off')

    plt.show()


# MENAMPILKAN SELURUH PIPELINE

def show_pipeline(
    original,
    gray,
    gaussian,
    threshold,
    morphology,
    watershed
):

    plt.figure(figsize=(15, 10))

    images = [
        original,
        gray,
        gaussian,
        threshold,
        morphology,
        watershed
    ]

    titles = [
        'Original Image',
        'Grayscale',
        'Gaussian Filter',
        'Otsu Threshold',
        'Morphology',
        'Watershed Result'
    ]

    for i in range(len(images)):

        plt.subplot(2, 3, i + 1)

        if len(images[i].shape) == 3:
            img = cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB)
            plt.imshow(img)
        else:
            plt.imshow(images[i], cmap='gray')

        plt.title(titles[i])
        plt.axis('off')

    plt.tight_layout()
    plt.show()



def save_image(output_path, image):

    # Membuat folder jika belum ada
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Simpan gambar
    cv2.imwrite(str(output_path), image)