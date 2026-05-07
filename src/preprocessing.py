import cv2


def load_image(path):
    image = cv2.imread(path)

    if image is None:
        raise ValueError(f"Gagal membaca gambar: {path}")

    return image


# Resize image
# agar ukuran seluruh citra konsisten

def resize_image(image, width=512, height=512):
    return cv2.resize(image, (width, height))


# Konversi ke grayscale

def convert_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# Gaussian filtering
# digunakan untuk mengurangi noise

def apply_gaussian(gray_image, kernel_size=(5, 5)):
    blurred = cv2.GaussianBlur(gray_image, kernel_size, 0)
    return blurred