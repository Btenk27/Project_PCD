import numpy as np


# Menghitung jumlah piksel putih

def calculate_white_pixels(binary_image):
    white_pixels = np.sum(binary_image == 255)
    return white_pixels


# Menghitung persentase area objek

def calculate_area_percentage(binary_image):

    total_pixels = binary_image.shape[0] * binary_image.shape[1]

    white_pixels = calculate_white_pixels(binary_image)

    percentage = (white_pixels / total_pixels) * 100

    return percentage


# Menampilkan analisis sederhana

def analyze_segmentation(binary_image):

    white_pixels = calculate_white_pixels(binary_image)

    area_percentage = calculate_area_percentage(binary_image)

    print("\n===== HASIL ANALISIS =====")
    print(f"Jumlah piksel objek : {white_pixels}")
    print(f"Persentase area objek : {area_percentage:.2f}%")