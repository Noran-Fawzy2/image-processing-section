import cv2
import numpy as np
import matplotlib.pyplot as plt
# R1: Load Grayscale Image
img = cv2.imread("cameraman.png", cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("Image cameraman.png not found")
img = img.astype(np.float64)
# R2: Add Gaussian Noise (sigma = 20)
np.random.seed(42)
noise = np.random.normal(0, 20, img.shape)
noisy_img = np.clip(img + noise, 0, 255)
# R3: Frequency Domain Low Pass Filters
rows, cols = img.shape
u = np.arange(rows) - rows // 2
v = np.arange(cols) - cols // 2
V, U = np.meshgrid(v, u)
D = np.sqrt(U**2 + V**2)
def ideal_low_pass(image, D0):
    H = np.zeros(image.shape)
    H[D <= D0] = 1
    F = np.fft.fftshift(np.fft.fft2(image))
    result = np.fft.ifft2(np.fft.ifftshift(F * H))
    return np.real(result)
def butterworth_low_pass(image, D0, n=2):
    H = 1 / (1 + (D / D0)**(2 * n))
    F = np.fft.fftshift(np.fft.fft2(image))
    result = np.fft.ifft2(np.fft.ifftshift(F * H))
    return np.real(result)
def gaussian_low_pass(image, D0):
    H = np.exp(-(D**2) / (2 * D0**2))
    F = np.fft.fftshift(np.fft.fft2(image))
    result = np.fft.ifft2(np.fft.ifftshift(F * H))
    return np.real(result)
# Apply all filters with D0 = 10, 30, 60
D0_values = [10, 30, 60]
filters = {
    "Ideal": ideal_low_pass,
    "Butterworth": butterworth_low_pass,
    "Gaussian": gaussian_low_pass
}
results = {}
for filter_name, filter_func in filters.items():
    for D0 in D0_values:
        if filter_name == "Butterworth":
            filtered = filter_func(noisy_img, D0, n=2)
        else:
            filtered = filter_func(noisy_img, D0)
        results[(filter_name, D0)] = np.clip(
            filtered, 0, 255
        )
# Display original and noisy images
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Original Image")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(noisy_img, cmap="gray")
plt.title("Noisy Image (sigma=20)")
plt.axis("off")
plt.tight_layout()
plt.show()
# Display 9 filtering results
plt.figure(figsize=(12, 10))
index = 1
for filter_name in filters:
    for D0 in D0_values:
        plt.subplot(3, 3, index)
        plt.imshow(
            results[(filter_name, D0)],
            cmap="gray"
        )
        plt.title(f"{filter_name}, D0={D0}")
        plt.axis("off")
        index += 1
plt.suptitle("Low Pass Filtering Results", fontsize=16)
plt.tight_layout()
plt.show()
# R4: Calculate PSNR
def calculate_psnr(original, filtered):
    mse = np.mean((original - filtered) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10((255 ** 2) / mse)
print("\nPSNR Comparison Table (dB)")
print("-" * 50)
best_psnr = -1
best_combination = None
best_image = None
print(f"{'Filter':<15}", end="")
for D0 in D0_values:
    print(f"{D0:<12}", end="")
print()
for filter_name in filters:
    print(f"{filter_name:<15}", end="")
    for D0 in D0_values:
        filtered = results[(filter_name, D0)]
        psnr = calculate_psnr(img, filtered)
        print(f"{psnr:<12.2f}", end="")
        if psnr > best_psnr:
            best_psnr = psnr
            best_combination = (filter_name, D0)
            best_image = filtered
    print()
print("-" * 50)
print("\nBest Combination:", best_combination)
print("Best PSNR:", round(best_psnr, 2), "dB")
# R5: Gaussian High Pass Sharpening
D0 = 30
k = 1.5
# Gaussian High Pass Filter
H_gaussian = np.exp(-(D**2) / (2 * D0**2))
H_high_pass = 1 - H_gaussian
def sharpen_image(image, H, k):
    F = np.fft.fftshift(np.fft.fft2(image))
    high_frequency = np.fft.ifft2(
        np.fft.ifftshift(F * H)
    )
    high_frequency = np.real(high_frequency)
    sharpened = image + k * high_frequency
    return np.clip(sharpened, 0, 255)
# Sharpen the best denoised image
sharpened_best = sharpen_image(
    best_image,
    H_high_pass,
    k
)
# Sharpen the noisy image directly
sharpened_noisy = sharpen_image(
    noisy_img,
    H_high_pass,
    k
)
# Display Before and After Sharpening
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.imshow(best_image, cmap="gray")
plt.title(f"Best Denoised: {best_combination}")
plt.axis("off")
plt.subplot(2, 2, 2)
plt.imshow(sharpened_best, cmap="gray")
plt.title("Sharpened Best Denoised Image")
plt.axis("off")
plt.subplot(2, 2, 3)
plt.imshow(noisy_img, cmap="gray")
plt.title("Noisy Image Before Sharpening")
plt.axis("off")
plt.subplot(2, 2, 4)
plt.imshow(sharpened_noisy, cmap="gray")
plt.title("Noisy Image After Sharpening")
plt.axis("off")
plt.suptitle(
    "Gaussian High Pass Sharpening (D0=30, k=1.5)",
    fontsize=15
)
plt.tight_layout()
plt.show()
print("\nTask 5 Completed Successfully")
