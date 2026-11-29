import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Load Grayscale Image

img = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Image not found! Check the image name.")

print("Image Shape:", img.shape)
print("Minimum Pixel:", img.min())
print("Maximum Pixel:", img.max())

# 2. Show Function

def show(original, result, title):
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(original, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(result, cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

# 3. Add Salt and Pepper Noise

def add_salt_pepper_noise(image, amount=0.05):
    noisy = image.copy()
    total_pixels = image.size
    num_salt = int(total_pixels * amount / 2)
    num_pepper = int(total_pixels * amount / 2)
    np.random.seed(42)
    
    # Add Salt Noise
    rows = np.random.randint(0, image.shape[0], num_salt)
    cols = np.random.randint(0, image.shape[1], num_salt)
    noisy[rows, cols] = 255

    # Add Pepper Noise
    rows = np.random.randint(0, image.shape[0], num_pepper)
    cols = np.random.randint(0, image.shape[1], num_pepper)
    noisy[rows, cols] = 0
    return noisy

noisy_image = add_salt_pepper_noise(img)

show(img, noisy_image, "Salt and Pepper Noise")

# 4. Mean Filter
# Kernel Sizes: 3x3, 5x5, 9x9

mean_3 = cv2.blur(img, (3, 3))
mean_5 = cv2.blur(img, (5, 5))
mean_9 = cv2.blur(img, (9, 9))
show(img, mean_3, "Mean Filter 3x3")
show(img, mean_5, "Mean Filter 5x5")
show(img, mean_9, "Mean Filter 9x9")

# 5. Gaussian Filter
# Kernel: 9x9, Sigma = 1

gaussian = cv2.GaussianBlur(
    img,
    (9, 9),
    sigmaX=1
)
show(img, gaussian, "Gaussian Filter 9x9")

# 6. Median Filter
# Kernel: 3x3
# Applied to Noisy Image
median = cv2.medianBlur(noisy_image, 3)
show(img, median, "Median Filter 3x3")

# 7. Min and Max Filters
# Kernel: 3x3
# Applied to Noisy Image

kernel = np.ones((3, 3), np.uint8)

# Min Filter
min_filter = cv2.erode(noisy_image, kernel)

# Max Filter
max_filter = cv2.dilate(noisy_image, kernel)

show(img, min_filter, "Min Filter 3x3")
show(img, max_filter, "Max Filter 3x3")

# 8. Laplacian Filter
# Edges and Sharpened Image

laplacian = cv2.Laplacian(img, cv2.CV_64F)

# Display Edges
laplacian_edges = cv2.convertScaleAbs(laplacian)

# Sharpen the image
sharpened = np.clip(
    img.astype(np.float32) - laplacian,
    0,
    255
).astype(np.uint8)
show(img, laplacian_edges, "Laplacian Edges")
show(img, sharpened, "Laplacian Sharpened")

# 9. Sobel Filter
# Kernel Size: 3
# Both Directions

sobel_x = cv2.Sobel(
    img, cv2.CV_64F, 1, 0, ksize=3
)
sobel_y = cv2.Sobel(
    img, cv2.CV_64F, 0, 1, ksize=3
)
sobel_magnitude = cv2.magnitude(sobel_x, sobel_y)
sobel_result = cv2.convertScaleAbs(sobel_magnitude)
show(img, sobel_result, "Sobel X and Y Combined")

# 10. Prewitt Filter
# Both Directions Combined

prewitt_x_kernel = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]
], dtype=np.float32)

prewitt_y_kernel = np.array([
    [-1, -1, -1],
    [ 0,  0,  0],
    [ 1,  1,  1]
], dtype=np.float32)
prewitt_x = cv2.filter2D(
    img, cv2.CV_32F, prewitt_x_kernel
)
prewitt_y = cv2.filter2D(
    img, cv2.CV_32F, prewitt_y_kernel
)
prewitt_magnitude = cv2.magnitude(
    prewitt_x, prewitt_y
)
prewitt_result = cv2.convertScaleAbs(prewitt_magnitude)
show(img, prewitt_result, "Prewitt X and Y Combined")

# 11. PSNR Calculation

def calculate_psnr(original, processed):
    mse = np.mean(
        (original.astype(np.float64) -
         processed.astype(np.float64)) ** 2
    )
    if mse == 0:
        return float("inf")
    return 10 * np.log10((255 ** 2) / mse)

# Mean filter on noisy image for PSNR comparison
mean_noisy = cv2.blur(noisy_image, (3, 3))
psnr_noisy = calculate_psnr(img, noisy_image)
psnr_mean = calculate_psnr(img, mean_noisy)
psnr_median = calculate_psnr(img, median)

print("\n PSNR RESULTS ")
print(f"Noisy Image PSNR: {psnr_noisy:.2f} dB")
print(f"Mean Filter PSNR: {psnr_mean:.2f} dB")
print(f"Median Filter PSNR: {psnr_median:.2f} dB")

# 12. Save Results

cv2.imwrite("noisy_image.png", noisy_image)
cv2.imwrite("mean_3x3.png", mean_3)
cv2.imwrite("mean_5x5.png", mean_5)
cv2.imwrite("mean_9x9.png", mean_9)
cv2.imwrite("gaussian.png", gaussian)
cv2.imwrite("median.png", median)
cv2.imwrite("min_filter.png", min_filter)
cv2.imwrite("max_filter.png", max_filter)
cv2.imwrite("laplacian_edges.png", laplacian_edges)
cv2.imwrite("sharpened.png", sharpened)
cv2.imwrite("sobel.png", sobel_result)
cv2.imwrite("prewitt.png", prewitt_result)

print("\nAll results saved successfully")