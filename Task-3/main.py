import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Load an Image

image = cv2.imread("image.jpg")

if image is None:
    print("Error: Image not found")
    exit()

# Convert colored image to grayscale
if len(image.shape) == 3:
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
else:
    gray_image = image.copy()

print("Image loaded successfully")

# 2. Contrast Stretching

min_pixel = np.min(gray_image)
max_pixel = np.max(gray_image)

if max_pixel > min_pixel:
    contrast_image = (
        (gray_image.astype(np.float32) - min_pixel)
        * (255.0 / (max_pixel - min_pixel))
    )
    contrast_image = np.clip(contrast_image, 0, 255).astype(np.uint8)
else:
    contrast_image = gray_image.copy()

# 3. Intensity-Level Slicing

lower_limit = 100
upper_limit = 180

slicing_image = np.zeros_like(gray_image)

# Highlight pixels between 100 and 180
slicing_image[
    (gray_image >= lower_limit) &
    (gray_image <= upper_limit)
] = 255

# 4. Bit-Plane Slicing

# Extract Bit Plane 7 (Most Significant Bit)
bit_plane_7 = ((gray_image >> 7) & 1) * 255

# Extract Bit Plane 0 (Least Significant Bit)
bit_plane_0 = ((gray_image >> 0) & 1) * 255

bit_plane_7 = bit_plane_7.astype(np.uint8)
bit_plane_0 = bit_plane_0.astype(np.uint8)

# 5. Compare Results

plt.figure(figsize=(15, 10))

# Original Image
plt.subplot(2, 3, 1)
plt.imshow(gray_image, cmap='gray')
plt.title("Original Grayscale Image")
plt.axis("off")

# Contrast Stretching
plt.subplot(2, 3, 2)
plt.imshow(contrast_image, cmap='gray')
plt.title("Contrast Stretching")
plt.axis("off")

# Intensity-Level Slicing
plt.subplot(2, 3, 3)
plt.imshow(slicing_image, cmap='gray')
plt.title("Intensity-Level Slicing (100-180)")
plt.axis("off")

# Bit Plane 7
plt.subplot(2, 3, 4)
plt.imshow(bit_plane_7, cmap='gray')
plt.title("Bit Plane 7")
plt.axis("off")

# Bit Plane 0
plt.subplot(2, 3, 5)
plt.imshow(bit_plane_0, cmap='gray')
plt.title("Bit Plane 0")
plt.axis("off")

plt.tight_layout()

# Save results
plt.savefig("results.png", dpi=300)

# Display all images
plt.show()

# Explanation of Results

print("\n Results Explanation ")

print("""
1. Original Image:
   The original grayscale image used as input.

2. Contrast Stretching:
   Enhances image contrast by stretching pixel
   intensity values to the range 0-255.

3. Intensity-Level Slicing:
   Highlights pixels with intensity values
   between 100 and 180 in white.
   Other pixels appear black.

4. Bit Plane 7:
   Represents the most significant bit.
   It contains important brightness information.

5. Bit Plane 0:
   Represents the least significant bit.
   It contains fine details and noise information.
""")