import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
script_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(script_dir, "results")
os.makedirs(output_dir, exist_ok=True)
image_path = os.path.join(script_dir, "medical_image.jpg")
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError(
        f"Could not load image at '{image_path}'. Check if the file exists and is in the correct folder."
    )
print("Image loaded successfully!")
print(f"Shape: {img.shape} | Min pixel: {img.min()} | Max pixel: {img.max()}")
# Formula: s = (L - 1) - r
negative_img = 255 - img
# Formula: s = c * log(1 + r)
img_float = img.astype(np.float64)
c = 255 / np.log(1 + np.max(img_float))
log_img = np.uint8(c * np.log(1 + img_float))
# Formula: s = 255 * (r / 255)^gamma
img_norm = img / 255.0
gamma_05_img = np.uint8(np.clip(255 * np.power(img_norm, 0.5), 0, 255))
gamma_20_img = np.uint8(np.clip(255 * np.power(img_norm, 2.0), 0, 255))
plt.figure(figsize=(15, 8))
titles = [
    "1. Original Image",
    "2. Negative Image",
    "3. Log Transformation",
    "4. Gamma = 0.5 (Brighter)",
    "5. Gamma = 2.0 (Darker)",
]
images = [img, negative_img, log_img, gamma_05_img, gamma_20_img]
for i in range(5):
    plt.subplot(2, 3, i + 1)
    plt.imshow(images[i], cmap="gray", vmin=0, vmax=255)
    plt.title(titles[i], fontsize=11)
    plt.axis("off")
plt.tight_layout()
plt.show()
cv2.imwrite(os.path.join(output_dir, "negative.jpg"), negative_img)
cv2.imwrite(os.path.join(output_dir, "log_transformed.jpg"), log_img)
cv2.imwrite(os.path.join(output_dir, "gamma_0_5.jpg"), gamma_05_img)
cv2.imwrite(os.path.join(output_dir, "gamma_2_0.jpg"), gamma_20_img)
print("All enhanced images have been saved to the 'results' folder.")