import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage import data
if not os.path.exists("cameraman.png"):
    cv2.imwrite("cameraman.png", data.camera())
def levels_reduced(img, k):
    L = 2**k
    q = np.round(img.astype(np.float64) / 255 * (L - 1))
    return (q * 255 / (L - 1)).astype(np.uint8)
gray = cv2.imread("cameraman.png", cv2.IMREAD_GRAYSCALE)
ks = list(range(1, 8))
mses = []
psnrs = []
print("k |    MSE    |   PSNR (dB)")
print("-" * 27)
for k in ks:
    q = levels_reduced(gray, k)
    err = gray.astype(np.float64) - q.astype(np.float64)
    mse = np.mean(err**2)
    psnr = 10 * np.log10((255**2) / mse)
    mses.append(mse)
    psnrs.append(psnr)
    print(f"{k} | {mse:9.2f} | {psnr:8.2f} dB")
plt.figure(figsize=(7, 4.5))
plt.plot(ks, psnrs, "o-", color="crimson", linewidth=2, markersize=6)
plt.title("PSNR vs. Intensity Resolution (Bits per Pixel k)")
plt.xlabel("Bits per pixel (k)")
plt.ylabel("PSNR (dB)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.xticks(ks)
plt.tight_layout()
plt.show()