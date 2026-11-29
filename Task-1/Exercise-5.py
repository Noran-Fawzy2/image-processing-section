import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage import data

if not os.path.exists("cameraman.png"):
    cv2.imwrite("cameraman.png", data.camera())

def show(images, titles=None, cols=None, figsize=None):
    n = len(images)
    cols = cols or n
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=figsize or (4 * cols, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    titles = titles or [""] * n
    for ax, im, t in zip(axes, images, titles):
        if im.ndim == 2:
            ax.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        else:
            ax.imshow(im, interpolation="nearest")
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()

def levels_reduced(img, k):
    L = 2**k
    q = np.round(img.astype(np.float64) / 255 * (L - 1))
    return (q * 255 / (L - 1)).astype(np.uint8)

def levels_shift(img, k):
    return img >> (8 - k)

gray = cv2.imread("cameraman.png", cv2.IMREAD_GRAYSCALE)

shifted_k3 = levels_shift(gray, 3)
reduced_k3 = levels_reduced(gray, 3)

print("Max value of levels_reduced(gray, 3):", reduced_k3.max())
print("Max value of levels_shift(gray, 3)  :", shifted_k3.max())

shifted_fixed = ((shifted_k3.astype(np.float64) / 7) * 255).astype(np.uint8)

show(
    [reduced_k3, shifted_k3, shifted_fixed],
    ["levels_reduced (k=3)", "levels_shift (Dark)", "levels_shift (Rescaled)"],
    cols=3,
    figsize=(12, 4),
)