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

gray = cv2.imread("cameraman.png", cv2.IMREAD_GRAYSCALE)

# 1. Plain NumPy (Overflow / Wrap-around)
bright_np = gray + 100

# 2. cv2.add (Saturating addition)
bright_cv = cv2.add(gray, 100 * np.ones_like(gray))

# 3. Convert to int16, add, clip, convert back to uint8
bright_clip = np.clip(gray.astype(np.int16) + 100, 0, 255).astype(np.uint8)

show(
    [bright_np, bright_cv, bright_clip],
    ["1. Plain NumPy (+100)", "2. cv2.add (+100)", "3. Cast + Clip (+100)"],
    cols=3,
    figsize=(12, 4),
)

are_identical = np.array_equal(bright_cv, bright_clip)
print(f"Are Method 2 and Method 3 identical? {are_identical}")