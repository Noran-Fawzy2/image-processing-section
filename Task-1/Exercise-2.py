import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage import data  # Used to create the cameraman image if it does not exist

# 1. Check if the image exists; create it if missing
if not os.path.exists("cameraman.png"):
    cv2.imwrite("cameraman.png", data.camera())

# 2. Define the image display helper function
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

# 3. Read the image in grayscale
gray = cv2.imread("cameraman.png", cv2.IMREAD_GRAYSCALE)

# 4. Exercise 2 Solutions using slicing only
central_quarter = gray[128:384, 128:384]  # Central quarter (middle 256x256)
flipped_h = gray[:, ::-1]  # Horizontal flip (mirror left-right)
flipped_v = gray[::-1, :]  # Vertical flip (upside-down)
transposed = gray.T  # Transpose (rows <-> columns)

# 5. Display results
show(
    [central_quarter, flipped_h, flipped_v, transposed],
    [
        "1. Central Quarter (256x256)",
        "2. Horizontal Flip",
        "3. Vertical Flip",
        "4. Transposed",
    ],
    cols=4,
    figsize=(16, 4),
)