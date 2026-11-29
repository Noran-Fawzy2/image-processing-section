import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage import data 

if not os.path.exists("astronaut.png"):
    cv2.imwrite("astronaut.png", cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR))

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

def reduce_resolution(img, f):
   
    subsampled = img[::f, ::f]
    
    replicated = np.repeat(np.repeat(subsampled, f, axis=0), f, axis=1)
    return replicated

bgr = cv2.imread("astronaut.png")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

factors = [1, 4, 8, 16]
res_images = [reduce_resolution(rgb, f) for f in factors]
titles = [f"f = {f} ({rgb.shape[0]//f}x{rgb.shape[1]//f})" for f in factors]

show(res_images, titles, cols=4, figsize=(16, 4))