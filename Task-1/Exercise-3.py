import matplotlib.pyplot as plt
import numpy as np

# Helper display function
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

# 1. Base checkerboard (256x256 with 32x32 blocks)
idx = np.indices((256, 256)) // 32
synth = (((idx[0] + idx[1]) % 2) * 255).astype(np.uint8)

# 2. Draw gray disc (radius 64, intensity 128, centred at (128, 128))
x, y = np.ogrid[:256, :256]
mask = (x - 128) ** 2 + (y - 128) ** 2 <= 64**2
synth[mask] = 128

# Display image
show([synth], ["Synthetic Checkerboard with Gray Disc"], figsize=(5, 5))

# Print distinct intensity values
distinct_values = np.unique(synth)
print("Distinct intensity values in the image:", distinct_values)