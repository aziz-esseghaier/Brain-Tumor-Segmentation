import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import nibabel as nib
import io




# Helper to generate an overlay image for one slice
def get_overlay_figure(image, mask, slice_index):
    img_slice = image[:, :, slice_index]
    img_slice = (img_slice - img_slice.min()) / (img_slice.max() - img_slice.min())
    img_rgb = np.stack([img_slice]*3, axis=-1)

    mask_rgb = np.zeros_like(img_rgb)
    mask_rgb[mask[:, :, slice_index] == 2] = [0, 0, 1]  # Blue: WT
    mask_rgb[mask[:, :, slice_index] == 1] = [0, 1, 0]  # Green: TC
    mask_rgb[mask[:, :, slice_index] == 4] = [1, 0, 0]  # Red: ET

    overlay = np.clip((1 - 0.4) * img_rgb + 0.4 * mask_rgb, 0, 1)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(overlay)
    ax.axis("off")
    ax.set_title(f"Segmentation Overlay - Slice {slice_index}")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close(fig)
    return Image.open(buf)
