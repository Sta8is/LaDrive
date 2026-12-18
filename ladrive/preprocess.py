"""Image preprocessing shared by the NAVSIM feature builders and the closed-loop adapters (no NAVSIM import)."""
import numpy as np
import torch
from PIL import Image

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prep_image(image: np.ndarray, img_size) -> torch.Tensor:
    """uint8 [H, W, 3] -> ImageNet-normalised float [3, img_size[0], img_size[1]]."""
    im = Image.fromarray(image).resize((img_size[1], img_size[0]))                 # PIL takes (W, H)
    im = (np.asarray(im, dtype=np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(im).permute(2, 0, 1).contiguous()
