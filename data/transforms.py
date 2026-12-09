"""Image conversion shared by web and dataset adapters."""
from PIL import Image
import numpy as np
import torch
def image_to_tensor(image: Image.Image, size: int = 32) -> torch.Tensor:
    array = np.asarray(image.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1))
