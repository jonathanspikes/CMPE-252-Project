import torch
import torch.nn.functional as F
import numpy as np
from typing import Callable

from attribution_methods import normalize_imagenet


def _gaussian_blur_2d(image_batch: torch.Tensor, kernel_size: int = 15, sigma: float = 5.0) -> torch.Tensor:
    if kernel_size % 2 == 0:
        kernel_size += 1
    padding_size = kernel_size // 2
    kernel_coords = torch.arange(kernel_size, device=image_batch.device, dtype=image_batch.dtype) - padding_size
    kernel_1d = torch.exp(-(kernel_coords ** 2) / (2 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_1d = kernel_1d.view(1, 1, -1).expand(3, 1, -1).reshape(3, 1, 1, kernel_size)
    kernel_1d_t = kernel_1d.permute(0, 1, 3, 2)
    image_batch = F.pad(image_batch, (padding_size,) * 4, mode="reflect")
    image_batch = F.conv2d(image_batch, kernel_1d, padding=0, groups=3)
    image_batch = F.conv2d(image_batch, kernel_1d_t, padding=0, groups=3)
    return image_batch


def _auc_along_saliency(model: Callable[[torch.Tensor], torch.Tensor], image: torch.Tensor, saliency: np.ndarray, target_class: int, device: torch.device, num_steps: int, insertion: bool) -> float:
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = image.to(device)
    if image.shape[2] != 224 or image.shape[3] != 224:
        image = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
    blurred = _gaussian_blur_2d(image).clamp(0.0, 1.0)
    order = np.argsort(saliency.ravel())[::-1]
    n_pixels = 224 * 224
    fractions = np.linspace(0, 1, num_steps + 1)[1:]
    probs = []
    for frac in fractions:
        n = int(round(frac * n_pixels))
        mask_flat = np.zeros(n_pixels, dtype=np.float32) if insertion else np.ones(n_pixels, dtype=np.float32)
        mask_flat[order[:n]] = 1.0 if insertion else 0.0
        mask = torch.from_numpy(mask_flat.reshape(1, 1, 224, 224)).to(device=device, dtype=image.dtype)
        if insertion:
            blended = blurred + (image - blurred) * mask
        else:
            blended = image * mask + blurred * (1 - mask)
        with torch.no_grad():
            logits = model(normalize_imagenet(blended))
            probs.append(F.softmax(logits, dim=1)[0, target_class].item())
    return float(np.trapz(np.array(probs), fractions))


def insertion_auc(model, image, saliency, target_class, device, num_steps=100):
    return _auc_along_saliency(model, image, saliency, target_class, device, num_steps, insertion=True)


def deletion_auc(model, image, saliency, target_class, device, num_steps=100):
    return _auc_along_saliency(model, image, saliency, target_class, device, num_steps, insertion=False)
