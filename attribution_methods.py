import torch
import torch.nn.functional as F
import numpy as np
from typing import Callable

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_imagenet(image_tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=image_tensor.device, dtype=image_tensor.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=image_tensor.device, dtype=image_tensor.dtype).view(1, 3, 1, 1)
    return (image_tensor - mean) / std


def _forward_logits(model: Callable, image: torch.Tensor, device: torch.device) -> torch.Tensor:
    return model(normalize_imagenet(image.to(device)))


def _prep_image(image: torch.Tensor, device: torch.device) -> torch.Tensor:
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = image.to(device)
    if image.shape[2] != 224 or image.shape[3] != 224:
        image = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
    return image


def _occlusion_saliency(model: Callable, image: torch.Tensor, target_class: int, device: torch.device, patch_size: int, stride: int, get_patch: Callable[[], torch.Tensor]) -> np.ndarray:
    image = _prep_image(image, device)
    with torch.no_grad():
        baseline_prob = F.softmax(_forward_logits(model, image, device), dim=1)[0, target_class].item()
    num_rows = (224 - patch_size) // stride + 1
    num_cols = (224 - patch_size) // stride + 1
    grid = np.zeros((num_rows, num_cols), dtype=np.float32)
    with torch.no_grad():
        for row in range(num_rows):
            for col in range(num_cols):
                top, left = row * stride, col * stride
                occluded = image.clone()
                occluded[:, :, top : top + patch_size, left : left + patch_size] = get_patch()
                prob = F.softmax(_forward_logits(model, occluded, device), dim=1)[0, target_class].item()
                grid[row, col] = baseline_prob - prob
    return _grid_to_saliency(grid, patch_size, stride, 224, 224)


def gray_box_occlusion(model, image, target_class, patch_size=56, stride=14, gray_value=0.5, device=None):
    device = device or (next(model.parameters()).device if hasattr(model, "parameters") else image.device)
    image = _prep_image(image, device)
    patch = torch.full((1, 3, patch_size, patch_size), gray_value, device=device, dtype=image.dtype)
    return _occlusion_saliency(model, image, target_class, device, patch_size, stride, lambda: patch)


def dominant_color_occlusion(model, image, target_class, patch_size=56, stride=14, device=None):
    device = device or (next(model.parameters()).device if hasattr(model, "parameters") else image.device)
    image = _prep_image(image, device)
    dom = image[0].reshape(3, -1).median(dim=1).values.view(1, 3, 1, 1).expand(1, 3, patch_size, patch_size)
    return _occlusion_saliency(model, image, target_class, device, patch_size, stride, lambda: dom)


def gaussian_noise_occlusion(model, image, target_class, patch_size=56, stride=14, sigma=0.2, device=None):
    device = device or (next(model.parameters()).device if hasattr(model, "parameters") else image.device)
    image = _prep_image(image, device)
    def get_patch():
        p = torch.randn(1, 3, patch_size, patch_size, device=device, dtype=image.dtype) * sigma + 0.5
        return p.clamp(0.0, 1.0)
    return _occlusion_saliency(model, image, target_class, device, patch_size, stride, get_patch)


def rise_attribution(model, image, target_class, num_masks=4000, mask_res=8, device=None, batch_size=64):
    device = device or (next(model.parameters()).device if hasattr(model, "parameters") else image.device)
    image = _prep_image(image, device)
    masks = F.interpolate(
        (torch.rand(num_masks, 1, mask_res, mask_res, device=device) > 0.5).float(),
        size=(224, 224), mode="nearest"
    )
    acc = torch.zeros(1, 1, 224, 224, device=device, dtype=image.dtype)
    if hasattr(model, "eval"):
        model.eval()
    with torch.no_grad():
        for i in range(0, num_masks, batch_size):
            batch = masks[i : i + batch_size]
            logits = _forward_logits(model, image * batch, device)
            probs = F.softmax(logits, dim=1)[:, target_class]
            for j in range(len(batch)):
                acc += probs[j].item() * batch[j : j + 1]
    saliency = acc.squeeze().cpu().numpy().astype(np.float32)
    if saliency.max() > saliency.min():
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min())
    return saliency


def _grid_to_saliency(grid: np.ndarray, patch_size: int, stride: int, height: int, width: int) -> np.ndarray:
    saliency = np.zeros((height, width), dtype=np.float32)
    for row in range(grid.shape[0]):
        for col in range(grid.shape[1]):
            top, left = row * stride, col * stride
            saliency[top : min(top + patch_size, height), left : min(left + patch_size, width)] = grid[row, col]
    return saliency
