import torch
METHOD_LABELS = {
    "gray_box": "Gray box (baseline)",
    "dominant_color": "Dominant color",
    "gaussian_noise": "Gaussian noise",
    "rise": "RISE",
}
def load_resnet50(device: torch.device):
    from torchvision import models
    try:
        weights = models.ResNet50_Weights.IMAGENET1K_V1
    except AttributeError:
        weights = "IMAGENET1K_V1"
    model = models.resnet50(weights=weights).to(device)
    model.eval()
    return model, lambda x: model(x)
def get_imagenet_class_name(class_index: int) -> str:
    try:
        from torchvision.models import ResNet50_Weights
        meta = getattr(ResNet50_Weights.IMAGENET1K_V1, "meta", {})
        categories = meta.get("categories") if isinstance(meta, dict) else None
        if categories and len(categories) > class_index:
            return categories[class_index]
    except Exception:
        pass
    return f"class_{class_index}"
