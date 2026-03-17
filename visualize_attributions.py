import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import METHOD_LABELS, load_resnet50
from attribution_methods import (
    normalize_imagenet,
    gray_box_occlusion,
    dominant_color_occlusion,
    gaussian_noise_occlusion,
    rise_attribution,
)
from evaluation import insertion_auc, deletion_auc


def load_image(path: str, device: torch.device) -> torch.Tensor:
    from PIL import Image
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False).to(device)


def _overlay_heatmap(image_np: np.ndarray, saliency: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    import matplotlib as mpl
    s = np.zeros_like(saliency) if saliency.min() == saliency.max() else (saliency - saliency.min()) / (saliency.max() - saliency.min())
    cmap = mpl.colormaps.get_cmap("jet") if hasattr(mpl, "colormaps") else mpl.cm.get_cmap("jet")
    heat = cmap(s)[:, :, :3]
    return (np.clip((1 - alpha) * image_np + alpha * heat, 0, 1) * 255).astype(np.uint8)


def save_attribution_figure(image: torch.Tensor, saliency_maps: dict, out_path: Path, title_prefix: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if image.dim() == 4:
        image = image[0]
    img = np.clip(image.cpu().permute(1, 2, 0).numpy(), 0, 1)
    n = len(saliency_maps)
    fig, axes = plt.subplots(1, 1 + n, figsize=(4 * (1 + n), 4))
    axes[0].imshow(img)
    axes[0].set_title(title_prefix or "Input")
    axes[0].axis("off")
    for i, (name, saliency) in enumerate(saliency_maps.items()):
        axes[i + 1].imshow(_overlay_heatmap(img, saliency) / 255.0)
        axes[i + 1].set_title(METHOD_LABELS.get(name, name).replace(" (baseline)", ""))
        axes[i + 1].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize attribution heatmaps")
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--rise_masks", type=int, default=500, help="RISE number of masks")
    parser.add_argument("--eval_steps", type=int, default=50, help="Steps for Insertion/Deletion AUC")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = load_image(args.image, device)
    image_batch = image if image.dim() == 4 else image.unsqueeze(0)
    image_single = image[0] if image.dim() == 4 else image

    forward_logits = load_resnet50(device)[1]
    with torch.no_grad():
        target_class = forward_logits(normalize_imagenet(image_batch))[0].argmax().item()
    print("Predicted class:", target_class)

    saliency_maps = {
        "gray_box": gray_box_occlusion(forward_logits, image_single, target_class, device=device),
        "dominant_color": dominant_color_occlusion(forward_logits, image_single, target_class, device=device),
        "gaussian_noise": gaussian_noise_occlusion(forward_logits, image_single, target_class, device=device),
        "rise": rise_attribution(forward_logits, image_single, target_class, num_masks=args.rise_masks, device=device),
    }
    out_path = output_dir / f"attribution_overlay_{Path(args.image).stem}.png"
    save_attribution_figure(image_single, saliency_maps, out_path)
    print("Saved:", out_path.resolve())

    summary = {m: {"insertion_auc": insertion_auc(forward_logits, image_single, s, target_class, device, num_steps=args.eval_steps), "deletion_auc": deletion_auc(forward_logits, image_single, s, target_class, device, num_steps=args.eval_steps)} for m, s in saliency_maps.items()}
    if "gray_box" in summary:
        b = summary["gray_box"]
        lines = [f"Single image: {Path(args.image).stem} ({args.eval_steps} steps)", "| Method | Insertion AUC | vs baseline | Deletion AUC | vs baseline |", "|--------|---------------|-------------|--------------|-------------|"]
        for m in summary:
            ins, dele = summary[m]["insertion_auc"], summary[m]["deletion_auc"]
            ins_vs = "—" if m == "gray_box" else f"{ins - b['insertion_auc']:+.4f}"
            del_vs = "—" if m == "gray_box" else f"{dele - b['deletion_auc']:+.4f}"
            lines.append(f"| {METHOD_LABELS.get(m, m)} | {ins:.4f} | {ins_vs} | {dele:.4f} | {del_vs} |")
        (output_dir / "results_table.md").write_text("\n".join(lines))
        print("Saved:", output_dir / "results_table.md")


if __name__ == "__main__":
    main()
