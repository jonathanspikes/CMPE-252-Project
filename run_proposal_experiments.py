import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from common import METHOD_LABELS, get_imagenet_class_name, load_resnet50
from attribution_methods import (
    normalize_imagenet,
    gray_box_occlusion,
    dominant_color_occlusion,
    gaussian_noise_occlusion,
    rise_attribution,
)
from evaluation import insertion_auc, deletion_auc
from visualize_attributions import save_attribution_figure


def _is_image_file(filename: str) -> bool:
    return filename.lower().endswith((".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"))


def get_val_dataset_01(data_dir: str):
    val_dir = Path(data_dir) / "val"
    if not val_dir.is_dir():
        raise FileNotFoundError(f"Val dir not found: {val_dir}")
    val_transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    val_dataset = ImageFolder(str(val_dir), transform=val_transform, is_valid_file=_is_image_file)
    if len(val_dataset.classes) < 1:
        raise ValueError(f"Expected at least one class in val/, got {len(val_dataset.classes)}")
    return val_dataset


def _format_results_rows(summary: dict, baseline_method="gray_box"):
    if baseline_method not in summary:
        return []
    baseline_metrics = summary[baseline_method]
    is_summary_table = "mean_insertion_auc" in baseline_metrics
    baseline_insertion = baseline_metrics["mean_insertion_auc"] if is_summary_table else baseline_metrics["insertion_auc"]
    baseline_deletion = baseline_metrics["mean_deletion_auc"] if is_summary_table else baseline_metrics["deletion_auc"]
    rows = []
    for method_name in summary:
        method_metrics = summary[method_name]
        insertion_auc = method_metrics["mean_insertion_auc"] if is_summary_table else method_metrics["insertion_auc"]
        deletion_auc = method_metrics["mean_deletion_auc"] if is_summary_table else method_metrics["deletion_auc"]
        insertion_vs_baseline = "—" if (method_name == baseline_method and is_summary_table) else "(baseline)" if method_name == baseline_method else "{:+.4f}".format(insertion_auc - baseline_insertion)
        deletion_vs_baseline = "—" if (method_name == baseline_method and is_summary_table) else "(baseline)" if method_name == baseline_method else "{:+.4f}".format(deletion_auc - baseline_deletion)
        rows.append((METHOD_LABELS.get(method_name, method_name), insertion_auc, deletion_auc, insertion_vs_baseline, deletion_vs_baseline))
    return rows


def save_results_table(output_dir: Path, summary_by_method: dict, num_images: int, per_image_entries: list, num_eval_steps: int) -> None:
    if "gray_box" not in summary_by_method:
        return
    method_name_width = max(22, max(len(METHOD_LABELS.get(m, m)) for m in summary_by_method))
    value_width, vs_baseline_width = 12, 10
    separator_line = "  " + "-" * (method_name_width + 2 + value_width + 2 + vs_baseline_width + 2 + value_width + 2 + vs_baseline_width)
    header_line = f"  {'Method':<{method_name_width}}  {'Insertion AUC':>{value_width}}  {'vs baseline':>{vs_baseline_width}}  {'Deletion AUC':>{value_width}}  {'vs baseline':>{vs_baseline_width}}"
    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    text_lines = ["", "=" * 70, f"Run at {run_timestamp}  ({num_images} images)", "=" * 70, ""]
    markdown_lines = ["", "---", f"## Run at {run_timestamp} ({num_images} images)", ""]
    for (image_path, target_class, class_name, image_summary) in per_image_entries:
        text_lines.extend([f"  Image: {image_path}", f"  Predicted class: {target_class} ({class_name})", f"  Insertion/Deletion AUC: {num_eval_steps} steps.", "", header_line, separator_line])
        markdown_lines.extend([f"### Image `{image_path}`", f"**Predicted class:** {target_class} — {class_name}", "", "| Method | Insertion AUC | vs baseline | Deletion AUC | vs baseline |", "|--------|---------------|-------------|--------------|-------------|"])
        for display_label, insertion_auc, deletion_auc, insertion_vs_baseline, deletion_vs_baseline in _format_results_rows(image_summary):
            text_lines.append(f"  {display_label:<{method_name_width}}  {insertion_auc:>{value_width}.4f}  {insertion_vs_baseline:>{vs_baseline_width}}  {deletion_auc:>{value_width}.4f}  {deletion_vs_baseline:>{vs_baseline_width}}")
            markdown_lines.append(f"| {display_label} | {insertion_auc:.4f} | {insertion_vs_baseline} | {deletion_auc:.4f} | {deletion_vs_baseline} |")
        text_lines.append("")
        markdown_lines.append("")

    text_lines.extend(["Summary (mean over {} images)".format(num_images), "  Higher Insertion AUC = better; Lower Deletion AUC = better.", "", header_line, separator_line])
    markdown_lines.extend(["### Summary (mean over {} images)".format(num_images), "", "| Method | Insertion AUC | vs baseline | Deletion AUC | vs baseline |", "|--------|---------------|-------------|--------------|-------------|"])
    for display_label, insertion_auc, deletion_auc, insertion_vs_baseline, deletion_vs_baseline in _format_results_rows(summary_by_method):
        text_lines.append(f"  {display_label:<{method_name_width}}  {insertion_auc:>{value_width}.4f}  {insertion_vs_baseline:>{vs_baseline_width}}  {deletion_auc:>{value_width}.4f}  {deletion_vs_baseline:>{vs_baseline_width}}")
        markdown_lines.append(f"| {display_label} | {insertion_auc:.4f} | {insertion_vs_baseline} | {deletion_auc:.4f} | {deletion_vs_baseline} |")
    text_lines.append("")
    markdown_lines.extend(["", "- **Insertion AUC:** higher is better; vs baseline = difference.", "- **Deletion AUC:** lower is better; vs baseline = difference."])
    (output_dir / "results_table.txt").open("a", encoding="utf-8").write("\n".join(text_lines))
    (output_dir / "results_table.md").open("a", encoding="utf-8").write("\n".join(markdown_lines))
    print(f"Appended to {output_dir / 'results_table.txt'} and {output_dir / 'results_table.md'}")


def main():
    parser = argparse.ArgumentParser(description="Run proposal experiments")
    parser.add_argument("--data_dir", type=str, required=True, help="ImageNet root")
    parser.add_argument("--max_images", type=int, default=500, help="Max validation images")
    parser.add_argument("--out_dir", type=str, default="experiment_results", help="Output dir")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--rise_masks", type=int, default=1000, help="RISE number of masks")
    parser.add_argument("--eval_steps", type=int, default=50, help="Insertion/Deletion AUC steps")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    model, forward_logits = load_resnet50(device)

    print("Loading validation dataset")
    val_dataset = get_val_dataset_01(args.data_dir)
    random_generator = np.random.default_rng(args.seed)
    num_images_to_run = min(args.max_images, len(val_dataset))
    sample_indices = random_generator.choice(len(val_dataset), size=num_images_to_run, replace=False)
    val_loader = DataLoader(Subset(val_dataset, sample_indices.tolist()), batch_size=1, shuffle=False, num_workers=0)

    attribution_methods = [
        ("gray_box", lambda img, target_cls: gray_box_occlusion(forward_logits, img, target_cls, device=device)),
        ("dominant_color", lambda img, target_cls: dominant_color_occlusion(forward_logits, img, target_cls, device=device)),
        ("gaussian_noise", lambda img, target_cls: gaussian_noise_occlusion(forward_logits, img, target_cls, device=device)),
        ("rise", lambda img, target_cls: rise_attribution(forward_logits, img, target_cls, num_masks=args.rise_masks, device=device)),
    ]
    auc_results_by_method = {name: {"insertion_auc": [], "deletion_auc": []} for name, _ in attribution_methods}
    per_image_entries = []
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saliency_maps_dir = output_dir / "saliency_maps"
    saliency_maps_dir.mkdir(parents=True, exist_ok=True)

    for image_index, (image_batch, _) in enumerate(val_loader):
        image_batch = image_batch.to(device)
        with torch.no_grad():
            target_class = forward_logits(normalize_imagenet(image_batch))[0].argmax().item()
        single_image = image_batch[0]
        saliency_maps_for_figure = {}
        for method_name, compute_attribution in attribution_methods:
            start_time = time.perf_counter()
            saliency = compute_attribution(single_image, target_class)
            insertion_auc_value = insertion_auc(forward_logits, single_image, saliency, target_class, device, num_steps=args.eval_steps)
            deletion_auc_value = deletion_auc(forward_logits, single_image, saliency, target_class, device, num_steps=args.eval_steps)
            auc_results_by_method[method_name]["insertion_auc"].append(insertion_auc_value)
            auc_results_by_method[method_name]["deletion_auc"].append(deletion_auc_value)
            saliency_maps_for_figure[method_name] = saliency
            if image_index == 0 or (image_index + 1) % 50 == 0:
                elapsed = time.perf_counter() - start_time
                print(f"  image {image_index + 1}/{num_images_to_run}  {method_name}  ins={insertion_auc_value:.4f}  del={deletion_auc_value:.4f}  {elapsed:.1f}s")
        save_attribution_figure(single_image, saliency_maps_for_figure, saliency_maps_dir / f"overlay_image{image_index}.png", title_prefix=f"Image {image_index}")
        image_path = val_dataset.samples[sample_indices[image_index]][0]
        image_summary = {method: {"insertion_auc": auc_results_by_method[method]["insertion_auc"][image_index], "deletion_auc": auc_results_by_method[method]["deletion_auc"][image_index]} for method in auc_results_by_method}
        per_image_entries.append((image_path, target_class, get_imagenet_class_name(target_class), image_summary))

    summary_by_method = {method: {"mean_insertion_auc": float(np.mean(auc_results_by_method[method]["insertion_auc"])), "mean_deletion_auc": float(np.mean(auc_results_by_method[method]["deletion_auc"]))} for method in auc_results_by_method}
    print("\n" + "=" * 60)
    print(f"Results (mean over {num_images_to_run} images). Higher Insertion AUC = better; Lower Deletion AUC = better.")
    print("=" * 60)
    for method_name, method_summary in summary_by_method.items():
        print(f"  {method_name:20s}  Insertion AUC: {method_summary['mean_insertion_auc']:.4f}  Deletion AUC: {method_summary['mean_deletion_auc']:.4f}")

    with open(output_dir / "results.json", "w") as f:
        json.dump({"summary": summary_by_method, "per_image_counts": num_images_to_run, "args": vars(args)}, f, indent=2)
    print(f"\nSaved {output_dir / 'results.json'}")
    save_results_table(output_dir, summary_by_method, num_images_to_run, per_image_entries, args.eval_steps)
    print(f"Overlay figures saved under {saliency_maps_dir}")


if __name__ == "__main__":
    main()
