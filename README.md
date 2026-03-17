# Zeiler-style attribution experiments
## Setup

```bash
pip install -r requirements.txt
```

Torchvision will download ResNet-50 ImageNet weights on first run.

---

## Run the example (5 images in this repo)

The repo includes 5 images in `imagenet/val/` (one per class folder). Run:

```bash
python run_proposal_experiments.py --data_dir imagenet --max_images 5 --out_dir experiment_results
```

Results:

- `experiment_results/results.json` — summary and args  
- `experiment_results/results_table.txt` and `results_table.md` — per-image and mean AUC vs gray box  
- `experiment_results/saliency_maps/` — `overlay_image{N}.png` figures for each image