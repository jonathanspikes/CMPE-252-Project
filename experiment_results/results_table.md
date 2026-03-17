
---
## Run at 2026-03-16 23:57:06 (5 images)

### Image `imagenet\val\n01494475\ILSVRC2012_val_00001676.JPEG`
**Predicted class:** 4 — hammerhead

| Method | Insertion AUC | vs baseline | Deletion AUC | vs baseline |
|--------|---------------|-------------|--------------|-------------|
| Gray box (baseline) | 0.6690 | (baseline) | 0.0445 | (baseline) |
| Dominant color | 0.6630 | -0.0060 | 0.0478 | +0.0033 |
| Gaussian noise | 0.6581 | -0.0109 | 0.0459 | +0.0014 |
| RISE | 0.7003 | +0.0313 | 0.0311 | -0.0135 |

### Image `imagenet\val\n01443537\ILSVRC2012_val_00000236.JPEG`
**Predicted class:** 115 — sea slug

| Method | Insertion AUC | vs baseline | Deletion AUC | vs baseline |
|--------|---------------|-------------|--------------|-------------|
| Gray box (baseline) | 0.5753 | (baseline) | 0.3406 | (baseline) |
| Dominant color | 0.6907 | +0.1154 | 0.4118 | +0.0713 |
| Gaussian noise | 0.3313 | -0.2439 | 0.5120 | +0.1715 |
| RISE | 0.6972 | +0.1219 | 0.3768 | +0.0362 |

### Image `imagenet\val\n01440764\ILSVRC2012_val_00000293.JPEG`
**Predicted class:** 394 — sturgeon

| Method | Insertion AUC | vs baseline | Deletion AUC | vs baseline |
|--------|---------------|-------------|--------------|-------------|
| Gray box (baseline) | 0.2660 | (baseline) | 0.0304 | (baseline) |
| Dominant color | 0.2738 | +0.0078 | 0.0213 | -0.0090 |
| Gaussian noise | 0.2185 | -0.0475 | 0.0235 | -0.0069 |
| RISE | 0.2262 | -0.0398 | 0.0145 | -0.0158 |

### Image `imagenet\val\n01491361\ILSVRC2012_val_00002922.JPEG`
**Predicted class:** 3 — tiger shark

| Method | Insertion AUC | vs baseline | Deletion AUC | vs baseline |
|--------|---------------|-------------|--------------|-------------|
| Gray box (baseline) | 0.7588 | (baseline) | 0.5946 | (baseline) |
| Dominant color | 0.7740 | +0.0151 | 0.6444 | +0.0499 |
| Gaussian noise | 0.8396 | +0.0808 | 0.4962 | -0.0984 |
| RISE | 0.6693 | -0.0895 | 0.6498 | +0.0553 |

### Image `imagenet\val\n01484850\ILSVRC2012_val_00002338.JPEG`
**Predicted class:** 2 — great white shark

| Method | Insertion AUC | vs baseline | Deletion AUC | vs baseline |
|--------|---------------|-------------|--------------|-------------|
| Gray box (baseline) | 0.8315 | (baseline) | 0.6272 | (baseline) |
| Dominant color | 0.8001 | -0.0315 | 0.6344 | +0.0072 |
| Gaussian noise | 0.8407 | +0.0092 | 0.5792 | -0.0480 |
| RISE | 0.8796 | +0.0481 | 0.6143 | -0.0129 |

### Summary (mean over 5 images)

| Method | Insertion AUC | vs baseline | Deletion AUC | vs baseline |
|--------|---------------|-------------|--------------|-------------|
| Gray box (baseline) | 0.6201 | — | 0.3274 | — |
| Dominant color | 0.6403 | +0.0202 | 0.3520 | +0.0245 |
| Gaussian noise | 0.5777 | -0.0425 | 0.3314 | +0.0039 |
| RISE | 0.6345 | +0.0144 | 0.3373 | +0.0099 |

- **Insertion AUC:** higher is better; vs baseline = difference.
- **Deletion AUC:** lower is better; vs baseline = difference.