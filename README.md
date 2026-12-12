# Cat-Dog CV Benchmark

From-scratch PyTorch CNN (~360K parameters) benchmarked on the Microsoft Dogs vs. Cats dataset. Compares standard training against two-stage curriculum learning (`DeepLabV3` background removal followed by real-scene fine-tuning) and signed gradient attribution maps.

## Benchmarks

All runs trained from scratch on an **NVIDIA RTX 3060 Laptop GPU** (PyTorch, Python 3.14 on Linux) using the same 4-block `CatDogCNN` without pretrained weights, BatchNorm, or Dropout:

| Stage | Dataset & Setup | Val Accuracy | Notes |
| :--- | :--- | :---: | :--- |
| **1. Subset Baseline** | `cats_and_dogs_filtered` (2,000 train / 1,000 val), `lr=1e-3` | `82.50%` | Hit a memorization ceiling (~98% train acc) and relied on background cues. |
| **2. Subset + No-BG** | `cats_and_dogs_filtered_no_bg` (2,000 train / 1,000 val), `lr=1e-3` | `85–86%` | Stripping backgrounds forced the model to learn animal features instead of grass/floors. |
| **3. Full Raw Baseline (`V4`)** | `cats_and_dogs_full` (23,410 images, 85/15 split), `lr=1e-3` | `94.00%` | 10× more data broke the memorization ceiling, though heatmaps still showed background bleed. |
| **4. Full Stage 1 (`V5_part_1`)** | `DeepLabV3-ResNet101` cutouts on random RGB colors, `lr=1e-3` | `~94.86%` *(cutouts)* | Random solid backgrounds prevented silhouette cheating and locked filters onto anatomy. |
| **5. Full Stage 2 (`V5_part_2`)** | Stage 1 weights fine-tuned on original photos, `lr=1e-4` | **`94.48%`** | found a compromise and a small improvement over the baseline the effect of the background removal and the two steps pipeline decrease as the data set grows. |

## Architecture (`CatDogCNN`)

```text
Input [3, 224, 224]
  ├── Block 1: Conv2d(3 → 16, k=3, p=1)   → ReLU → MaxPool2d(2)  # [16, 112, 112]
  ├── Block 2: Conv2d(16 → 32, k=3, p=1)  → ReLU → MaxPool2d(2)  # [32, 56, 56]
  ├── Block 3: Conv2d(32 → 64, k=3, p=1)  → ReLU → MaxPool2d(2)  # [64, 28, 28]
  ├── Block 4: Conv2d(64 → 128, k=3, p=1) → ReLU → MaxPool2d(2)  # [128, 14, 14]
  ├── Pooling: AdaptiveAvgPool2d((4, 4))                         # [128, 4, 4]
  └── Head:    Flatten → Linear(2048 → 128) → ReLU → Linear(128 → 2)
```

* **Spatial bottleneck (`1×1` → `4×4`):** Replacing global `1×1` pooling with a `4×4` grid preserved coarse spatial layout (ears above eyes/snout) and added **+7–8%** validation accuracy on the 2k subset.
* **Depth test:** Adding a 5th convolutional block without regularization overfit immediately and dropped validation accuracy.

## Pipeline & Engineering Notes

* **Dataset Cleaning:** Filtered ~1,738 corrupted/zero-byte JPEGs and `Thumbs.db` files from Microsoft's `PetImages` using `PIL.Image.verify()`, leaving **23,410 valid images** pre-resized to `224×224` on disk (85% train / 15% validation).
* **GPU Segmentation (`remove_background_script.py`):** Runs batched FP16 (`torch.amp.autocast`) `DeepLabV3-ResNet101` inference at `520×520`, keeping Pascal VOC classes `8` (cat) and `12` (dog) and saving RGBA `.png` cutouts.
* **Fixing the Pillow Alpha Trap:** `ImageFolder`'s default `.convert("RGB")` strips alpha channels and restores the original background. Stage 1 uses `composite_loader` (pastes cutouts onto random RGB colors per batch) for training and `gray_loader` (`(128, 128, 128)`) for deterministic validation.
* **Linux / Python 3.14 DataLoader Fix:** Set `num_workers=0` with custom notebook loaders to prevent `forkserver` pickle errors and `ApproximateClock` non-monotonic crashes (`num_workers=2` with `pin_memory=True` works normally for standard JPEGs).

## Feature Attribution (`PRGn` Heatmaps)

Inspecting raw `conv4` (`14×14`) activations is misleading because `padding=1` creates artificial border contrast (normalized pure black `#000000` is `~ -2.1` vs. `0.0` padding). Instead, `results.ipynb` backpropagates the binary logit margin ($\text{Logit}_{\text{cat}} - \text{Logit}_{\text{dog}}$) and plots signed $\text{Activation} \times \text{Gradient}$ maps:

* **Pro-Cat (+, Green):** Pointy ears and whiskers.
* **Pro-Dog (-, Purple):** Elongated snouts/mouths, wet noses, and eye-to-muzzle geometry.
* **Stage 2 Impact:** `V5_part_2` visibly reduces gradient activation on non-animal background structures (window frames, grass) compared to `V4`.

## Repository Structure

```text
├── remove_background_script.py       # Batched FP16 DeepLabV3-ResNet101 RGBA cutout generator
├── solution_V7.ipynb                 # Full-dataset raw baseline training (94.00% val acc)
├── solution_V8.ipynb             # Two-stage curriculum training pipeline (94.48% val acc)
├── results.ipynb                     # Confusion matrix, classification report & PRGn heatmaps
├── best_cat_dog_model_V5_part_1.pth  # Stage 1 weights (anatomy-only pre-training)
├── best_cat_dog_model_V5_part_2.pth  # Stage 2 weights (94.48% real-world fine-tuned)
└── cats_and_dogs_try/                # Sample test images for inference & heatmap checks
```

## Next Steps

* Test `nn.BatchNorm2d`, `Dropout`, and `RandomResizedCrop` to push the from-scratch 4-block CNN into the 96–97% range.
* Benchmark pretrained `ResNet18` / `EfficientNet_B0` on the same split and `PRGn` pipeline as a transfer-learning reference.