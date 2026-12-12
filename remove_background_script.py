from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models.segmentation import (
    DeepLabV3_ResNet101_Weights,
    deeplabv3_resnet101,
)
from tqdm import tqdm

# 1. Configure input/output directories (mirrors train/ and validation/ with cats/ and dogs/)
SRC_ROOT = Path("cats_and_dogs_full")
DST_ROOT = Path("cats_and_dogs_full_no_bg")
BATCH_SIZE = 32
NUM_WORKERS = 4  # Parallel CPU workers for fast JPEG decoding


class SegmentationDataset(Dataset):
  """Loads images from train/ and validation/ subfolders at a uniform 520x520 size for GPU batching."""

  def __init__(self, src_root: Path, dst_root: Path):
    self.samples = []
    valid_exts = {".jpg", ".jpeg", ".png"}

    # Collect all unprocessed images across train/{cats,dogs} and validation/{cats,dogs}
    for src_path in sorted(src_root.rglob("*")):
      if src_path.suffix.lower() in valid_exts:
        out_path = dst_root / src_path.relative_to(src_root).with_suffix(".png")
        if not out_path.exists():
          self.samples.append((src_path, out_path))

    # Fixed 520x520 square matches DeepLabV3's native resolution and prevents batch shape mismatches
    self.transform = transforms.Compose([
        transforms.Resize((520, 520)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
    ])

  def __len__(self):
    return len(self.samples)

  def __getitem__(self, idx):
    src_path, out_path = self.samples[idx]
    with Image.open(src_path) as img:
      tensor = self.transform(img.convert("RGB"))
    return tensor, str(src_path), str(out_path)


def extract_dataset_backgrounds():
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"Running batch segmentation on: {device}")

  dataset = SegmentationDataset(SRC_ROOT, DST_ROOT)
  if len(dataset) == 0:
    print("All images have already been processed!")
    return

  # pin_memory=True speeds up host-to-GPU transfers over PCIe
  loader = DataLoader(
      dataset,
      batch_size=BATCH_SIZE,
      shuffle=False,
      num_workers=NUM_WORKERS,
      pin_memory=(device.type == "cuda"),
  )

  # Load pretrained DeepLabV3-ResNet50 onto the GPU
  weights = DeepLabV3_ResNet101_Weights.DEFAULT
  model = deeplabv3_resnet101(weights=weights).to(device).eval()

  # Use FP16 mixed precision on CUDA for ~2x faster throughput and lower VRAM usage
  use_amp = device.type == "cuda"

  for batch_tensors, src_paths, out_paths in tqdm(
      loader, desc="Extracting cutouts"
  ):
    batch_tensors = batch_tensors.to(device, non_blocking=True)

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
      logits = model(batch_tensors)["out"]  # [B, 21, 520, 520]
      preds = logits.argmax(dim=1)  # [B, 520, 520]
      # Keep only Pascal VOC class 8 (cat) or class 12 (dog)
      animal_masks = ((preds == 8) | (preds == 12)).cpu().numpy()

    # Save each cutout back at its original resolution with a transparent alpha channel
    for mask, src_str, out_str in zip(animal_masks, src_paths, out_paths):
      out_path = Path(out_str)
      out_path.parent.mkdir(parents=True, exist_ok=True)

      # Fallback: if the model detects 0 pet pixels on an unusual angle, keep the full image
      if mask.sum() == 0:
        mask_bytes = np.full(mask.shape, 255, dtype=np.uint8)
      else:
        mask_bytes = (mask * 255).astype(np.uint8)

      with Image.open(src_str) as orig:
        rgba = orig.convert("RGB")
        alpha = Image.fromarray(mask_bytes).resize(
            rgba.size, Image.Resampling.BILINEAR
        )
        rgba.putalpha(alpha)
        rgba.save(out_path)

  # Free segmentation weights from VRAM when finished
  del model
  if device.type == "cuda":
    torch.cuda.empty_cache()

  print(f"Finished! Clean dataset saved to: {DST_ROOT}/")


if __name__ == "__main__":
  extract_dataset_backgrounds()