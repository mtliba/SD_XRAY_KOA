import os
import argparse
from typing import Tuple, List, Dict

import torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image

from dataset_oa import OADataset


def _denorm_x(x: torch.Tensor) -> torch.Tensor:
    """
    x in [-1, 1] -> [0, 1] for visualization/saving.
    Accepts (B,3,H,W) or (3,H,W).
    """
    return ((x.clamp(-1, 1) + 1.0) / 2.0).clamp(0, 1)


def _summarize_counts(ds: OADataset) -> Dict[int, int]:
    """
    Return counts per true KL (1..5) by iterating once.
    """
    counts: Dict[int, int] = {}
    for img_path, y in ds.samples:
        kl = ds._label_to_kl(y)
        counts[kl] = counts.get(kl, 0) + 1
    return dict(sorted(counts.items()))


def check_oa_dataset(
    root_dir: str,
    mask_root: str = None,
    mode: str = "train",
    image_size: int = 512,
    num_samples: int = 8,
    batch_size: int = 4,
    out_dir: str = "./figures",
) -> None:
    print(f"[INFO] Building OADataset(root_dir={root_dir}, mode={mode}, image_size={image_size}, mask_root={mask_root})")
    ds = OADataset(
        root_dir=root_dir,
        mode=mode,
        image_size=image_size,
        mask_root_dir=mask_root,
        use_auto_edges_if_missing=True,
    )

    print(f"[INFO] Dataset size: {len(ds)}")
    if len(ds) == 0:
        raise RuntimeError("Dataset is empty. Check paths and folder structure.")

    # Class/KL counts
    kl_counts = _summarize_counts(ds)
    print("[INFO] Samples per KL:", kl_counts)

    # How many masks are present vs. auto-edges?
    sample_paths = [p for (p, _) in ds.samples[: min(len(ds.samples), 2000)]]
    has_mask, no_mask = 0, 0
    for p in sample_paths:
        if ds._find_mask_for_image(p) is not None:
            has_mask += 1
        else:
            no_mask += 1
    print(f"[INFO] Mask coverage (first {len(sample_paths)} files): {has_mask} with masks, {no_mask} fallback to edges")

    # Spot-check a few individual items
    print(f"[INFO] Spot-checking {num_samples} samples …")
    for i in range(min(num_samples, len(ds))):
        s = ds[i]
        x, c, kl = s["pixel_values"], s["control_values"], s["kl"]
        fn = s["filename"]

        assert isinstance(kl, int) and 0 <= kl <= 4, f"KL out of range or not int for {fn}: {kl}"
        assert x.ndim == 3 and x.shape[0] == 3, f"pixel_values shape bad for {fn}: {tuple(x.shape)}"
        assert c.ndim == 3 and c.shape[0] == 3, f"control_values shape bad for {fn}: {tuple(c.shape)}"

        # Range checks
        xmin, xmax = x.min().item(), x.max().item()
        cmin, cmax = c.min().item(), c.max().item()
        if not (-1.2 <= xmin <= 0 and 0 <= xmax <= 1.2):
            # Allow small tolerance; exact should be ~[-1,1]
            print(f"[WARN] pixel_values range unusual for {fn}: min {xmin:.3f}, max {xmax:.3f}")
        if not (-0.1 <= cmin <= 0 and 0 <= cmax <= 1.1):
            print(f"[WARN] control_values range unusual for {fn}: min {cmin:.3f}, max {cmax:.3f}")

    # DataLoader smoke test
    print(f"[INFO] Building DataLoader(batch_size={batch_size}) …")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    batch = next(iter(dl))
    xb, cb, klb = batch["pixel_values"], batch["control_values"], batch["kl"]
    print("[INFO] Batch shapes:", tuple(xb.shape), tuple(cb.shape), tuple(klb.shape))
    assert xb.shape[1] == 3 and cb.shape[1] == 3, "Expected 3-channel tensors in batch."

    # Save a small grid for visual inspection (x || control)
    os.makedirs(out_dir, exist_ok=True)
    B = min(num_samples, xb.size(0))
    xb_viz = _denorm_x(xb[:B])        # (B,3,H,W) in [0,1]
    cb_viz = cb[:B].clamp(0, 1)       # already [0,1]

    # Interleave x and control: [x0, c0, x1, c1, ...]
    interleaved = []
    for i in range(B):
        interleaved.append(xb_viz[i])
        interleaved.append(cb_viz[i])
    grid = make_grid(torch.stack(interleaved, 0), nrow=2, padding=2)
    out_path = os.path.join(out_dir, f"dataset_check_{mode}.png")
    save_image(grid, out_path)
    print(f"[INFO] Wrote visual grid to: {out_path}")

    print("[OK] Dataset check complete.")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", type=str, required=True, help="Root of images (with train/val/test & KL folders).")
    ap.add_argument("--mask_root", type=str, default=None, help="Root of masks mirroring image structure.")
    ap.add_argument("--mode", type=str, default="train", choices=["train", "val", "test"])
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--num_samples", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out_dir", type=str, default="./figures")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    check_oa_dataset(
        root_dir=args.root_dir,
        mask_root=args.mask_root,
        mode=args.mode,
        image_size=args.image_size,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        out_dir=args.out_dir,
    )


