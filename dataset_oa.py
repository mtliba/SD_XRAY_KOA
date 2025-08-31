import os
from typing import Dict, List, Optional, Tuple
from PIL import Image, ImageFilter

import torch
from torch.utils.data import Dataset
from torchvision import transforms as T


class OADataset(Dataset):
    """
    Folder-based Knee OA dataset with optional mask controls.

    Expected layout (like your current setup):
        root_dir/
          train/
            1/   # KL grade folders as strings "1".."5"
              imgA.png
              imgB.png
            2/
            3/ ... 4/ ... 5/
          val/
          test/

    Masks (controls) are looked up by mirroring the image path under a mask root.
    We DO NOT use any 'representation.pt'. Only x-ray image + mask image.

    Mask lookup tries, in order:
      1) mask_root / mode / grade / <same_filename>
      2) mask_root / mode / grade / <stem>.png
      3) mask_root / mode / grade / <stem>/mask.png

    If none exists, we auto-derive a simple edge map as a weak control.

    Returns:
        dict with
          - pixel_values: float tensor (3,H,W) in [-1,1]
          - control_values: float tensor (3,H,W) in [0,1]
          - kl: int in [1..5]
          - filename: str
    """

    IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

    def __init__(
        self,
        root_dir: str,
        mode: str = "train",
        image_size: int = 512,
        mask_root_dir: Optional[str] = None,
        selected_classes: Optional[List[int]] = None,
        binary_mode: bool = False,
        binary_mapping: Optional[Dict[str, int]] = None,
        three_channel_xray: bool = True,
        use_auto_edges_if_missing: bool = True,
    ) -> None:
        super().__init__()
        self.root_dir = root_dir
        self.mode = mode
        self.image_size = image_size
        self.use_auto_edges_if_missing = use_auto_edges_if_missing
        self.to_rgb = three_channel_xray

        self.mode_dir = os.path.join(root_dir, mode)
        if not os.path.isdir(self.mode_dir):
            raise ValueError(f"Directory not found: {self.mode_dir}")

        # Discover class folders (KL grades as strings)
        classes = sorted(
            d for d in os.listdir(self.mode_dir)
            if os.path.isdir(os.path.join(self.mode_dir, d))
        )

        if selected_classes is not None:
            selected_classes = [str(c) for c in selected_classes]
            classes = [c for c in classes if c in selected_classes]

        # Map classes to indices
        if binary_mode:
            if binary_mapping is not None:
                binary_mapping = {str(k): int(v) for k, v in binary_mapping.items()}
                classes = [c for c in classes if c in binary_mapping]
                self.class_to_idx = {c: binary_mapping[c] for c in classes}
            else:
                if len(classes) < 2:
                    raise ValueError("Need at least two classes for binary mode.")
                classes = classes[:2]
                self.class_to_idx = {classes[0]: 0, classes[1]: 1}
        else:
            self.class_to_idx = {c: i for i, c in enumerate(classes)}

        # Default mask root guess: replace trailing "oai" with "oai_masks"
        if mask_root_dir is None:
            base = os.path.basename(os.path.normpath(root_dir))
            if base == "oai":
                candidate = os.path.join(os.path.dirname(root_dir), "oai_masks")
                mask_root_dir = candidate if os.path.isdir(candidate) else None
        self.mask_root_dir = mask_root_dir  # may be None

        # Transforms
        self.image_tf = T.Compose([
            T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # [-1,1]
        ])
        self.mask_tf = T.Compose([
            T.Resize((image_size, image_size), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor(),  # [0,1]
        ])

        # Index files
        self.samples: List[Tuple[str, int]] = []
        for cls in classes:
            cls_dir = os.path.join(self.mode_dir, cls)
            for root, _, files in os.walk(cls_dir):
                for fn in files:
                    if fn.lower().endswith(self.IMG_EXTS):
                        img_path = os.path.join(root, fn)
                        self.samples.append((img_path, self.class_to_idx[cls]))

        # Class counts for balancing
        self.class_counts: Dict[int, int] = {}
        for _, y in self.samples:
            self.class_counts[y] = self.class_counts.get(y, 0) + 1

    # ---------- Utilities ----------
    @staticmethod
    def _auto_edges(img: Image.Image) -> Image.Image:
        e = img.filter(ImageFilter.FIND_EDGES).convert("L")
        return Image.merge("RGB", (e, e, e))

    def _find_mask_for_image(self, img_path: str) -> Optional[str]:
        if self.mask_root_dir is None:
            return None
        rel = os.path.relpath(img_path, start=os.path.join(self.root_dir, self.mode))
        rel_dir, rel_name = os.path.split(rel)
        stem, _ = os.path.splitext(rel_name)

        candidates = [
            os.path.join(self.mask_root_dir, self.mode, rel_dir, rel_name),
            os.path.join(self.mask_root_dir, self.mode, rel_dir, stem + ".png"),
            os.path.join(self.mask_root_dir, self.mode, rel_dir, stem, "mask.png"),
        ]
        for p in candidates:
            if os.path.isfile(p):
                return p
        return None

    # ---------- PyTorch Dataset API ----------
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, y = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if not self.to_rgb:
            img = img.convert("L").convert("RGB")

        mask_path = self._find_mask_for_image(img_path)
        if mask_path is not None:
            m = Image.open(mask_path).convert("RGB")
        else:
            m = self._auto_edges(img) if self.use_auto_edges_if_missing else Image.new("RGB", img.size, color=0)

        x = self.image_tf(img)  # [-1,1]
        c = self.mask_tf(m)     # [0,1]

        # KL label as real KL 1..5 if folders named "1".."5"
        kl = self._label_to_kl(y)

        # Sanity
        assert x.shape[0] == 3 and c.shape[0] == 3, "Expect 3-channel tensors"

        return {
            "pixel_values": x,
            "control_values": c,
            "kl": kl,  # 1..5
            "filename": os.path.basename(img_path),
        }

    def _label_to_kl(self, y: int) -> int:
        if not hasattr(self, "_inv_map"):
            self._inv_map = {v: k for k, v in self.class_to_idx.items()}
        cls_name = self._inv_map[y]
        try:
            return int(cls_name)
        except ValueError:
            # If not numeric (e.g., binary), map heuristically
            return 1 if y == 0 else 5


