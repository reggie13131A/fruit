from pathlib import Path
from typing import List, Set, Tuple
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
from transforms import build_byol_transform

IMG_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

class RecursiveImageDataset(Dataset):
    def __init__(self, root_dir: str, transform, skip_broken_images: bool = True):
        self.root = Path(root_dir)
        if not self.root.exists():
            raise FileNotFoundError(f"{self.root} does not exist")

        self.paths: List[Path] = []
        for p in self.root.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                self.paths.append(p)

        if len(self.paths) == 0: 
            raise RuntimeError(f"No images found in {self.root}")
        
        self.transform = transform
        self.skip_broken_images = bool(skip_broken_images)
        print(f"[Dataset] root={self.root} | images={len(self.paths)}")

    def __len__(self):
        return len(self.paths)
    
    def _load_rgb(self, p: Path) -> Image.Image:
        return Image.open(p).convert("RGB")
    
    def __getitem__(self, idx: int):
        p = self.paths[idx]
        try:
            img = self._load_rgb(p)
        except (UnidentifiedImageError, OSError):
            if not self.skip_broken:
                raise
            # fallback deterministically
            p = self.paths[(idx + 1) % len(self.paths)]
            img = self._load_rgb(p)

        transformed_views = self.transform(img)
        return transformed_views, 0, str(p)


if __name__ == "__main__":
    path = '/home/xyc/GNN_FFFFFF/base/GT/datasets'
    r = RecursiveImageDataset(path, build_byol_transform())