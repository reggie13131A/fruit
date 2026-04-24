# datasets/fruit_dataset.py
import os
from torch.utils.data import Dataset
from torchvision import transforms as T
from PIL import Image

class FruitQualityDataset(Dataset):
    def __init__(self, root_dir, transform=None, stage="train"):
        """
        root_dir: 如 "datasets/fruit-quality-classification"
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.fruit_to_idx = {}
        self.quality_to_idx = {"Bad": 0, "Good": 1}

        # 自动扫描所有子文件夹
        for quality_folder in ["Bad Quality_Fruits", "Good Quality_Fruits"]:
            quality_dir = os.path.join(root_dir, quality_folder)
            if not os.path.exists(quality_dir):
                continue
            quality_label = "Bad" if "Bad" in quality_folder else "Good"
            q_idx = self.quality_to_idx[quality_label]

            for fruit_folder in os.listdir(quality_dir):
                fruit_path = os.path.join(quality_dir, fruit_folder)
                if not os.path.isdir(fruit_path):
                    continue

                fruit_name = fruit_folder.split("_")[0]  # Apple, Banana, ...
                if fruit_name not in self.fruit_to_idx:
                    self.fruit_to_idx[fruit_name] = len(self.fruit_to_idx)

                f_idx = self.fruit_to_idx[fruit_name]

                for img_name in os.listdir(fruit_path):
                    if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                        self.samples.append((
                            os.path.join(fruit_path, img_name),
                            f_idx,          # fruit class
                            q_idx           # quality 0=bad, 1=good
                        ))

        print(f"Found {len(self.samples)} images")
        print(f"Fruits ({len(self.fruit_to_idx)}): {sorted(self.fruit_to_idx.keys())}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, fruit_label, quality_label = self.samples[idx]
        img = Image.open(path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, fruit_label, quality_label



import os
from pathlib import Path
from collections import defaultdict
from typing import Optional, Callable, List, Tuple

from PIL import Image
from torch.utils.data import Dataset


class FruitOriginal(Dataset):
    IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        stage: str = "all",
        fruit_folders: Optional[List[str]] = None,
        quality_mode: str = "binary",
        return_combined_label: bool = False,
        return_path: bool = False,
        verbose: bool = True,
    ):
        super().__init__()

        self.root_dir = Path(root_dir)
        self.transform = transform
        self.stage = stage
        self.quality_mode = quality_mode
        self.return_combined_label = return_combined_label
        self.return_path = return_path
        self.verbose = verbose

        if not self.root_dir.exists():
            raise FileNotFoundError(f"root_dir does not exist: {self.root_dir}")

        if quality_mode not in {"binary", "three_class"}:
            raise ValueError("quality_mode must be 'binary' or 'three_class'")

        if fruit_folders is None:
            fruit_folders = ["Apple", "Banana", "Grape", "Mango", "Orange"]
        self.fruit_folders = fruit_folders

        self.fruit_to_idx = {}
        self.idx_to_fruit = {}

        if self.quality_mode == "binary":
            self.quality_to_idx = {
                "Rotten": 0,
                "Fresh": 1,
            }
        else:
            self.quality_to_idx = {
                "Rotten": 0,
                "Fresh": 1,
                "Formalin-mixed": 2,
            }
        self.idx_to_quality = {v: k for k, v in self.quality_to_idx.items()}

        self.samples: List[Tuple[str, int, int, int, str, str]] = []
        self.stats_by_fruit_quality = defaultdict(int)
        self.stats_by_quality = defaultdict(int)
        self.stats_by_fruit = defaultdict(int)
        self.skipped_unknown_quality_dirs = []
        self.skipped_non_image_files = 0
        self.skipped_formalin_in_binary = 0

        self._scan_dataset()

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid samples found under: {self.root_dir}")

        if self.verbose:
            self._print_summary()

    def _normalize_quality_name(self, folder_name: str) -> Optional[str]:
        """
        将文件夹名规范化为:
        - Fresh
        - Rotten
        - Formalin-mixed
        """
        name = folder_name.strip().lower()

        # 先判断更特殊的类，避免误判
        if "formalin" in name or "mixed" in name:
            return "Formalin-mixed"
        elif "rotten" in name:
            return "Rotten"
        elif "fresh" in name:
            return "Fresh"
        else:
            return None

    def _is_image_file(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in self.IMG_EXTENSIONS

    def _scan_dataset(self):
        for fruit_name in self.fruit_folders:
            fruit_dir = self.root_dir / fruit_name
            if not fruit_dir.exists() or not fruit_dir.is_dir():
                continue

            if fruit_name not in self.fruit_to_idx:
                fruit_idx = len(self.fruit_to_idx)
                self.fruit_to_idx[fruit_name] = fruit_idx
                self.idx_to_fruit[fruit_idx] = fruit_name
            else:
                fruit_idx = self.fruit_to_idx[fruit_name]

            # 遍历 quality 子目录
            for quality_entry in sorted(fruit_dir.iterdir()):
                if not quality_entry.is_dir():
                    # 比如 desktop.ini，直接跳过
                    continue

                quality_name = self._normalize_quality_name(quality_entry.name)
                if quality_name is None:
                    self.skipped_unknown_quality_dirs.append(str(quality_entry))
                    continue

                # binary 模式下直接剔除 Formalin-mixed
                if self.quality_mode == "binary" and quality_name == "Formalin-mixed":
                    formalin_count = 0
                    for img_file in sorted(quality_entry.iterdir()):
                        if img_file.is_file() and self._is_image_file(img_file):
                            formalin_count += 1
                    self.skipped_formalin_in_binary += formalin_count
                    continue

                quality_idx = self.quality_to_idx[quality_name]

                # 构造联合标签，例如：
                # binary: 5 fruits x 2 quality = 10 classes
                # three_class: 5 fruits x 3 quality = 15 classes
                combined_label = fruit_idx * len(self.quality_to_idx) + quality_idx

                for img_file in sorted(quality_entry.iterdir()):
                    if not img_file.is_file():
                        continue
                    if not self._is_image_file(img_file):
                        self.skipped_non_image_files += 1
                        continue

                    self.samples.append(
                        (
                            str(img_file),
                            fruit_idx,
                            quality_idx,
                            combined_label,
                            fruit_name,
                            quality_name,
                        )
                    )

                    self.stats_by_fruit_quality[(fruit_name, quality_name)] += 1
                    self.stats_by_quality[quality_name] += 1
                    self.stats_by_fruit[fruit_name] += 1

    def _print_summary(self):
        print("=" * 80)
        print(f"[FruitOriginal] root_dir = {self.root_dir}")
        print(f"[FruitOriginal] quality_mode = {self.quality_mode}")
        print(f"[FruitOriginal] stage = {self.stage}")
        print(f"[FruitOriginal] total valid images = {len(self.samples)}")
        print(f"[FruitOriginal] fruits ({len(self.fruit_to_idx)}): {list(self.fruit_to_idx.keys())}")
        print(f"[FruitOriginal] quality_to_idx = {self.quality_to_idx}")

        print("\n[Count by fruit]")
        for fruit_name in sorted(self.stats_by_fruit.keys()):
            print(f"  {fruit_name:<10s}: {self.stats_by_fruit[fruit_name]}")

        print("\n[Count by quality]")
        for quality_name in sorted(self.stats_by_quality.keys()):
            print(f"  {quality_name:<15s}: {self.stats_by_quality[quality_name]}")

        print("\n[Count by fruit x quality]")
        for fruit_name in sorted(self.fruit_to_idx.keys()):
            for quality_name in self.quality_to_idx.keys():
                c = self.stats_by_fruit_quality.get((fruit_name, quality_name), 0)
                print(f"  {fruit_name:<10s} | {quality_name:<15s}: {c}")

        if self.quality_mode == "binary":
            print(f"\n[Skipped Formalin-mixed in binary mode] = {self.skipped_formalin_in_binary}")

        print(f"[Skipped non-image files] = {self.skipped_non_image_files}")

        if self.skipped_unknown_quality_dirs:
            print("[Skipped unknown quality dirs]")
            for p in self.skipped_unknown_quality_dirs:
                print(f"  {p}")

        print("=" * 80)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, fruit_label, quality_label, combined_label, fruit_name, quality_name = self.samples[idx]

        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        outputs = [img, fruit_label, quality_label]

        if self.return_combined_label:
            outputs.append(combined_label)

        if self.return_path:
            outputs.append(path)

        return tuple(outputs)

    def get_class_names(self):
        return {
            "fruit_to_idx": self.fruit_to_idx,
            "idx_to_fruit": self.idx_to_fruit,
            "quality_to_idx": self.quality_to_idx,
            "idx_to_quality": self.idx_to_quality,
        }

    def summary_dict(self):
        return {
            "num_samples": len(self.samples),
            "fruit_to_idx": self.fruit_to_idx,
            "quality_to_idx": self.quality_to_idx,
            "stats_by_fruit": dict(self.stats_by_fruit),
            "stats_by_quality": dict(self.stats_by_quality),
            "stats_by_fruit_quality": dict(self.stats_by_fruit_quality),
            "skipped_non_image_files": self.skipped_non_image_files,
            "skipped_formalin_in_binary": self.skipped_formalin_in_binary,
            "skipped_unknown_quality_dirs": self.skipped_unknown_quality_dirs,
        }


if __name__ == "__main__":
    root = "/home/xyc/GNN_FFFFFF/base/GT/datasets/Fruits Original"

    print("\n===== Binary mode: exclude Formalin-mixed =====")
    ds_binary = FruitOriginal(
        root_dir=root,
        transform=None,
        quality_mode="binary",
        return_combined_label=True,
        return_path=True,
        verbose=True,
    )
    print(f"Binary dataset size = {len(ds_binary)}")

    print("\n===== Three-class mode: keep Formalin-mixed =====")
    ds_three = FruitOriginal(
        root_dir=root,
        transform=None,
        quality_mode="three_class",
        return_combined_label=True,
        return_path=True,
        verbose=True,
    )
    print(f"Three-class dataset size = {len(ds_three)}")
