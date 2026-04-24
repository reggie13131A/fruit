from typing import Tuple
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode


class BYOLPaperTwoViewTransform:
    def __init__(self, input_size: int = 224):
        self.t1 = self._build_view(
            input_size=input_size,
            blur_p=1.0,
            solarize_p=0.0,
        )
        self.t2 = self._build_view(
            input_size=input_size,
            blur_p=0.1,
            solarize_p=0.2,
        )

    @staticmethod
    def _build_view(input_size: int, blur_p: float, solarize_p: float) -> T.Compose:
        color_jitter = T.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1
        )

        return T.Compose([
            # random cropping (prob=1.0)
            T.RandomResizedCrop(
                size=input_size,
                scale=(0.08, 1.0),
                ratio=(3.0 / 4.0, 4.0 / 3.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            # optional left-right flip
            T.RandomHorizontalFlip(p=0.5),
            # color jittering with prob 0.8
            T.RandomApply([color_jitter], p=0.8),
            # color dropping (grayscale) with prob 0.2
            T.RandomGrayscale(p=0.2),
            # gaussian blurring (kernel 23, sigma U[0.1, 2.0]) with view-specific prob
            T.RandomApply(
                [T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))],
                p=float(blur_p),
            ),
            # solarization with view-specific prob (threshold 0.5)
            T.RandomSolarize(threshold=0.5, p=float(solarize_p)),
            # to tensor + ImageNet normalization
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __call__(self, img):
        return self.t1(img), self.t2(img)


class DINOMultiCropTransform:
    """
    Returns a list of views:
      [global_1, global_2, local_1, ..., local_N]

    This is the standard DINO pattern:
      - 2 global crops (e.g., 224)
      - N local crops (e.g., 96)
    """
    def __init__(
        self,
        global_size: int = 224,
        local_size: int = 96,
        local_crops_number: int = 6,
    ):
        self.global_t = self._build_crop(global_size, scale=(0.4, 1.0), blur_p=1.0, solarize_p=0.0)
        self.global_t2 = self._build_crop(global_size, scale=(0.4, 1.0), blur_p=0.1, solarize_p=0.2)
        self.local_t = self._build_crop(local_size, scale=(0.05, 0.4), blur_p=0.5, solarize_p=0.0)
        self.local_crops_number = int(local_crops_number)

    @staticmethod
    def _build_crop(size: int, scale, blur_p: float, solarize_p: float) -> T.Compose:
        color_jitter = T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)
        return T.Compose([
            T.RandomResizedCrop(
                size=size,
                scale=scale,
                ratio=(3.0 / 4.0, 4.0 / 3.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([color_jitter], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomApply([T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=float(blur_p)),
            T.RandomSolarize(threshold=0.5, p=float(solarize_p)),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __call__(self, img):
        views = [self.global_t(img), self.global_t2(img)]
        for _ in range(self.local_crops_number):
            views.append(self.local_t(img))
        return views


def build_dino_transform(
    input_size: int = 224,
    local_size: int = 96,
    local_crops_number: int = 6,
) -> DINOMultiCropTransform:
    return DINOMultiCropTransform(
        global_size=input_size,
        local_size=local_size,
        local_crops_number=local_crops_number,
    )

def build_byol_transform(input_size: int = 224) -> BYOLPaperTwoViewTransform:
    return BYOLPaperTwoViewTransform(input_size=input_size)


class MAEPaperSingleViewTransform:
    """
    Returns a list with a single view:
      [view]

    MAE-style default augmentation is intentionally much simpler than
    contrastive / self-distillation methods.
    """
    def __init__(self, input_size: int = 224):
        self.t = T.Compose([
            T.RandomResizedCrop(
                size=input_size,
                scale=(0.2, 1.0),
                ratio=(3.0 / 4.0, 4.0 / 3.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

    def __call__(self, img):
        return [self.t(img)]


def build_mae_transform(input_size: int = 224) -> MAEPaperSingleViewTransform:
    return MAEPaperSingleViewTransform(input_size=input_size)


class DINOv2MultiCropTransform:
    """
    DINOv2-style multi-crop transform.
    Returns:
      [global_1, global_2, local_1, ..., local_N]
    """

    def __init__(
        self,
        global_size: int = 224,
        local_size: int = 96,
        local_crops_number: int = 8,
    ):
        # closer to Lightly's small-GPU DINOv2 example defaults
        self.global_t1 = self._build_crop(
            size=global_size,
            scale=(0.32, 1.0),
            blur_p=1.0,
            solarize_p=0.0,
        )
        self.global_t2 = self._build_crop(
            size=global_size,
            scale=(0.32, 1.0),
            blur_p=0.1,
            solarize_p=0.2,
        )
        self.local_t = self._build_crop(
            size=local_size,
            scale=(0.05, 0.32),
            blur_p=0.5,
            solarize_p=0.0,
        )
        self.local_crops_number = int(local_crops_number)

    @staticmethod
    def _build_crop(size: int, scale, blur_p: float, solarize_p: float) -> T.Compose:
        color_jitter = T.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.2,
            hue=0.1,
        )
        return T.Compose([
            T.RandomResizedCrop(
                size=size,
                scale=scale,
                ratio=(3.0 / 4.0, 4.0 / 3.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([color_jitter], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomApply(
                [T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))],
                p=float(blur_p),
            ),
            T.RandomSolarize(threshold=0.5, p=float(solarize_p)),
            T.ToTensor(),
            T.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

    def __call__(self, img):
        views = [self.global_t1(img), self.global_t2(img)]
        for _ in range(self.local_crops_number):
            views.append(self.local_t(img))
        return views


def build_dinov2_transform(
    input_size: int = 224,
    local_size: int = 96,
    local_crops_number: int = 8,
) -> DINOv2MultiCropTransform:
    return DINOv2MultiCropTransform(
        global_size=input_size,
        local_size=local_size,
        local_crops_number=local_crops_number,
    )