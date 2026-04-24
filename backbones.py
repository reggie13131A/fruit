import torch.nn as nn
import torchvision

from timm.models.vision_transformer import (
    vit_small_patch16_224,
    vit_base_patch16_224,
)


def build_resnet18_backbone():
    model = torchvision.models.resnet18(weights=None)
    backbone = nn.Sequential(*list(model.children())[:-1])
    feat_dim = 512
    return backbone, feat_dim


def build_resnet50_backbone():
    model = torchvision.models.resnet50(weights=None)
    backbone = nn.Sequential(*list(model.children())[:-1])
    feat_dim = 2048
    return backbone, feat_dim


def build_vit_small_patch16_backbone():
    """
    ViT-S/16 for MAE-style training.
    Output embed dim = 384.
    """
    vit = vit_small_patch16_224(pretrained=False)
    feat_dim = vit.embed_dim
    return vit, feat_dim


def build_vit_base_patch16_backbone():
    """
    ViT-B/16 for MAE-style training.
    Output embed dim = 768.
    """
    vit = vit_base_patch16_224(pretrained=False)
    feat_dim = vit.embed_dim
    return vit, feat_dim


def build_dinov2_vit(backbone_name: str):
    if backbone_name == "vit_small_patch16_224":
        vit = vit_small_patch16_224(
            pretrained=False,
            pos_embed="learn",
            dynamic_img_size=True,
            init_values=1e-5,
        )
        return vit, vit.embed_dim

    if backbone_name == "vit_base_patch16_224":
        vit = vit_base_patch16_224(
            pretrained=False,
            pos_embed="learn",
            dynamic_img_size=True,
            init_values=1e-5,
        )
        return vit, vit.embed_dim

    raise ValueError(
        f"Unsupported DINOv2 backbone: {backbone_name}. "
        f"Choose from ['vit_small_patch16_224', 'vit_base_patch16_224']"
    )


def build_mae_vit_backbone(backbone_name: str = "vit_small_patch16_224"):
    """
    MAE-specific ViT builder.

    Supported:
      - vit_small_patch16_224
      - vit_base_patch16_224
    """
    if backbone_name == "vit_small_patch16_224":
        return build_vit_small_patch16_backbone()
    elif backbone_name == "vit_base_patch16_224":
        return build_vit_base_patch16_backbone()
    else:
        raise ValueError(
            f"Unsupported MAE backbone: {backbone_name}. "
            f"Choose from ['vit_small_patch16_224', 'vit_base_patch16_224']"
        )