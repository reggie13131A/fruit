import os
import sys
import torch
import torch.nn as nn

current_file_path = os.path.abspath(__file__)
downstream_dir = os.path.dirname(current_file_path)
GT_dir = os.path.dirname(downstream_dir)
sys.path.append(GT_dir)

from backbones import (
    build_resnet18_backbone,
    build_mae_vit_backbone,
    build_dinov2_vit,   # 这里改：引入 dinov2 专用 builder
)


def load_pretrained_backbone(
    ckpt_path: str,
    algo: str = "dino",
    backbone_name: str = "vit_base_patch16_224",
):
    """
    支持 DINO、BYOL、MoCo v3、MAE、DINOv2 的预训练权重加载。

    - DINO / BYOL / MoCo v3: 默认按 ResNet18 backbone 加载
    - MAE: 按 ViT backbone 加载
    - DINOv2: 按 DINOv2 的 ViT backbone 加载

    参数
    ----------
    ckpt_path : str
        checkpoint 路径
    algo : str
        算法名，可选: dino / dinov2 / byol / mocov3 / mae
    backbone_name : str
        当 algo == "mae" 或 "dinov2" 时使用的 ViT backbone 名称
    """
    checkpoint = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    state_dict = checkpoint["state_dict"]

    algo = algo.lower()

    # ====================== 1) 根据算法定义候选前缀 ======================
    if algo == "dino":
        prefix_candidates = [
            "teacher_backbone.",   # DINO teacher (推荐)
            "backbone.",
        ]
    elif algo == "dinov2":
        prefix_candidates = [
            "teacher_backbone.",   # DINOv2 teacher (推荐)
            "backbone.",
        ]
    elif algo == "byol":
        prefix_candidates = [
            "backbone_m.",         # BYOL momentum encoder (推荐)
            "backbone.",
        ]
    elif algo == "mocov3":
        prefix_candidates = [
            "model.backbone_m.",   # MoCo v3 momentum encoder (最推荐)
            "model.backbone.",     # student backbone
            "backbone_m.",
            "backbone.",
        ]
    elif algo == "mae":
        prefix_candidates = [
            "backbone.",
        ]
    else:
        prefix_candidates = ["backbone.", "model.backbone."]

    # ====================== 2) 提取 backbone 权重 ======================
    backbone_state = {}
    prefix_used = None

    for prefix in prefix_candidates:
        candidate_state = {}
        for k, v in state_dict.items():
            if k.startswith(prefix):
                new_k = k[len(prefix):]
                candidate_state[new_k] = v

        if candidate_state:
            backbone_state = candidate_state
            prefix_used = prefix
            print(f"✅ 成功匹配前缀: {prefix}")
            break

    if not backbone_state:
        raise ValueError(
            f"无法在 checkpoint 中找到 backbone 权重！\n"
            f"算法: {algo}\n"
            f"已尝试的前缀: {prefix_candidates}\n"
            f"checkpoint 中的前 20 个键: {list(state_dict.keys())[:20]}"
        )

    # ====================== 3) 根据算法构建 backbone ======================
    if algo == "mae":
        backbone, feat_dim = build_mae_vit_backbone(backbone_name)

        adapted_state = {}
        for k, v in backbone_state.items():
            new_k = k
            if new_k.startswith("vit."):
                new_k = new_k[len("vit."):]

            if new_k in ["head.weight", "head.bias"]:
                continue

            adapted_state[new_k] = v

        backbone_state = adapted_state

        msg = backbone.load_state_dict(backbone_state, strict=False)

        print(f"✅ 成功加载 {algo.upper()} backbone")
        print(f"   使用前缀 → {prefix_used}")
        print(f"   MAE backbone → {backbone_name}")
        print(f"   特征维度 → {feat_dim}")
        print(f"   加载参数数量 → {len(backbone_state)}")

        if len(msg.missing_keys) > 0:
            print("⚠ missing_keys:")
            for k in msg.missing_keys:
                print("   ", k)

        if len(msg.unexpected_keys) > 0:
            print("⚠ unexpected_keys:")
            for k in msg.unexpected_keys:
                print("   ", k)

        return backbone, feat_dim

    elif algo == "dinov2":
        backbone, feat_dim = build_dinov2_vit(backbone_name)

        adapted_state = {}
        for k, v in backbone_state.items():
            new_k = k
            if new_k.startswith("vit."):
                new_k = new_k[len("vit."):]

            if new_k in ["head.weight", "head.bias"]:
                continue

            adapted_state[new_k] = v

        backbone_state = adapted_state

        msg = backbone.load_state_dict(backbone_state, strict=False)

        print(f"✅ 成功加载 {algo.upper()} backbone")
        print(f"   使用前缀 → {prefix_used}")
        print(f"   DINOv2 backbone → {backbone_name}")
        print(f"   特征维度 → {feat_dim}")
        print(f"   加载参数数量 → {len(backbone_state)}")

        if len(msg.missing_keys) > 0:
            print("⚠ missing_keys:")
            for k in msg.missing_keys:
                print("   ", k)

        if len(msg.unexpected_keys) > 0:
            print("⚠ unexpected_keys:")
            for k in msg.unexpected_keys:
                print("   ", k)

        return backbone, feat_dim

    else:
        backbone, feat_dim = build_resnet18_backbone()
        backbone.load_state_dict(backbone_state, strict=True)

        print(f"✅ 成功加载 {algo.upper()} backbone")
        print(f"   使用前缀 → {prefix_used}")
        print(f"   特征维度 → {feat_dim}")
        print(f"   加载参数数量 → {len(backbone_state)}")

        return backbone, feat_dim