# algos/DINOv2.py
import copy
from functools import partial

import pytorch_lightning as pl
import torch
from torch import nn
from torch.optim import AdamW

from timm.models.vision_transformer import (
    vit_small_patch16_224,
    vit_base_patch16_224,
)

from lightly.loss import DINOLoss, IBOTPatchLoss, KoLeoLoss
from lightly.models.modules import DINOv2ProjectionHead, MaskedVisionTransformerTIMM
from lightly.models.utils import (
    random_block_mask,
    update_drop_path_rate,
    update_momentum,
)
from lightly.utils.scheduler import cosine_schedule, linear_warmup_schedule

from registry import register_algo


def freeze_eval_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False
    module.eval()


class DINOv2Head(nn.Module):
    def __init__(
        self,
        dino_head: DINOv2ProjectionHead,
        ibot_head: DINOv2ProjectionHead,
    ) -> None:
        super().__init__()
        self.dino_head = dino_head
        self.ibot_head = ibot_head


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


class DINOv2Module(pl.LightningModule):
    """
    Small-data / single-GPU friendly DINOv2-style implementation.

    Expected batch format:
      (views, dummy_label, path)
    where views is:
      [global_1, global_2, local_1, ..., local_N]
    """

    def __init__(
        self,
        lr: float,
        max_epochs: int,
        backbone_name: str = "vit_small_patch16_224",
        projection_hidden_dim: int = 2048,
        projection_bottleneck_dim: int = 256,
        projection_output_dim: int = 65536,
        momentum_base: float = 0.996,
        momentum_final: float = 1.0,
        teacher_temp_start: float = 0.04,
        teacher_temp_end: float = 0.07,
        teacher_temp_warmup_epochs: int = 10,
        student_temp: float = 0.1,
        drop_path_rate: float = 0.1,
        ibot_weight: float = 1.0,
        koleo_weight: float = 0.1,
        ibot_separate_head: bool = False,
        weight_decay: float = 1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        # ------------------------------------------------------------------
        # Backbones
        # ------------------------------------------------------------------
        vit_teacher, feat_dim = build_dinov2_vit(backbone_name=backbone_name)

        self.teacher_backbone = MaskedVisionTransformerTIMM(
            vit=vit_teacher,
            antialias=False,
            pos_embed_initialization="skip",
        )
        self.student_backbone = copy.deepcopy(self.teacher_backbone)

        update_drop_path_rate(
            self.student_backbone.vit,
            drop_path_rate=drop_path_rate,
            mode="uniform",
        )
        freeze_eval_module(self.teacher_backbone)

        # ------------------------------------------------------------------
        # Heads
        # ------------------------------------------------------------------
        head_builder = partial(
            DINOv2ProjectionHead,
            input_dim=feat_dim,
            hidden_dim=projection_hidden_dim,
            bottleneck_dim=projection_bottleneck_dim,
            output_dim=projection_output_dim,
            batch_norm=False,
        )

        teacher_dino_head = head_builder()
        student_dino_head = head_builder()

        if ibot_separate_head:
            teacher_ibot_head = head_builder()
            student_ibot_head = head_builder()
        else:
            teacher_ibot_head = teacher_dino_head
            student_ibot_head = student_dino_head

        self.teacher_head = DINOv2Head(
            dino_head=teacher_dino_head,
            ibot_head=teacher_ibot_head,
        )
        self.student_head = DINOv2Head(
            dino_head=student_dino_head,
            ibot_head=student_ibot_head,
        )

        freeze_eval_module(self.teacher_head)

        # ------------------------------------------------------------------
        # Losses
        # ------------------------------------------------------------------
        self.dino_criterion = DINOLoss(output_dim=projection_output_dim)
        self.ibot_criterion = IBOTPatchLoss()
        self.koleo_criterion = KoLeoLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        For downstream feature extraction:
        return teacher CLS token features.
        """
        feats = self.teacher_backbone.encode(x)
        cls_token = feats[:, 0]
        return cls_token

    @torch.no_grad()
    def forward_teacher(self, x: torch.Tensor):
        features = self.teacher_backbone.encode(x)
        cls_tokens = features[:, 0]
        return cls_tokens, features

    def forward_student(self, x: torch.Tensor, mask: torch.Tensor | None):
        features = self.student_backbone.encode(x, mask=mask)
        cls_tokens = features[:, 0]
        masked_features = None if mask is None else features[mask]
        return cls_tokens, masked_features

    def training_step(self, batch, batch_idx):
        views, _, _ = batch

        if not isinstance(views, (list, tuple)) or len(views) < 2:
            raise RuntimeError(
                "DINOv2 expects multi-crop views: [global1, global2, local1, ...]."
            )

        global_views = torch.cat(views[:2], dim=0)
        local_views = torch.cat(views[2:], dim=0) if len(views) > 2 else None

        # ------------------------------------------------------------------
        # Masking
        # ------------------------------------------------------------------
        batch_size = global_views.shape[0]
        sequence_length = self.teacher_backbone.sequence_length

        mask = global_views.new_zeros((batch_size, sequence_length), dtype=torch.bool)

        # patch grid size (without cls token)
        H, W = self.teacher_backbone.vit.patch_embed.grid_size
        assert (
            H * W == sequence_length - 1
        ), f"Unexpected grid size: {H}x{W}, sequence_length {sequence_length}"

        # IMPORTANT:
        # random_block_mask expects size=(B, H, W), not (B, num_patches),
        # and does not accept mask_ratio in your Lightly version.
        block_mask = random_block_mask(
            size=(batch_size, H, W),
            device=mask.device,
        )
        mask[:, 1:] = block_mask.flatten(start_dim=1)

        # ------------------------------------------------------------------
        # Teacher forward
        # ------------------------------------------------------------------
        with torch.no_grad():
            teacher_cls_token, teacher_features = self.forward_teacher(global_views)
            teacher_cls_out = self.teacher_head.dino_head(teacher_cls_token)
            teacher_masked_out = self.teacher_head.ibot_head(teacher_features[mask])

        # ------------------------------------------------------------------
        # Student forward
        # ------------------------------------------------------------------
        student_global_cls_token, student_global_masked_features = self.forward_student(
            global_views, mask=mask
        )

        if student_global_masked_features is None:
            raise RuntimeError("student_global_masked_features should not be None.")

        student_global_cls_out = self.student_head.dino_head(student_global_cls_token)
        student_global_masked_out = self.student_head.ibot_head(
            student_global_masked_features
        )

        if local_views is not None:
            student_local_cls_token, _ = self.forward_student(local_views, mask=None)
            student_local_cls_out = self.student_head.dino_head(student_local_cls_token)
            student_cls_out = torch.cat(
                [student_global_cls_out, student_local_cls_out], dim=0
            )
        else:
            student_cls_out = student_global_cls_out

        # ------------------------------------------------------------------
        # Temperature schedule
        # ------------------------------------------------------------------
        total_steps = max(1, self.trainer.estimated_stepping_batches)
        warmup_steps = max(
            1,
            int(
                self.hparams.teacher_temp_warmup_epochs
                / self.hparams.max_epochs
                * total_steps
            ),
        )

        teacher_temp = linear_warmup_schedule(
            step=self.trainer.global_step,
            warmup_steps=warmup_steps,
            start_value=self.hparams.teacher_temp_start,
            end_value=self.hparams.teacher_temp_end,
        )

        # ------------------------------------------------------------------
        # Losses
        # ------------------------------------------------------------------
        dino_loss = self.dino_criterion(
            teacher_out=teacher_cls_out.chunk(2),
            student_out=student_cls_out.chunk(len(views)),
            teacher_temp=teacher_temp,
        )

        ibot_loss = self.ibot_criterion(
            teacher_out=teacher_masked_out,
            student_out=student_global_masked_out,
            mask=block_mask,
            teacher_temp=teacher_temp,
        )

        koleo_loss = self.hparams.koleo_weight * sum(
            self.koleo_criterion(t) for t in student_global_cls_token.chunk(2)
        )

        loss = dino_loss + self.hparams.ibot_weight * ibot_loss + koleo_loss

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("dino_loss", dino_loss, on_step=True, on_epoch=True)
        self.log("ibot_loss", ibot_loss, on_step=True, on_epoch=True)
        self.log("koleo_loss", koleo_loss, on_step=True, on_epoch=True)
        self.log(
            "teacher_temp",
            torch.tensor(float(teacher_temp), device=self.device),
            on_step=False,
            on_epoch=True,
        )
        return loss

    def configure_optimizers(self):
        return AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )

    def on_train_batch_end(self, outputs, batch, batch_idx):
        total_steps = max(1, self.trainer.estimated_stepping_batches)

        momentum = cosine_schedule(
            step=self.trainer.global_step,
            max_steps=total_steps,
            start_value=self.hparams.momentum_base,
            end_value=self.hparams.momentum_final,
        )

        update_momentum(self.student_backbone, self.teacher_backbone, m=momentum)
        update_momentum(self.student_head, self.teacher_head, m=momentum)

        self.log(
            "ema_m",
            torch.tensor(float(momentum), device=self.device),
            on_step=False,
            on_epoch=True,
        )

        return super().on_train_batch_end(outputs, batch, batch_idx)


@register_algo("dinov2")
def build_dinov2(**kwargs):
    return DINOv2Module(**kwargs)