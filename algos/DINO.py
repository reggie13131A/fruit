# ssl/algos/dino.py
import copy

import torch
import torch.nn as nn
import pytorch_lightning as pl

from lightly.loss import DINOLoss
from lightly.models.modules import DINOProjectionHead
from lightly.models.utils import deactivate_requires_grad, update_momentum
from lightly.utils.scheduler import cosine_schedule

from registry import register_algo
from backbones import build_resnet18_backbone


class DINOModule(pl.LightningModule):
    """
    Minimal DINO (self-distillation) with:
      - student backbone + head
      - teacher backbone + head (EMA)
      - multi-crop views (2 global + N local) provided by transform
    """

    def __init__(
        self,
        lr: float,
        max_epochs: int,
        momentum_base: float = 0.996,
        momentum_final: float = 1.0,
        out_dim: int = 65536,
        warmup_teacher_temp_epochs: int = 10,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.backbone, feat_dim = build_resnet18_backbone()

        # DINO head (projection)
        # in_dim -> hidden_dim -> bottleneck_dim -> out_dim
        self.student_head = DINOProjectionHead(
            input_dim=feat_dim,
            hidden_dim=2048,
            bottleneck_dim=256,
            output_dim=out_dim,
            freeze_last_layer=1,  # common in DINO
        )

        # teacher = EMA copy - 使用 state_dict 复制而不是 deep copy
        self.teacher_backbone = copy.deepcopy(self.backbone)
        
        # 修改这里的复制逻辑，避免对含有 weight_norm 的模块进行 deep copy
        self.teacher_head = DINOProjectionHead(
            input_dim=feat_dim,
            hidden_dim=2048,
            bottleneck_dim=256,
            output_dim=out_dim,
            freeze_last_layer=1,  # common in DINO
        )
        # 手动复制参数
        self.teacher_head.load_state_dict(self.student_head.state_dict())
        
        deactivate_requires_grad(self.teacher_backbone)
        deactivate_requires_grad(self.teacher_head)

        # DINO loss
        self.criterion = DINOLoss(
            output_dim=out_dim,
            warmup_teacher_temp_epochs=warmup_teacher_temp_epochs,
            teacher_temp=teacher_temp,
            student_temp=student_temp,
        )

    def forward_student(self, x: torch.Tensor) -> torch.Tensor:
        y = self.backbone(x).flatten(1)
        return self.student_head(y)

    @torch.no_grad()
    def forward_teacher(self, x: torch.Tensor) -> torch.Tensor:
        y = self.teacher_backbone(x).flatten(1)
        return self.teacher_head(y)

    def training_step(self, batch, batch_idx):
        # Dataset returns: (views, dummy_label, path)
        views, _, _ = batch

        # views is a list of tensors (multi-crop): [v1, v2, v3, ...]
        if not isinstance(views, (list, tuple)) or len(views) < 2:
            raise RuntimeError("DINO expects multi-crop views (list of >=2 tensors).")

        # EMA update for teacher
        m = cosine_schedule(
            self.current_epoch,
            self.hparams.max_epochs,
            self.hparams.momentum_base,
            self.hparams.momentum_final,
        )
        update_momentum(self.backbone, self.teacher_backbone, m=m)
        update_momentum(self.student_head, self.teacher_head, m=m)

        # Teacher only on 2 global crops (standard DINO)
        # Student on all crops
        global_views = views[:2]
        teacher_out = [self.forward_teacher(v) for v in global_views]
        student_out = [self.forward_student(v) for v in views]

        # DINOLoss expects lists
        loss = self.criterion(teacher_out, student_out, epoch=self.current_epoch)

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("ema_m", torch.tensor(m, device=self.device), on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-4)


@register_algo("dino")
def build_dino(**kwargs):
    return DINOModule(**kwargs)