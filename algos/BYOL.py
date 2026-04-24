# ssl/algos/byol.py
import copy
import torch
import torch.nn as nn
import pytorch_lightning as pl

from lightly.loss import NegativeCosineSimilarity
from lightly.models.modules import BYOLProjectionHead, BYOLPredictionHead
from lightly.models.utils import deactivate_requires_grad, update_momentum
from lightly.utils.scheduler import cosine_schedule

from registry import register_algo
from backbones import build_resnet18_backbone


class BYOLModule(pl.LightningModule):
    """
    Minimal BYOL implementation (online + target EMA).
    Loss is NegativeCosineSimilarity, so "better" => loss becomes more negative.
    """
    def __init__(
        self,
        lr: float,
        max_epochs: int,
        momentum_base: float = 0.996,
        momentum_final: float = 1.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.backbone, feat_dim = build_resnet18_backbone()

        self.projection_head = BYOLProjectionHead(feat_dim, 1024, 256)
        self.prediction_head = BYOLPredictionHead(256, 1024, 256)

        # target networks (EMA)
        self.backbone_m = copy.deepcopy(self.backbone)
        self.projection_head_m = copy.deepcopy(self.projection_head)
        deactivate_requires_grad(self.backbone_m)
        deactivate_requires_grad(self.projection_head_m)

        self.criterion = NegativeCosineSimilarity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.backbone(x).flatten(1)
        z = self.projection_head(y)
        p = self.prediction_head(z)
        return p

    @torch.no_grad()
    def forward_target(self, x: torch.Tensor) -> torch.Tensor:
        y = self.backbone_m(x).flatten(1)
        z = self.projection_head_m(y)
        return z.detach()

    def training_step(self, batch, batch_idx):
        (x0, x1), _, _ = batch

        # cosine schedule for EMA momentum
        m = cosine_schedule(
            self.current_epoch,
            self.hparams.max_epochs,
            self.hparams.momentum_base,
            self.hparams.momentum_final,
        )
        update_momentum(self.backbone, self.backbone_m, m=m)
        update_momentum(self.projection_head, self.projection_head_m, m=m)

        p0 = self.forward(x0)
        z1 = self.forward_target(x1)

        p1 = self.forward(x1)
        z0 = self.forward_target(x0)

        loss = 0.5 * (self.criterion(p0, z1) + self.criterion(p1, z0))
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("ema_m", torch.tensor(m, device=self.device), on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=self.hparams.lr, momentum=0.9)


@register_algo("byol")
def build_byol(**kwargs):
    return BYOLModule(**kwargs)