import torch
import pytorch_lightning as pl

from lightly.loss import VICRegLoss

# 兼容不同 lightly 版本：
# 新一些的版本里应从 lightly.models.modules.heads 导入 VICRegProjectionHead
# 如果本地版本较旧，就退化到 Barlow Twins 的 projector（结构一致）
try:
    from lightly.models.modules.heads import VICRegProjectionHead
except ImportError:
    from lightly.models.modules.heads import (
        BarlowTwinsProjectionHead as VICRegProjectionHead,
    )

from registry import register_algo
from backbones import build_resnet18_backbone


class VICRegModule(pl.LightningModule):
    """
    Minimal VICReg with:
      - student backbone only
      - two augmented views
      - VICReg loss on projected features

    Expected batch format:
      (views, dummy_label, path)
    where views = [view1, view2]
    """

    def __init__(
        self,
        lr: float,
        max_epochs: int,
        proj_hidden_dim: int = 2048,
        proj_output_dim: int = 2048,
        proj_num_layers: int = 2,
        sim_coeff: float = 25.0,
        std_coeff: float = 25.0,
        cov_coeff: float = 1.0,
        weight_decay: float = 1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        # backbone
        self.backbone, feat_dim = build_resnet18_backbone()

        # projection head
        self.projection_head = VICRegProjectionHead(
            input_dim=feat_dim,
            hidden_dim=proj_hidden_dim,
            output_dim=proj_output_dim,
            num_layers=proj_num_layers,
        )

        # loss
        self.criterion = VICRegLoss(
            lambda_param=sim_coeff,
            mu_param=std_coeff,
            nu_param=cov_coeff,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        For downstream feature extraction:
        return backbone features instead of projector output.
        """
        feat = self.backbone(x).flatten(start_dim=1)
        return feat

    def forward_projected(self, x: torch.Tensor):
        feat = self.backbone(x).flatten(start_dim=1)
        z = self.projection_head(feat)
        return feat, z

    def training_step(self, batch, batch_idx):
        views, _, _ = batch

        if not isinstance(views, (list, tuple)) or len(views) != 2:
            raise RuntimeError("VICReg expects exactly 2 augmented views.")

        x0, x1 = views

        _, z0 = self.forward_projected(x0)
        _, z1 = self.forward_projected(x1)

        loss = self.criterion(z0, z1)

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )


@register_algo("vicreg")
def build_vicreg(**kwargs):
    return VICRegModule(**kwargs)