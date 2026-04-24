import torch
import torch.nn as nn
import pytorch_lightning as pl

from lightly.models import utils
from lightly.models.modules import MAEDecoderTIMM, MaskedVisionTransformerTIMM

from registry import register_algo
from backbones import build_mae_vit_backbone


class MAEModule(pl.LightningModule):
    """
    Minimal MAE (Masked Autoencoder) with:
      - ViT encoder
      - lightweight decoder
      - single-view input
      - random token masking + pixel reconstruction

    Expected batch format:
      (views, dummy_label, path)
    where views is a list of length 1:
      [image_tensor]
    """

    def __init__(
        self,
        lr: float,
        max_epochs: int,
        backbone_name: str = "vit_small_patch16_224",
        decoder_dim: int = 512,
        decoder_depth: int = 1,
        decoder_num_heads: int = 16,
        mask_ratio: float = 0.75,
        weight_decay: float = 0.05,
    ):
        super().__init__()
        self.save_hyperparameters()

        vit, feat_dim = build_mae_vit_backbone(backbone_name=backbone_name)

        self.mask_ratio = float(mask_ratio)
        self.patch_size = vit.patch_embed.patch_size[0]
        self.backbone = MaskedVisionTransformerTIMM(vit=vit)
        self.sequence_length = self.backbone.sequence_length

        self.decoder = MAEDecoderTIMM(
            num_patches=vit.patch_embed.num_patches,
            patch_size=self.patch_size,
            embed_dim=feat_dim,
            decoder_embed_dim=decoder_dim,
            decoder_depth=decoder_depth,
            decoder_num_heads=decoder_num_heads,
            mlp_ratio=4.0,
            proj_drop_rate=0.0,
            attn_drop_rate=0.0,
        )

        self.criterion = nn.MSELoss()

    def forward_encoder(self, images: torch.Tensor, idx_keep=None) -> torch.Tensor:
        return self.backbone.encode(images=images, idx_keep=idx_keep)

    def forward_decoder(
        self,
        x_encoded: torch.Tensor,
        idx_keep: torch.Tensor,
        idx_mask: torch.Tensor,
    ) -> torch.Tensor:
        # build decoder input
        batch_size = x_encoded.shape[0]
        x_decode = self.decoder.embed(x_encoded)

        x_masked = utils.repeat_token(
            self.decoder.mask_token,
            (batch_size, self.sequence_length),
        )
        x_masked = utils.set_at_index(
            x_masked,
            idx_keep,
            x_decode.type_as(x_masked),
        )

        # decoder forward pass
        x_decoded = self.decoder.decode(x_masked)

        # predict pixel values for masked tokens
        x_pred = utils.get_at_index(x_decoded, idx_mask)
        x_pred = self.decoder.predict(x_pred)
        return x_pred

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        For downstream embedding extraction:
        return unmasked CLS token from the encoder.
        """
        x_encoded = self.forward_encoder(images=x, idx_keep=None)
        cls_token = x_encoded[:, 0]
        return cls_token

    def training_step(self, batch, batch_idx):
        views, _, _ = batch

        if not isinstance(views, (list, tuple)) or len(views) != 1:
            raise RuntimeError("MAE expects a single-view transform returning [image].")

        images = views[0]
        batch_size = images.shape[0]

        idx_keep, idx_mask = utils.random_token_mask(
            size=(batch_size, self.sequence_length),
            mask_ratio=self.mask_ratio,
            device=images.device,
        )

        x_encoded = self.forward_encoder(images=images, idx_keep=idx_keep)
        x_pred = self.forward_decoder(
            x_encoded=x_encoded,
            idx_keep=idx_keep,
            idx_mask=idx_mask,
        )

        # patchify original images
        patches = utils.patchify(images, self.patch_size)

        # idx_mask includes the class token offset, so subtract 1 for image patches
        target = utils.get_at_index(patches, idx_mask - 1)

        loss = self.criterion(x_pred, target)

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )


@register_algo("mae")
def build_mae(**kwargs):
    return MAEModule(**kwargs)