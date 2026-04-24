# ssl/algos/mocov3.py
import torch
from lightly.models import MoCo
from lightly.utils.scheduler import cosine_schedule
import pytorch_lightning as pl

from registry import register_algo
from backbones import build_resnet18_backbone


class MoCoV3Module(pl.LightningModule):
    def __init__(
        self,
        lr: float,
        max_epochs: int,
        momentum_base: float = 0.996,
        momentum_final: float = 1.0,
        queue_size: int = 65536,
        temperature: float = 0.2,
    ):
        super().__init__()
        self.save_hyperparameters()

        backbone, feat_dim = build_resnet18_backbone()

        self.model = MoCo(
            backbone=backbone,
            num_ftrs=feat_dim,
            out_dim=256,
            m=momentum_base,
        )

        # 队列维度应该是 [queue_size, out_dim]，不是 [queue_size, queue_size]
        self.queue_size = queue_size
        self.register_buffer("queue", torch.randn(queue_size, 256))  # 修正：out_dim=256
        self.queue = torch.nn.functional.normalize(self.queue, dim=1)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        
        self.temperature = temperature

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        
        # 确保 keys 是标准化的
        keys = torch.nn.functional.normalize(keys, dim=1)
        
        # 处理队列溢出
        if ptr + batch_size > self.queue_size:
            # 分段处理
            remaining = self.queue_size - ptr
            self.queue[ptr:] = keys[:remaining]
            self.queue[:batch_size-remaining] = keys[remaining:]
            ptr = (ptr + batch_size) % self.queue_size
        else:
            # 正常情况
            self.queue[ptr:ptr + batch_size] = keys
            ptr = (ptr + batch_size) % self.queue_size
            
        self.queue_ptr[0] = ptr

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        (x0, x1), _, _ = batch

        # MoCo forward，获取两个视图的输出
        q, k = self.model(x0, x1)
        
        # 计算相似度
        # 正样本相似度 (batch_size,)
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)  # (batch_size, 1)
        
        # 负样本相似度 (batch_size, queue_size)
        l_neg = torch.einsum('nc,kc->nk', [q, self.queue.clone().detach()])  # 注意这里的维度顺序
        
        # 合并正负样本 (batch_size, 1+queue_size)
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.hparams.temperature
        
        # 标签：第一个位置(正样本)是0，其余负样本位置是1,2,3...
        # 实际上，正样本标签就是0
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=q.device)
        
        # 计算损失
        loss = torch.nn.functional.cross_entropy(logits, labels)

        # 更新队列
        self._dequeue_and_enqueue(k)

        # 获取当前动量值
        m = cosine_schedule(
            self.current_epoch,
            self.hparams.max_epochs,
            self.hparams.momentum_base,
            self.hparams.momentum_final,
        )
        
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("momentum", m, on_epoch=True)

        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(
            self.parameters(),
            lr=self.hparams.lr,
            momentum=0.9,
            weight_decay=1e-4,
        )


@register_algo("mocov3")
def build_mocov3(**kwargs):
    return MoCoV3Module(**kwargs)