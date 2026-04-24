import argparse
import os
import csv

import matplotlib
matplotlib.use("Agg")  # 服务器/无显示环境下安全保存图片
import matplotlib.pyplot as plt

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from torch.utils.data import DataLoader

from datasets import RecursiveImageDataset
from transforms import (
    build_dino_transform,
    build_byol_transform,
    build_mae_transform,
    build_dinov2_transform,
)
from registry import get_algo, list_algos
import algos  # noqa: F401 (register algos)


def parse_args():
    p = argparse.ArgumentParser()

    # core
    p.add_argument("--algo", type=str, default="byol", help=f"Available: {list_algos()}")
    p.add_argument(
        "--data_dir",
        type=str,
        default="/home/xyc/GNN_FFFFFF/base/GT/datasets/fruit-quality-classification",
    )
    p.add_argument(
        "--save_dir",
        type=str,
        default="/home/xyc/GNN_FFFFFF/base/GT/outputs/ssl_pretrain",
    )
    p.add_argument(
        "--exp_name",
        type=str,
        default="default",
        help="Experiment name for distinguishing runs, e.g. small_pretrain / large_pretrain",
    )

    # data / transform
    p.add_argument("--input_size", type=int, default=224)

    # broken image handling
    p.add_argument(
        "--skip_broken_image",
        dest="skip_broken_image",
        action="store_true",
        help="Skip broken images when loading dataset.",
    )
    p.add_argument(
        "--no_skip_broken",
        dest="skip_broken_image",
        action="store_false",
        help="Do not skip broken images.",
    )
    p.set_defaults(skip_broken_image=True)

    # train
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--max_epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.06)
    p.add_argument("--precision", type=str, default="16-mixed")
    p.add_argument("--seed", type=int, default=42)

    # EMA schedule (used by BYOL / DINO / MoCoV3)
    p.add_argument("--momentum_base", type=float, default=0.996)
    p.add_argument("--momentum_final", type=float, default=1.0)

    # DINO-specific
    p.add_argument("--dino_out_dim", type=int, default=65536)
    p.add_argument("--dino_warmup_teacher_temp_epochs", type=int, default=10)
    p.add_argument("--dino_teacher_temp", type=float, default=0.04)
    p.add_argument("--dino_student_temp", type=float, default=0.1)
    p.add_argument("--dino_local_size", type=int, default=96)
    p.add_argument("--dino_local_crops", type=int, default=6)

    # MoCoV3-specific
    p.add_argument("--mocov3_queue_size", type=int, default=65536)
    p.add_argument("--mocov3_temperature", type=float, default=0.2)

    # VICReg-specific
    p.add_argument("--vicreg_proj_hidden_dim", type=int, default=2048)
    p.add_argument("--vicreg_proj_output_dim", type=int, default=2048)
    p.add_argument("--vicreg_proj_num_layers", type=int, default=2)
    p.add_argument("--vicreg_sim_coeff", type=float, default=25.0)
    p.add_argument("--vicreg_std_coeff", type=float, default=25.0)
    p.add_argument("--vicreg_cov_coeff", type=float, default=1.0)
    p.add_argument("--vicreg_weight_decay", type=float, default=1e-4)

    # MAE-specific
    p.add_argument(
        "--mae_backbone",
        type=str,
        default="vit_small_patch16_224",
        choices=["vit_small_patch16_224", "vit_base_patch16_224"],
    )
    p.add_argument("--mae_decoder_dim", type=int, default=512)
    p.add_argument("--mae_decoder_depth", type=int, default=1)
    p.add_argument("--mae_decoder_num_heads", type=int, default=16)
    p.add_argument("--mae_mask_ratio", type=float, default=0.75)
    p.add_argument("--mae_weight_decay", type=float, default=0.05)

    # DINOv2-specific
    p.add_argument(
        "--dinov2_backbone",
        type=str,
        default="vit_small_patch16_224",
        choices=["vit_small_patch16_224", "vit_base_patch16_224"],
    )
    p.add_argument("--dinov2_projection_hidden_dim", type=int, default=2048)
    p.add_argument("--dinov2_projection_bottleneck_dim", type=int, default=256)
    p.add_argument("--dinov2_projection_output_dim", type=int, default=65536)
    p.add_argument("--dinov2_teacher_temp_start", type=float, default=0.04)
    p.add_argument("--dinov2_teacher_temp_end", type=float, default=0.07)
    p.add_argument("--dinov2_teacher_temp_warmup_epochs", type=int, default=10)
    p.add_argument("--dinov2_student_temp", type=float, default=0.1)
    p.add_argument("--dinov2_drop_path_rate", type=float, default=0.1)
    p.add_argument("--dinov2_ibot_weight", type=float, default=1.0)
    p.add_argument("--dinov2_koleo_weight", type=float, default=0.1)
    p.add_argument("--dinov2_ibot_separate_head", action="store_true")
    p.add_argument("--dinov2_weight_decay", type=float, default=1e-4)
    p.add_argument("--dinov2_local_size", type=int, default=96)
    p.add_argument("--dinov2_local_crops", type=int, default=8)

    return p.parse_args()


class LossCurveCallback(Callback):
    """
    记录 epoch 级 train loss，并在训练结束后保存：
    1. loss_curve.csv
    2. loss_curve.png
    """

    def __init__(self, output_dir: str):
        super().__init__()
        self.output_dir = output_dir
        self.epochs = []
        self.losses = []

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics

        loss = None
        if "train_loss_epoch" in metrics:
            loss = metrics["train_loss_epoch"]
        elif "train_loss" in metrics:
            loss = metrics["train_loss"]

        if loss is None:
            return

        if isinstance(loss, torch.Tensor):
            loss = loss.detach().cpu().item()

        epoch_idx = trainer.current_epoch + 1
        self.epochs.append(epoch_idx)
        self.losses.append(float(loss))

        print(f"[LossCurveCallback] epoch={epoch_idx}, train_loss={float(loss):.6f}")

    def on_train_end(self, trainer, pl_module):
        if len(self.epochs) == 0:
            print("[LossCurveCallback] No loss data collected, skip plotting.")
            return

        os.makedirs(self.output_dir, exist_ok=True)

        csv_path = os.path.join(self.output_dir, "loss_curve.csv")
        png_path = os.path.join(self.output_dir, "loss_curve.png")

        # 保存 CSV
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss"])
            for e, l in zip(self.epochs, self.losses):
                writer.writerow([e, l])

        # 画图
        plt.figure(figsize=(8, 5))
        plt.plot(self.epochs, self.losses, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Train Loss")
        plt.title("Training Loss Curve")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(png_path, dpi=200)
        plt.close()

        print(f"[LossCurveCallback] Saved CSV  -> {csv_path}")
        print(f"[LossCurveCallback] Saved Plot -> {png_path}")


def build_transform_from_args(args):
    if args.algo == "byol":
        return build_byol_transform(input_size=args.input_size)

    if args.algo == "mocov3":
        return build_byol_transform(input_size=args.input_size)

    if args.algo == "vicreg":
        return build_byol_transform(input_size=args.input_size)

    if args.algo == "dino":
        return build_dino_transform(
            input_size=args.input_size,
            local_size=args.dino_local_size,
            local_crops_number=args.dino_local_crops,
        )

    if args.algo == "dinov2":
        return build_dinov2_transform(
            input_size=args.input_size,
            local_size=args.dinov2_local_size,
            local_crops_number=args.dinov2_local_crops,
        )

    if args.algo == "mae":
        return build_mae_transform(input_size=args.input_size)

    raise ValueError(
        f"Transform not defined for algo={args.algo} "
        f"(add it in transforms.py if needed)."
    )


def build_model_from_args(args):
    build_fn = get_algo(args.algo)

    if args.algo == "dino":
        return build_fn(
            lr=args.lr,
            max_epochs=args.max_epochs,
            momentum_base=args.momentum_base,
            momentum_final=args.momentum_final,
            out_dim=args.dino_out_dim,
            warmup_teacher_temp_epochs=args.dino_warmup_teacher_temp_epochs,
            teacher_temp=args.dino_teacher_temp,
            student_temp=args.dino_student_temp,
        )

    if args.algo == "dinov2":
        return build_fn(
            lr=args.lr,
            max_epochs=args.max_epochs,
            backbone_name=args.dinov2_backbone,
            projection_hidden_dim=args.dinov2_projection_hidden_dim,
            projection_bottleneck_dim=args.dinov2_projection_bottleneck_dim,
            projection_output_dim=args.dinov2_projection_output_dim,
            momentum_base=args.momentum_base,
            momentum_final=args.momentum_final,
            teacher_temp_start=args.dinov2_teacher_temp_start,
            teacher_temp_end=args.dinov2_teacher_temp_end,
            teacher_temp_warmup_epochs=args.dinov2_teacher_temp_warmup_epochs,
            student_temp=args.dinov2_student_temp,
            drop_path_rate=args.dinov2_drop_path_rate,
            ibot_weight=args.dinov2_ibot_weight,
            koleo_weight=args.dinov2_koleo_weight,
            ibot_separate_head=args.dinov2_ibot_separate_head,
            weight_decay=args.dinov2_weight_decay,
        )

    if args.algo == "mocov3":
        return build_fn(
            lr=args.lr,
            max_epochs=args.max_epochs,
            momentum_base=args.momentum_base,
            momentum_final=args.momentum_final,
            queue_size=args.mocov3_queue_size,
            temperature=args.mocov3_temperature,
        )

    if args.algo == "vicreg":
        return build_fn(
            lr=args.lr,
            max_epochs=args.max_epochs,
            proj_hidden_dim=args.vicreg_proj_hidden_dim,
            proj_output_dim=args.vicreg_proj_output_dim,
            proj_num_layers=args.vicreg_proj_num_layers,
            sim_coeff=args.vicreg_sim_coeff,
            std_coeff=args.vicreg_std_coeff,
            cov_coeff=args.vicreg_cov_coeff,
            weight_decay=args.vicreg_weight_decay,
        )

    if args.algo == "mae":
        return build_fn(
            lr=args.lr,
            max_epochs=args.max_epochs,
            backbone_name=args.mae_backbone,
            decoder_dim=args.mae_decoder_dim,
            decoder_depth=args.mae_decoder_depth,
            decoder_num_heads=args.mae_decoder_num_heads,
            mask_ratio=args.mae_mask_ratio,
            weight_decay=args.mae_weight_decay,
        )

    if args.algo == "byol":
        return build_fn(
            lr=args.lr,
            max_epochs=args.max_epochs,
            momentum_base=args.momentum_base,
            momentum_final=args.momentum_final,
        )

    raise ValueError(f"Model build logic not defined for algo={args.algo}")


def build_output_dir(args):
    if args.algo == "mae":
        algo_name = f"{args.algo}_{args.mae_backbone}"
    elif args.algo == "dinov2":
        algo_name = f"{args.algo}_{args.dinov2_backbone}"
    else:
        algo_name = args.algo

    # 增加 exp_name，方便做 small / medium / large 预训练规模实验
    return os.path.join(args.save_dir, algo_name, args.exp_name)


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    algo_save_dir = build_output_dir(args)
    os.makedirs(algo_save_dir, exist_ok=True)

    # 1) transform & dataset
    transform = build_transform_from_args(args)

    dataset = RecursiveImageDataset(
        args.data_dir,
        transform=transform,
        skip_broken_images=args.skip_broken_image,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.num_workers > 0),
    )

    # 2) build algo module
    model = build_model_from_args(args)

    # 3) trainer callbacks / logger
    ckpt_cb = pl.callbacks.ModelCheckpoint(
        dirpath=os.path.join(algo_save_dir, "checkpoints"),
        save_last=True,
        save_top_k=1,
        monitor="train_loss_epoch",
        mode="min",
        filename=f"{args.algo}" + "-{epoch:03d}-{train_loss_epoch:.4f}",
    )

    loss_curve_cb = LossCurveCallback(output_dir=algo_save_dir)

    logger = pl.loggers.CSVLogger(save_dir=algo_save_dir, name="logs")

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    precision = args.precision
    if accelerator == "cpu" and precision == "16-mixed":
        precision = "32-true"

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator=accelerator,
        devices="auto",
        precision=precision,
        callbacks=[ckpt_cb, loss_curve_cb],
        logger=logger,
        log_every_n_steps=10,
    )

    trainer.fit(model=model, train_dataloaders=loader)

    print(f"[Done] algo={args.algo}")
    print(f"[Done] exp_name={args.exp_name}")
    print(f"[Done] images={len(dataset)}")
    print(f"[Done] checkpoints={os.path.join(algo_save_dir, 'checkpoints')}")
    print(f"[Done] loss_curve_png={os.path.join(algo_save_dir, 'loss_curve.png')}")
    print(f"[Done] loss_curve_csv={os.path.join(algo_save_dir, 'loss_curve.csv')}")


if __name__ == "__main__":
    main()