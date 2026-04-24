# clustering_pipeline

## Structure

```text
clustering_pipeline/
├── __init__.py
├── clustering_utils.py     # metrics / logging / weighted summary / json utils
├── cluster.py              # clustering strategy classes + factory
├── dimension_reduction.py  # reduction strategy classes + factory
├── feature_extraction.py   # feature extraction stage
├── visualization.py        # scatter / histogram / distribution plots
├── run.py                  # config loading + CLI + pipeline orchestration
└── example_config.json     # runnable example config
```

## Run

```bash
python -m clustering_pipeline.run --config /path/to/example_config.json
```

or:

```bash
python -m clustering_pipeline.run \
  --ckpt_path /path/to/byol.ckpt \
  --algo BYOL \
  --data_root /path/to/Fruits\ Original \
  --quality_mode binary \
  --reducer pca \
  --reducer_dim 128 \
  --clusterer kmeans++ \
  --output_dir ./outputs/byol_kmeans

python -m downstream.clustering_pipeline.run \
  --ckpt_path /home/xyc/GNN_FFFFFF/base/GT/outputs/ssl_pretrain/checkpoints/dino.ckpt \
  --algo DINO \
  --data_root /home/xyc/GNN_FFFFFF/base/GT/datasets/FruitsOriginal \
  --quality_mode binary \
  --reducer pca \
  --reducer_dim 32 \
  --clusterer kmeans++ \
  --output_dir ./outputs/dino_k-means


python -m downstream.clustering_pipeline.run \
  --ckpt_path /home/xyc/GNN_FFFFFF/base/GT/outputs/ssl_pretrain/checkpoints/mocov3.ckpt \
  --algo DINO  \
  --data_root /home/xyc/GNN_FFFFFF/base/GT/datasets/FruitsOriginal \
  --quality_mode binary \
  --reducer pca \
  --reducer_dim 32 \
  --clusterer kmeans++ \
  --output_dir ./outputs/moco_k-means


python -m downstream.clustering_pipeline.run \
  --ckpt_path /home/xyc/GNN_FFFFFF/base/GT/outputs/ssl_pretrain/dinov2_vit_base_patch16_224/checkpoints/dinov2.ckpt \
  --algo DINOV2  \
  --data_root /home/xyc/GNN_FFFFFF/base/GT/datasets/FruitsOriginal \
  --quality_mode binary \
  --reducer pca \
  --reducer_dim 32 \
  --clusterer gmm \
  --output_dir ./outputs/dinov2_gmm


python -m downstream.clustering_pipeline.run \
  --ckpt_path /home/xyc/GNN_FFFFFF/base/GT/outputs/ssl_pretrain/mae_vit_base_patch16_224/checkpoints/mae.ckpt \
  --algo MAE \
  --data_root /home/xyc/GNN_FFFFFF/base/GT/datasets/FruitsOriginal \
  --quality_mode binary \
  --reducer pca \
  --reducer_dim 32 \
  --clusterer gmm \
  --output_dir ./outputs/mae_gmm

```




## Notes

- `reduction` controls the feature space used by clustering.
- `visualization.reducer_*` controls the 2D embedding used only for plots.
- experiment switches are all booleans in config / CLI.
- current `run.py` keeps your existing `FruitOriginal` dataset and `load_pretrained_backbone` entrypoints unchanged.
