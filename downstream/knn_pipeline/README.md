# knn_pipeline

这是单独拆出来的 k-NN 文件夹版本，和前面的聚类模块分开维护。

## 目录结构

```text
knn_pipeline/
├── __init__.py
├── feature_extraction.py
├── knn_model.py
├── knn_utils.py
├── visualization.py
├── run.py
└── example_config.json
```

## 功能

- 冻结 backbone 提取特征
- standard k-NN 做 fruit / quality 单任务预测
- two-stage k-NN 先预测 fruit，再预测 quality
- 自动保存指标、预测结果、置信度
- 支持基础可视化：
  - GT embedding scatter
  - GT vs prediction scatter
  - label distribution
  - confidence histogram
  - confusion matrix

## 运行方式

```bash
python -m knn_pipeline.run --config /path/to/example_config.json
```

或者：

```bash
python -m knn_pipeline.run   --ckpt_path /path/to/byol.ckpt   --algo BYOL   --train_root /path/to/Fruits\ Original   --output_dir ./outputs/byol_knn   --visualize
```

## 说明

1. 如果训练集和测试集是同一个数据集，建议把 `exclude_self` 设为 `true`，避免样本把自己当邻居。
2. `two_stage_knn` 更适合分析“先识别水果种类，再在类内判断 quality”的场景。
3. 这版故意没有做得太重，核心就是：训练（记忆库构建）+ 测评指标 + 可视化。
