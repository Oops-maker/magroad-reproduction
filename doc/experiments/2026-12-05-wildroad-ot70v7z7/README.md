# WildRoad · SAMRoad++ 训练失败记录（2026-12-05）

运行 `ot70v7z7` 在 epoch 12 中途出现持续的 loss 升高，epoch 14 结束时 checkpoint 已含非有限值，epoch 15 第一个 batch 在反向传播时退出。完成 15/25 轮。epoch 按 Lightning 从 0 编号。[W&B 运行页面](https://wandb.ai/779881036-wuhan-university-of-technology/2026_12_1_SAMROAD++_Reproduction/runs/ot70v7z7)

## 实验条件

2026-12-05 08:19:40 UTC 启动，代码提交为 `3e15188175c8943ebab151a775aa8c626d64cf02`。单张 A100-SXM4-80GB，精度 `16-mixed`，seed 3407，patch 1024，batch 4。优化器为 AdamW，基础学习率 0.001，编码器学习率系数 0.1。训练使用 train + val patches，逐轮验证使用 test patches。[本次运行配置](config.yaml) · [运行时依赖快照](requirements.txt)

## 异常时间线

| Epoch | 训练总 loss | 验证总 loss | 轮末 AMP scale | 检查结果 |
|---:|---:|---:|---:|---|
| 0 | 0.5266 | 0.4394 | — | 起始轮 |
| 11 | 0.3182 | 0.4036 | 131072 | 本次最低验证 loss，模型和 AdamW 状态均为有限值 |
| 12 | 2.4010 | 3.4279 | 8 | step 24491 至 24527，训练 loss 从 0.2479 升至 4.4549，BCE、Dice 和 Topo 均上升 |
| 13 | 4.0545 | 6.1678 | 0 | 模型张量仍为有限值，AdamW 二阶矩最大值约 2931 万 |
| 14 | 6.1892 | NaN | 0 | 229 个模型状态张量和 458 个 AdamW 矩张量含 NaN 或 Inf |
| 15 | — | — | — | 首批 loss 为 NaN，反向传播异常退出 |

[逐轮 loss 表](epoch-loss.csv) 包含 0–14 轮的训练与验证总量及各分项，验证总 loss 已逐轮与 checkpoint 文件名核对到四位小数。[epoch 12 的 step 明细](epoch12-steps.csv) 含 W&B 实际记录的 496 个训练点，覆盖整轮；每 4 步记录一次。[checkpoint 扫描表](checkpoints.csv) 记录 epoch 11–14 的只读 CPU 扫描结果。非有限值按含有 NaN 或 Inf 的张量个数统计。

## 退出原因与待查问题

原始日志第 9312 行出现 `NaN detected in loss. Using default loss value.`，随后抛出 `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`。该版本的 training_step 将 NaN loss 替换成新建的常量零张量，Lightning 反向传播时无法对它求梯度。此处解释了退出异常；在触发该分支前，训练已经失稳。[完整控制台日志](output.log) · [最终 W&B 汇总](wandb-summary.json)

AMP scale 在 epoch 12 大幅下降，同时 AdamW 二阶矩急剧升高。已有日志缺少异常更新前后的梯度范数、logits 范围、有效拓扑监督数量，无法确定最先产生异常的算子。有效样本对数为零和混合精度溢出均需另行验证。手动更换精度后的实验应记录实际 precision、从 SAM 初始化还是从 checkpoint 续训、以及新的 run ID，以便与此轮比较。

## 原始文件定位

- 本地 W&B 二进制历史：`wandb/run-20261205_081940-ot70v7z7/run-ot70v7z7.wandb`；两份 loss CSV 从其中的 history records 提取。
- 本地 checkpoint：`lightning_logs/wild_road_training/ckpt/V_20261205081937/`；epoch 11 对应 `epoch=11-step=23832-val_loss=0.4036.ckpt`。
- 完整控制台日志与 W&B 原件 SHA-256 相同：`f8beba25a638f4004a523b4aa5ccffb498137ed44498710d64da8b42da5b4e3a`。
