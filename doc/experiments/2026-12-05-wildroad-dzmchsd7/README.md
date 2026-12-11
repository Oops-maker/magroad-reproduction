# WildRoad SAM-Road++ 双权重阈值校准与整图推理

本指南对应 2026-12-05 的训练 `V_20261205145709`（W&B run `dzmchsd7`）。先跑最后一轮 epoch 24（val_loss 0.4361），再跑验证损失最低的 epoch 06（val_loss 0.4055）。每个权重单独计算三个阈值，再用自己的阈值预测相同的 34 张测试大图。

## 直接评测已有的两轮推理结果

epoch 24 和 epoch 06 均已生成完整的 34 个预测图。在训练时使用的 Conda 环境中，从仓库根目录逐行运行，先评测最后一轮，再评测验证损失最低的一轮。

```bash
bash wildroad_metrics/apls_topo_parallel.sh wildroad/wild_road/test wild_road_infer/dzmchsd7_epoch24 wildroad_metrics/result 32 32
bash wildroad_metrics/apls_topo_parallel.sh wildroad/wild_road/test wild_road_infer/dzmchsd7_epoch06 wildroad_metrics/result 32 32
```

每轮结束后，终端会显示 `Final APLS` 和 `Mean TOPO`（F1、P、R）。结果按权重分别保存在 `wildroad_metrics/result/` 下，读数方法见[记录整图指标](#记录整图指标)。

## 准备终端

在同一个 GPU 终端逐行执行。开头定义的变量在后面两轮都要用到；如果换了终端，重新执行这一段。

```bash
cd /vepfs-mlp2/queue010/20262202592/research/MaGRoad-Reproduction-20261010
conda activate /vepfs-mlp2/queue010/20262202592/envs/highcold-benchmark-a100-cu121-py312-v1
export MAGROAD_DATA_ROOT="$PWD/wildroad"
TRAIN_CFG=config/toponet_vitb_1024_wild_road.yaml
RUN=lightning_logs/wild_road_training/ckpt/V_20261205145709
CKPT24="$RUN/epoch=24-step=49650-val_loss=0.4361.ckpt"
CKPT06="$RUN/epoch=06-step=13902-val_loss=0.4055.ckpt"
```

开始前，在文件管理器查看 `compute_threshold/`。如果已有 `dump` 文件夹，先将它改名留存，避免旧预测混入本轮统计。重做某一轮时，也先将该轮已有的归档和预测目录改名留存。

## 第一次 · 最后一轮 epoch 24

**计算阈值。** 保留训练配置中的 `INFER: 'train'`，使用与训练相同的 `32-true` 精度。

```bash
bash compute_threshold/test.sh --config "$TRAIN_CFG" --checkpoint "$CKPT24" --precision 32-true
```

看到 `All steps completed successfully!` 后，在终端向上找到 `======= topo ======`，把下一行 `Best threshold` 后的小数记入文末 epoch 24 的 TOPO 栏。也可以在本次 W&B 校准记录中查看 `topo_best_threshold`。

**保存这一轮的报告，复制推理配置。** 校准脚本每次都写到 `compute_threshold/dump/`，所以先按权重归档，再读取报告。

```bash
mv -T compute_threshold/dump compute_threshold/dump_dzmchsd7_epoch24
cp -i "$TRAIN_CFG" config/samroadpp_epoch24_infer.yaml
```

在编辑器中打开 `config/samroadpp_epoch24_infer.yaml`，修改下面四项并保存。两个报告都在 `compute_threshold/dump_dzmchsd7_epoch24/` 下。

| 配置项 | 应填写的值 |
|---|---|
| `INFER` | `'infer'` |
| `ITSC_THRESHOLD` | `best_threshold_kp.txt` 中的 `best_t_float` |
| `ROAD_THRESHOLD` | `best_threshold_road.txt` 中的 `best_t_float` |
| `TOPO_THRESHOLD` | 刚记录的 epoch 24 的 topo 小数 |

**执行整图推理。** 保存 YAML 后运行：

```bash
python inferencer.py --config config/samroadpp_epoch24_infer.yaml --checkpoint "$CKPT24" --output_dir wild_road_infer/dzmchsd7_epoch24
```

等终端显示 `Done for 33.` 和 `Inference completed`。在文件管理器打开 `wild_road_infer/dzmchsd7_epoch24/graph/`，确认共有 34 个文件，从 `0.p` 到 `33.p`。

### 评测 epoch 24

确认 34 张预测图齐全后，在仓库根目录运行这一行：

```bash
bash wildroad_metrics/apls_topo_parallel.sh wildroad/wild_road/test wild_road_infer/dzmchsd7_epoch24 wildroad_metrics/result 32 32
```

等终端显示 `COMPUTATION COMPLETED`，打开下面两个文件，把结果填入文末的指标表。

- APLS：`wildroad_metrics/result/dzmchsd7_epoch24_apls_parallel/apls.json`
- TOPO：`wildroad_metrics/result/dzmchsd7_epoch24_optimized_topo_parallel/topo.json`

## 第二次 · 验证损失最低的 epoch 06

**计算阈值。** 保留训练配置中的 `INFER: 'train'`，使用与训练相同的 `32-true` 精度。

```bash
bash compute_threshold/test.sh --config "$TRAIN_CFG" --checkpoint "$CKPT06" --precision 32-true
```

看到 `All steps completed successfully!` 后，在终端向上找到 `======= topo ======`，把下一行 `Best threshold` 后的小数记入文末 epoch 06 的 TOPO 栏。也可以在本次 W&B 校准记录中查看 `topo_best_threshold`。

**保存这一轮的报告，复制推理配置。** 校准脚本每次都写到 `compute_threshold/dump/`，所以先按权重归档，再读取报告。

```bash
mv -T compute_threshold/dump compute_threshold/dump_dzmchsd7_epoch06
cp -i "$TRAIN_CFG" config/samroadpp_epoch06_infer.yaml
```

在编辑器中打开 `config/samroadpp_epoch06_infer.yaml`，修改下面四项并保存。两个报告都在 `compute_threshold/dump_dzmchsd7_epoch06/` 下。

| 配置项 | 应填写的值 |
|---|---|
| `INFER` | `'infer'` |
| `ITSC_THRESHOLD` | `best_threshold_kp.txt` 中的 `best_t_float` |
| `ROAD_THRESHOLD` | `best_threshold_road.txt` 中的 `best_t_float` |
| `TOPO_THRESHOLD` | 刚记录的 epoch 06 的 topo 小数 |

**执行整图推理。** 保存 YAML 后运行：

```bash
python inferencer.py --config config/samroadpp_epoch06_infer.yaml --checkpoint "$CKPT06" --output_dir wild_road_infer/dzmchsd7_epoch06
```

等终端显示 `Done for 33.` 和 `Inference completed`。在文件管理器打开 `wild_road_infer/dzmchsd7_epoch06/graph/`，确认共有 34 个文件，从 `0.p` 到 `33.p`。

### 评测 epoch 06

确认 34 张预测图齐全后，在仓库根目录运行这一行：

```bash
bash wildroad_metrics/apls_topo_parallel.sh wildroad/wild_road/test wild_road_infer/dzmchsd7_epoch06 wildroad_metrics/result 32 32
```

等终端显示 `COMPUTATION COMPLETED`，打开下面两个文件，把结果填入文末的指标表。

- APLS：`wildroad_metrics/result/dzmchsd7_epoch06_apls_parallel/apls.json`
- TOPO：`wildroad_metrics/result/dzmchsd7_epoch06_optimized_topo_parallel/topo.json`

## 记录阈值并对照预测

通用训练配置保留的 ITSC、ROAD、TOPO 值分别为 0.133、0.839、0.373，旁边的 epoch 24 校准结果是注释。复现整图推理时，请分别使用 `config/samroadpp_epoch24_infer.yaml` 和 `config/samroadpp_epoch06_infer.yaml`。下表列出这两份配置实际设置的阈值。要比较同一场景的结果，可以并排打开两个目录里同名的 PNG，例如 `viz/0.png`。

| 权重 | ITSC（kp） | ROAD | TOPO | 可视化目录 |
|---|---|---|---|---|
| epoch 24 | 0.086 | 0.678 | 0.385 | `wild_road_infer/dzmchsd7_epoch24/viz/` |
| epoch 06 | 0.118 | 0.886 | 0.400 | `wild_road_infer/dzmchsd7_epoch06/viz/` |

## 记录整图指标

从 `apls.json` 抄录 `final_APLS`。脚本会过滤 APLS 为零的场景，终端 `Final APLS (avg of N samples)` 中的 N 是参与平均的场景数。

从 `topo.json` 抄录 `mean topo` 的三个数，顺序是 **F1、Precision、Recall**。`valid_count` 是参与 F1 平均的场景数，`skipped_count` 是因 P 和 R 均为零而跳过 F1 计算的场景数。

表中填写脚本输出的小数。和论文的百分制结果比较时，将四项指标乘以 100。

| 权重 | APLS | TOPO-F1 | TOPO-P | TOPO-R | APLS 参与平均数 | TOPO-F1 有效数 | TOPO-F1 跳过数 |
|---|---|---|---|---|---|---|---|
| epoch 24 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| epoch 06 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

复现记录中请注明：本仓库用 WildRoad test patches 做逐轮验证和阈值校准，因此测试数据参与了最低验证损失权重的选择，也参与了两个权重的阈值选择。
