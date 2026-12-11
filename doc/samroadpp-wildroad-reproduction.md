# WildRoad × SAMRoad++ 手工复现分工

目标是使用当前 MaGRoad 仓库提供的 SAMRoad++ 实现和公开的 1024 WildRoad 配置，从 SAM ViT-B 预训练权重开始训练，最后比较论文表 2 中 SAM-Road++ 的结果。以下命令均从仓库根目录执行。

## 1. 助手准备数据和权重

| 仓库内的链接 | 源位置（相对仓库根目录） |
|---|---|
| `wildroad/wild_road` | `../../datasets/WildRoad-ready/wild_road` |
| `wildroad/wild_road_GLG` | `../../datasets/WildRoad-ready/wild_road_GLG` |
| `wildroad/wild_road_mask` | `../../datasets/WildRoad-ready/wild_road_mask` |
| `sam/ckpt/sam_vit_b_01ec64.pth` | `../Highcold-Benchmark/weights/sam_vit_b_01ec64.pth` |

助手负责创建四个链接并核对目标与可读性。从下一步起，由你亲手验证环境、编辑配置并启动每个实验阶段。

## 2. 你验证本机运行环境

激活你选定的环境，检查 Python 依赖、CUDA 和 GPU，再确认原生训练入口可以加载。

```bash
export MAGROAD_DATA_ROOT="$PWD/wildroad"
python train.py --help
```

## 3. 你修改训练配置

```bash
TRAIN_CFG=config/samroadpp_wildroad_train.yaml
cp -i config/toponet_vitb_1024_wild_road.yaml "$TRAIN_CFG"
```

在编辑器中打开副本，确认 `DATASET: 'wildroad'`、`MODEL_NAME: 'SAMRoadplus'` 和 `SAM_CKPT_PATH: 'sam/ckpt/sam_vit_b_01ec64.pth'`。将注释中的 INFER 改为生效的 `INFER: 'train'`。核对 patch size 1024、batch size 4、25 epochs、基础学习率 0.001、编码器学习率系数 0.1；种子 3407 由 train.py 设置。保存后查看改动。

```bash
diff -u config/toponet_vitb_1024_wild_road.yaml "$TRAIN_CFG"
```

## 4. 你试跑并启动训练

先运行一个训练 batch 和一个验证 batch，确认模型摘要、数据划分和 loss 正常。

```bash
python train.py --config "$TRAIN_CFG" --fast_dev_run
```

试跑通过后，再单独启动 25 轮正式训练。记录此次生成的 `lightning_logs/wild_road_training/ckpt/V_*` 子目录。

```bash
python train.py --config "$TRAIN_CFG"
```

## 5. 你选择 checkpoint 并校准阈值

对于 2026-12-05 的训练 run `dzmchsd7`，按[最后一轮与最低验证损失权重的操作指南](experiments/2026-12-05-wildroad-dzmchsd7/README.md)分别完成两次校准和整图推理。

在本次训练目录内选取 val_loss 最低的一轮，记下 epoch 和完整权重路径。阈值脚本调用 test_step，继续使用训练配置。先确认 `compute_threshold/dump/` 为空或不存在；若有旧输出，先另行归档，以免掺入本轮统计。

```bash
read -r -p '本次选中的 checkpoint 路径：' CKPT
bash compute_threshold/test.sh --config "$TRAIN_CFG" --checkpoint "$CKPT"
```

记录 kp 和 road 输出的浮点阈值，以及 topo 的最佳阈值。

## 6. 你运行整图推理与评测

复制训练配置，然后在编辑器中将 INFER 改为 `'infer'`，将上一步三个阈值分别填入 ITSC_THRESHOLD、ROAD_THRESHOLD、TOPO_THRESHOLD。

```bash
INFER_CFG=config/samroadpp_wildroad_infer.yaml
cp -i "$TRAIN_CFG" "$INFER_CFG"
```

保存后核对配置，并为本次预测建立独立输出目录。

```bash
diff -u "$TRAIN_CFG" "$INFER_CFG"
export MAGROAD_DATA_ROOT="$PWD/wildroad"
RUN=$(mktemp -d "$PWD/samroadpp-wildroad.XXXXXX")
python inferencer.py --config "$INFER_CFG" --checkpoint "$CKPT" --output_dir "$RUN/pred"
ls "$RUN/pred/graph/" | sort -V
```

确认得到从 0.p 到 33.p 的 34 张场景图后，再运行作者的评测脚本。预测目录参数指向包含 graph 子目录的目录；最后两个参数是 APLS 和 TOPO 的 CPU 并行数，示例沿用作者 README。

本次训练的两套预测各有一条可直接复制的命令，见[评测 epoch 24](experiments/2026-12-05-wildroad-dzmchsd7/README.md#评测-epoch-24) 和[评测 epoch 06](experiments/2026-12-05-wildroad-dzmchsd7/README.md#评测-epoch-06)。

```bash
bash wildroad_metrics/apls_topo_parallel.sh \
  "$MAGROAD_DATA_ROOT/wild_road/test" "$RUN/pred" "$RUN/metrics" 32 32
```

记录 checkpoint、三个阈值、成功评测的场景数和最终指标。论文表 2 中 SAM-Road++ 的百分制参考值为 TOPO-P 87.52、TOPO-R 68.69、TOPO-F1 76.74、APLS 69.72。公开代码使用 train + val patches 训练，以 test patches 做逐轮验证和阈值校准；最终报告应注明测试数据参与了模型选择。[论文表 2](https://arxiv.org/html/2512.10416v3#S5.T2)

## W&B 实验记录

WildRoad 的 SAMRoad++ 正式训练和阈值校准分别建立独立 run。手工验证环境时，请确认已安装 requirements.txt 中的 wandb 版本，并在有该团队项目写入权限的账号下完成 `wandb login`。两条原生启动命令沿用前文写法，项目与团队由代码指定。[共享 W&B 项目](https://wandb.ai/779881036-wuhan-university-of-technology/2026_12_1_SAMROAD++_Reproduction)

- 在项目中筛选 group 为 `wildroad-samroadpp`、job type 为 `train`。先核对 run config 中的 YAML 参数、seed 和 precision，再看 loss、学习率和每轮验证图。五列从左到右依次为 RGB、关键点真值、道路真值、关键点预测、道路预测。训练图每五轮记录一次，验证图每轮记录一次，均取首个 batch 的前四个样本（至多四个）。
- `--fast_dev_run` 和 `--dev_run` 用于本地调试。请在正式训练首轮验收 W&B 图像，并在本地 checkpoint 目录核对保存结果。
- 筛选 job type 为 `calibrate`，通过 run config 中的 checkpoint 路径对应到所选权重。核对 topo 最佳阈值、precision、recall、F1 和 PR 曲线；kp 与 road 阈值读取后续脚本的终端输出。整图指标由第 6 步的评测脚本生成。
