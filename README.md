# 不同深度 ViT 合并实验框架

本仓库用于实现并验证你的核心思路：  
先将深层模型 `A (L_A)` 通过动态规划划分并压缩为与浅层模型深度一致的中间模型 `A' (L_B)`，再与浅层模型 `B (L_B)` 执行 OT 融合（当前提供占位融合入口，便于先跑通端到端流程）。

---

## 1. 项目结构

```text
不同深度ViT合并/
├── src/                         # 核心源码
│   ├── cli/                     # 命令行入口
│   ├── data/                    # 数据加载
│   ├── engine/                  # 训练与评估
│   ├── merge/                   # 深浅模型合并算法
│   ├── models/                  # ViT 模型定义与工厂
│   └── utils/                   # 配置、随机种子、日志、落盘
├── configs/                     # 配置分层（base/data/model/merge/train/experiment）
├── scripts/                     # 运行脚本（PowerShell）
├── tests/                       # 单元测试与集成冒烟测试
├── docs/                        # 说明文档
├── data/                        # 数据分层目录（raw/interim/processed/external）
├── experiments/                 # 每次实验输出（自动生成）
├── checkpoints/                 # 模型权重（可选集中存放）
├── reports/                     # 报告与分析产物
├── deployment/                  # 部署相关说明
└── .github/workflows/ci.yml     # CI（lint + unit tests）
```

---

## 2. 每个代码文件的作用（详细）

### 2.1 `src/cli`

- `src/cli/train.py`  
  统一训练入口。负责：
  1) 读取并合并多份 YAML 配置；  
  2) 创建实验目录并落盘配置、git hash、依赖快照；  
  3) 构建深层模型 A 和浅层模型 B；  
  4) 执行 `A -> A' -> fused` 合并流程；  
  5) 调用训练器进行训练并保存指标。  

- `src/cli/train_baseline.py`  
  基线训练入口。只训练深层模型 `A`，并导出可供压缩评测复用的 checkpoint。

- `src/cli/eval_compression.py`  
  A/B 对比评测入口。加载已训练 `A` 后，自动输出四类结果：  
  - `A (pre-compress)`  
  - `A' (post-compress, no finetune)`  
  - `A' (post-compress, +finetune)`  
  - `B (scratch, same depth as A')`  
  并自动生成 `ab_comparison.json` 与 `ab_comparison.md`。

- `src/cli/__init__.py`  
  CLI 包初始化文件。

### 2.2 `src/models`

- `src/models/simple_vit.py`  
  简化版可配置深度 ViT 分类器。支持：
  - 自定义深度（构造深层 A 与浅层 B）；
  - 输出中间隐藏状态（支持层组特征对齐）；
  - 标准 patch embedding、cls token、position embedding 与 encoder block。

- `src/models/vit_factory.py`  
  模型工厂：将配置字典转换为 `SimpleViTClassifier` 实例，避免在业务代码中硬编码模型参数。

- `src/models/__init__.py`  
  模型包初始化文件。

### 2.3 `src/merge`

- `src/merge/layer_partition_dp.py`  
  动态规划层划分实现。输入层重要性分数与目标层组数，输出最优连续层组划分 `G_m`。支持两种代价：
  - `variance`：区间方差；
  - `diff`：区间相邻差分累计。

- `src/merge/group_compress.py`  
  层组压缩实现：
  - `compress_group_by_param_average`：按层重要性做参数加权平均；
  - `compress_group_by_feature_alignment`：通过 MSE+L2 正则做特征对齐优化（接口已提供）。

- `src/merge/intermediate_builder.py`  
  根据层组把深层模型压缩为中间模型 `A'`，并提供层组输入输出采样函数（为特征对齐做准备）。

- `src/merge/ot_fusion.py`  
  OT 融合实现（已支持真实运输计划）：
  - 基于层签名构建层间代价矩阵；
  - 使用 Sinkhorn 迭代求解运输计划；
  - 按运输计划执行参数聚合融合；
  - 内置参数投影对齐，支持宽度不一致（`d_A != d_B`）场景。

- `src/merge/pipeline.py`  
  合并总控流程：串联 DP 划分、层组压缩、中间模型构建与 OT 融合，输出融合模型和元信息。

- `src/merge/__init__.py`  
  合并算法包初始化文件。

### 2.4 `src/data`

- `src/data/datasets.py`  
  数据加载模块（当前提供 CIFAR-10 可运行实现）：
  - 训练/验证 transforms；
  - DataLoader 构建函数。

- `src/data/__init__.py`  
  数据包初始化文件。

### 2.5 `src/engine`

- `src/engine/trainer.py`  
  训练循环实现，包含：
  - AdamW 优化；
  - 训练日志输出；
  - TensorBoard 指标写入；
  - 最佳模型保存。

- `src/engine/evaluator.py`  
  评估逻辑，计算验证集 loss 和 top-1 acc。

- `src/engine/__init__.py`  
  训练引擎包初始化文件。

### 2.6 `src/utils`

- `src/utils/config.py`  
  配置合并工具，支持多 YAML 递归覆盖（后者覆盖前者）。

- `src/utils/seed.py`  
  随机种子统一设置，覆盖 Python/NumPy/PyTorch/cudnn。

- `src/utils/io.py`  
  实验目录创建与信息落盘：
  - 合并配置保存；
  - Git hash 保存；
  - `pip freeze` 依赖快照保存。

- `src/utils/logger.py`  
  控制台+文件 logger 与 TensorBoard writer 创建。

- `src/utils/__init__.py`  
  工具包初始化文件。

- `src/__init__.py`  
  顶层包说明。

### 2.7 `tests`

- `tests/unit/test_layer_partition_dp.py`  
  验证 DP 划分数量与层覆盖完整性。

- `tests/unit/test_group_compress.py`  
  验证参数加权压缩后张量形状与数值有效性。

- `tests/integration/test_pipeline_smoke.py`  
  冒烟测试：确保 `A -> A' -> fused` 管线可运行，且输出深度正确。

---

## 3. 配置文件说明

- `configs/base/default.yaml`：运行时基础配置（实验目录、seed、device）。
- `configs/data/*.yaml`：数据集配置模板（CIFAR / Tiny-ImageNet / ImageNet / CUB）。
- `configs/model/vit_pair_small.yaml`：深浅 ViT 配对结构（默认深 8 层、浅 4 层）。
- `configs/merge/default.yaml`：合并核心参数（目标深度、代价函数、融合系数）。
- `configs/train/default.yaml`：训练超参数（epochs/lr/weight_decay）。
- `configs/experiment/cifar10_param_merge.yaml`：实验级覆盖配置（示例）。
- `configs/experiment/cifar10_train_baseline_a.yaml`：训练基线模型 A。
- `configs/experiment/cifar10_ab_compare.yaml`：压缩前后 A/B 对比配置。

---

## 4. 快速开始

### 4.1 环境准备

```bash
pip install -r requirements.txt
```

或

```bash
conda env create -f environment.yml
conda activate vit_depth_merge
```

### 4.2 初始化目录

```powershell
powershell -ExecutionPolicy Bypass -File scripts/prepare_data_dirs.ps1
```

### 4.3 运行 CIFAR-10 参数级合并实验

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_cifar10_param_merge.ps1
```

### 4.4 直接使用 CLI（可组合配置）

```bash
python -m src.cli.train --config \
  configs/base/default.yaml \
  configs/data/cifar10.yaml \
  configs/model/vit_pair_small.yaml \
  configs/merge/default.yaml \
  configs/train/default.yaml \
  configs/experiment/cifar10_param_merge.yaml
```

### 4.5 压缩前后 A/B 对比（推荐）

先训练深层模型 `A`：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_cifar10_train_baseline_a.ps1
```

再执行对比评测（把路径替换成上一步生成的 `best_model.pt`）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_cifar10_ab_compare.ps1 -BaselineCkpt "experiments/.../checkpoints/best_model.pt"
```

评测输出位于新实验目录下：
- `ab_comparison.json`：结构化结果
- `ab_comparison.md`：可直接阅读的结果表

---

## 5. 可复现与治理约定

- 实验自动保存：
  - `merged_config.yaml`
  - `meta.json`（包含 git hash）
  - `requirements_snapshot.txt`
  - `merge_meta.json`
  - `final_metrics.json`
- 通过 `.gitattributes` 约定 LFS 管理模型与大文件。
- 通过 `.gitignore` 屏蔽实验日志、缓存、环境与原始数据目录。

---

## 6. 进一步扩展建议

1. 在 `src/data/` 增加 CIFAR-100、Tiny-ImageNet、ImageNet-100 的真实加载器。  
2. 在 `src/merge/ot_fusion.py` 落地真实 OT 代价与运输计划求解。  
3. 为宽度不一致情形（`d_A != d_B`）加入投影对齐模块。  
4. 补充 feature-alignment 训练入口（逐层组优化 + 全局微调）。  
5. 增加 `docs/ablation.md`，规范记录 DP 代价函数与融合系数消融结果。  
