# JEPA reproduction audit

[![tests](https://github.com/xyl9q/jepa-reproduction-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/xyl9q/jepa-reproduction-audit/actions/workflows/tests.yml)

这是一个面向 AutoDL 的独立复现与审计工具箱，用来核验孙俊涵等人已经公开的
[INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) 与
[SADL](https://github.com/zju3dv/SADL) 结果。

> **重要边界：** 本仓库不是孙俊涵在 2026-12-13 宣称“彻底解决 JEPA”的官方实现，也不能在
> 新论文、代码、权重和完整协议公开前复现那个尚未披露的方法。这里先复核可公开验证的
> SADL/INTACT 工作，并为后续官方发布保留可追溯的实验框架。

English summary: this is an independent, provenance-first harness for the publicly released INTACT/SADL
artifacts. It is **not** a reproduction of the unreleased “solved JEPA” claim.

## 这个仓库解决什么

- 固定官方 Git commit 和 Hugging Face revision，避免上游更新后结果悄悄漂移。
- 在下载前检查数据盘空间，支持 Hugging Face 断点续传和可选 SHA-256 校验。
- 区分“验证作者权重”与“从随机初始化复现训练”，不混淆证据等级。
- 自动保存命令、GPU/驱动/PyTorch 环境、原始日志和结果 JSON。
- 对少量 episode 的安装测试明确标注 `smoke`，只有官方 3 seeds × 100 episodes 才标注
  `paper-protocol`。

详细的主张与证据边界见 [CLAIMS.md](CLAIMS.md)。

## 数据与机器预算

| 目标 | GPU | 数据盘最低建议 | 说明 |
|---|---:|---:|---|
| 下载并检查默认权重 | 0 | 5 GB | 权重约 36 MB，不含评测数据 |
| Reacher 权重评测 | 1 | 110 GB | `reacher.h5` 为 98.9 GB（92.2 GiB） |
| Reacher 从头训练 | 4 | 130 GB | 官方单任务 cell 为 5,696 steps |
| 四任务从头训练 | 4 | 280 GB | 四个 HDF5 合计约 260 GB（242 GiB） |

官方文档称标准内核训练峰值约 2.6 GB/卡，但协议固定为 4 卡全局 batch 256。优先租 4 卡同机实例；
显卡不必为了显存盲目上 H100。评测只需一张卡。

## AutoDL 快速开始

建议选择带 PyTorch/CUDA 的镜像，并把代码与数据都放在 AutoDL 数据盘：

```bash
git clone https://github.com/xyl9q/jepa-reproduction-audit.git
cd jepa-reproduction-audit

export JEPA_AUDIT_ROOT=/root/autodl-tmp/jepa-audit-runtime
bash scripts/setup_autodl.sh
source "$JEPA_AUDIT_ROOT/.venv/bin/activate"
export JEPA_AUDIT_ROOT
```

如果 Hugging Face 官方站点连接困难，可在下载前临时设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### 1. 先做最小下载检查

只下载默认的 INTACT 四任务 Reacher 权重，不下载 98.9 GB 数据：

```bash
python scripts/fetch_artifacts.py --checkpoint
```

### 2. 下载 Reacher 数据并校验

下载支持断点续传。SHA-256 会完整读取约 99 GB 文件，可验证存储是否损坏：

```bash
python scripts/fetch_artifacts.py \
  --datasets reacher \
  --checkpoint \
  --verify-sha256
```

### 3. 跑 10 局 smoke test

```bash
python scripts/run_eval.py \
  --task reacher \
  --model intact \
  --training four_task \
  --checkpoint-seed 3072 \
  --planner direct \
  --seeds 0 \
  --episodes 10
```

这一步只验证环境、数据、权重和评测链条能跑通，不能与论文的 300 局结果直接比较。

### 4. 跑完整官方评测协议

```bash
python scripts/run_eval.py \
  --task reacher \
  --model intact \
  --training four_task \
  --checkpoint-seed 3072 \
  --planner direct \
  --seeds 0 1 42 \
  --episodes 100 \
  --run-name published-reacher-seed3072-full

python scripts/summarize.py \
  "$JEPA_AUDIT_ROOT/results/runs/published-reacher-seed3072-full"
```

官方上游对该权重报告 93.0% 成功率。不同 GPU 可能带来细微数值差异，因此仓库保存逐 episode
原始结果，而不是只留一个百分比。

## 从头训练

### 成本较低的单任务训练

先准备 Reacher 数据，然后运行官方 `INTACT_REACHER_S3072` cell：

```bash
python scripts/fetch_artifacts.py --datasets reacher
python scripts/doctor.py --require-gpus 4
python scripts/run_train.py \
  --cell INTACT_REACHER_S3072 \
  --gpus 0,1,2,3 \
  --run-name train-intact-reacher-s3072
```

脚本使用固定的官方 `matrix.json`，再次执行同一个 `--run-name` 会由上游 checkpoint 自动续训。
训练完成后评测新权重：

```bash
python scripts/run_eval.py \
  --task reacher \
  --model intact \
  --training single_task \
  --planner direct \
  --checkpoint-path "$JEPA_AUDIT_ROOT/results/runs/train-intact-reacher-s3072/official_runs/INTACT_REACHER_S3072/exports/reacher" \
  --run-name fresh-train-reacher-s3072-full
```

### 四任务训练

```bash
python scripts/fetch_artifacts.py --datasets pusht cube reacher tworoom
python scripts/run_train.py \
  --cell INTACT_4T_S3072 \
  --gpus 0,1,2,3 \
  --run-name train-intact-4t-s3072
```

四任务一个 epoch 为 22,782 optimizer steps。先跑单任务、确认环境稳定，再决定是否承担四任务成本。

## 结果目录

每次运行生成：

```text
$JEPA_AUDIT_ROOT/results/runs/<run-name>/
├── run.json             # 命令、参数、证据类型、上游 revision
├── environment.json     # GPU、驱动、PyTorch、磁盘和 commit
├── console.log          # 原始标准输出/错误
├── result.json          # 官方 evaluator 的结构化结果（评测时）
└── REPORT.md            # summarize.py 生成的简报
```

大文件默认不进入 Git。准备发布结果时，只复制经过检查的 JSON、日志摘要和报告，不要提交 HDF5、
checkpoint、缓存或 token。

## 关于 SADL 主张的严格复现

当前官方训练矩阵固定 `SADL=0.01`，可直接复现的是带 SADL 的训练与控制结果。“50% → 0% collapse
rate”等消融结论需要无 SADL 对照、10 个训练种子及论文所用判定规则；在官方对照协议未以同等完整度
公开前，本仓库不会通过私自改一个超参数就声称复现了该结论。后续若官方公布“彻底解决 JEPA”的
材料，也会先登记版本、假设、基线和失败条件，再加入实验。

## 上游与许可

- SADL: arXiv `2611.21596`, official code under MIT.
- INTACT: arXiv `2607.26056`, official code under MIT.
- 本仓库只提供审计脚本，不重新分发数据集或权重。数据、模拟器资源和 checkpoint 遵循各自上游许可。
- 本仓库采用 MIT License；引用时请同时引用原论文和原作者代码。

