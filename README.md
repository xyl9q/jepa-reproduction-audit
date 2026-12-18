# Intent-JEPA：RoboTwin 少样本控制的独立研究

本仓库研究一个由公开工作启发、可独立检验的假设：约 18M 参数、从零训练的视觉 JEPA，结合 INTACT 风格的 intent-to-action 算子与 encoder-side demand/supply 约束，能否从 10–16 条 RoboTwin `handover_block` 专家轨迹学习闭环双臂控制，并泛化到未训练的物体初始位置。

这是独立实现，不是未公开方法的精确重建。INTACT 的输入语法和不对称梯度来自已公开方法；本仓库的视觉架构、RoboTwin 训练协议以及 demand/supply capacity estimator 是面向该实验构造的实现。详细边界见 [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md) 和 [CLAIMS.md](CLAIMS.md)。

English summary: an independent, falsifiable RoboTwin study inspired by the public INTACT and SADL work. The repository publishes code, preregistered protocols, and weight-free raw metrics. It does not present this estimator as an implementation of an unreleased method.

## 当前结果

截至 2026-12-18：

- 21/21 个预注册训练 run 完成，每个 100 epochs，记录中没有非有限指标或失败进程。
- 主矩阵为 5 个变体 × 3 个种子；`full` 另有 10/12/16 条轨迹的数据量曲线。
- `full_n12_s47` 已完成 epoch 1/5/10/25/50/100 的 held-out 离线评估。
- RoboTwin 闭环成功率尚未测量，因此当前所有公开结果都是训练或离线诊断，不是任务成功率。

12 条轨迹、三种子最终训练诊断：

| Variant | Goal action loss ↓ | Hidden centered energy | Latent centered energy |
|---|---:|---:|---:|
| `full` | 0.00447 ± 0.00095 | **0.85057 ± 0.00348** | 0.89365 ± 0.02070 |
| `no_sadl` | 0.00139 ± 0.00022 | 0.75563 ± 0.04435 | **0.91449 ± 0.03553** |
| `no_jepa` | **0.00039 ± 0.00005** | 0.82742 ± 0.00859 | 0.67628 ± 0.00759 |
| `goal_bc` | 0.00277 ± 0.00139 | 0.19261 ± 0.10432 | 0.04459 ± 0.05840 |
| `no_intent` | 0.00040 ± 0.00009 | 0.29850 ± 0.01125 | 0.90808 ± 0.00215 |

这些方法优化的目标不同，不能用 total loss 直接排序。完整结果、非单调训练阶段和原始 100-epoch 曲线见 [结果快照](results/2026-12-18/README.md)。

## 模型

默认模型有 18,205,473 个参数：

1. 三视角共享的 ResNet-18 规模视觉 encoder，从零训练；
2. attention 多视角融合与 14 维关节状态编码；
3. 192 维 projected JEPA latent；
4. 由 16 步动作块条件化的 latent dynamics predictor；
5. 共享的 local/goal intent-to-action operator；
6. endpoint variance/covariance proxy 与实验性 demand/supply bridge。

Intent 路径遵循以下结构：

```text
local intent = z(t+16) - z(t)
goal intent  = stopgrad(z(goal)) - z(t)

[z(t), intent, z(t) * intent, previous_action] -> 16 x 14 action chunk
```

Demand/supply bridge 使用：

```text
demand = sqrt(endpoint regularity * endpoint excitation)
supply = min(encoder excitation, h-to-z transmission)
loss   = relu(log(demand) - log(supply))^2
```

这里的 excitation、regularity 和 transmission 是本研究的 compact estimator；精确的官方 SADL 结果应使用对应官方代码和协议。

## 实验协议

- 数据：50 条公开 RoboTwin 2.0 `handover_block` HDF5 轨迹。
- 主训练集：按初始红色方块图像质心选择的中央 12 条轨迹。
- 优化种子：47、48、49；split tie-break seed 固定为 47。
- 消融：`full`、`no_sadl`、`no_jepa`、`goal_bc`、`no_intent`。
- 数据量：`full` 使用 10、12、16 条轨迹。
- 固定目标：训练集空间 medoid 轨迹的成功终态；推理不读取环境未来帧。
- 主指标：16 个预注册空间边缘 reset 上的闭环成功率。
- 离线 action MAE、world cosine、excitation 和 centered energy 仅作为诊断。

完整预注册内容见 [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md)。

## 安装与数据索引

建议使用 Python 3.10、PyTorch 2.4.1 和 CUDA 12.1。RoboTwin 原生依赖使用 NumPy 1.26 ABI。

```bash
python -m pip install -r requirements-research.txt

python scripts/index_robotwin.py /path/to/handover_block \
  --output /data/handover_block/index.json
```

公开数据不随仓库再分发。请从 RoboTwin 官方数据源获取 `handover_block`。

## 训练

单个 run：

```bash
python scripts/train_research.py \
  --index /data/handover_block/index.json \
  --output /data/runs/full_n12_s47 \
  --ablation full --train-episodes 12 \
  --seed 47 --split-seed 47 \
  --epochs 100 --batch-size 32 --workers 4 \
  --image-size 128 --action-horizon 16 --stride 4 \
  --device cuda --model-profile research
```

完整 21-run 矩阵：

```bash
python scripts/run_research_matrix.py \
  --index /data/handover_block/index.json \
  --output-root /data/runs/formal \
  --epochs 100 --batch-size 32 --workers 4 \
  --image-size 128 --action-horizon 16 --stride 4 --device cuda
```

训练器保存 epoch 1/5/10/25/50/100 的预注册模型快照，并记录所有失败 run。

## 离线诊断

```bash
python scripts/eval_research.py \
  --index /data/handover_block/index.json \
  --run /data/runs/full_n12_s47 \
  --checkpoint epoch_100.pt \
  --batch-size 32 --workers 4 --device cuda
```

输出显式保留 `closed_loop_success: null`，避免把离线误差表述为机器人成功率。

## RoboTwin 闭环适配

仓库包含 XPolicyLab adapter 和固定空间 OOD 环境：

```bash
bash scripts/install_xpolicylab_adapter.sh /path/to/RoboTwin
```

固定上游版本：

- RoboTwin: `11702113eb0ef07d57222e2de88770d020b925c5`
- XPolicyLab: `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e`
- INTACT: `f0907464299f29a19844fdcae835f8a47749e5d9`
- SADL: `dc19e23622091251d84ce31cf69b6f8c9e5c493c`

## 测试

```bash
PYTHONPATH="$PWD/src" python -m unittest discover -s tests -v
```

## 许可与引用

本仓库采用 MIT License。使用时请同时引用本仓库以及相应的 INTACT、SADL 和 RoboTwin 原始工作；引用元数据见 [CITATION.cff](CITATION.cff)。
