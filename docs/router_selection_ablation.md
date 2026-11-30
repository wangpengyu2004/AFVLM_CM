# ours_router 分量选择消融

从同一客户端规模、同一训练种子的共享准备状态启动以下三组。所有组关闭冲突
惩罚（`conflict_penalty: 0.0`），虚拟下载不读取冲突缓存。原缓存仍记录已应用
的更新，聚合仍沿用正式方法的完整功能距离、可靠性与服务器增量规则。

| 组 | selection_ablation_mode | 虚拟下载选择 | 可训练、可上传的 LoRA 分量 |
|---|---|---|---|
| A | `shuffled_router` | 在模块内打乱归一化评分的位置，再取 Top-k | 校准得到的 k 个 |
| B | `router` | 在原位置按归一化评分取 Top-k | 同样的 k 个 |
| C | `all_components` | 直接选择 0 至 R−1 | 全部 R 个 |

B 对 A 检验相同 LoRA 参数和因子上传预算下，学到的评分是否比随机支持更有效。
B 对 C 比较选训与全分量训练的性能和成本。A 对 C 帮助观察减少训练分量本身的
影响。C 的 LoRA 训练和上传预算更大，性能也可能低于 A/B。C 保留私有 Router
的训练开销，下载评分仅用于诊断。三组均冻结 LLaVA 主干和视觉连接器。

A 只打乱分数，不重排 A/B 或监督数据，也不对选中位置做二次映射。每个模块、
每次虚拟下载由训练种子、客户端、客户端轮次和模块名派生独立随机流。随机并列
顺序不改变非并列评分的次序。DDP 由 rank 0 选择并广播，训练保持这份原始索引。
A/B 未选 A/B 使用冻结的下载值参与前向。C 的冻结背景为空，固定为 1 的观测 gate
仍覆盖全部 R 个分量。所有组的全局 rank、LoRA scaling、标签尺度 EMA、回归目标、
Router 布局、本地优化器和全局评估协议均使用同一 profile。

## 启动

在项目根目录，使用一个已经生成的最新版正式 `ours_router` profile。它应启用
`conflict_router`、`local_frozen_background: true`、
`router_supervision: full_candidates` 和 `staleness_mode: full_functional_absolute`，
并冻结 reference-DDP 批次配置。没有这样的 profile 时，在服务器上先运行：

```bash
python tools/generate_system_profiles.py --profile router_full_huber_g075_e1_bs2_ga4_r10_s42
```

以下命令示例使用每任务 2 个客户端、训练种子 42。可用 `--scale 5`、`--scale 10`
或其他 `--seed`。同一 profile 的虚拟 Plan 对训练种子保持固定；更改 `--seed`
改变准备和训练的随机流。

```bash
# 仅检查配置、标注和路径，展示调度顺序与输出目录
python scripts/ablations/run_router_selection.py --experiment-id select01 --profile router_full_huber_g075_e1_bs2_ga4_r10_s42 --scale 2 --seed 42 --dry-run

# 共享准备只做一次，随后顺序执行 A、B、C
python scripts/ablations/run_router_selection.py --experiment-id select01 --profile router_full_huber_g075_e1_bs2_ga4_r10_s42 --scale 2 --seed 42
```

用 `--groups` 指定本次要跑的组和顺序。例如 `--groups C A` 先跑全分量组 C，
再跑 A。`--groups C A B` 会按该顺序跑完三组。组名用空格分开，每组只写一次。

```bash
python scripts/ablations/run_router_selection.py --experiment-id select01 --profile router_full_huber_g075_e1_bs2_ga4_r10_s42 --scale 2 --seed 42 --groups C A
```

也可先独立准备，再任选未启动的一组。同一实验 ID、规模及种子复用原准备：

```bash
python scripts/ablations/run_router_selection.py --experiment-id select01 --profile router_full_huber_g075_e1_bs2_ga4_r10_s42 --scale 2 --seed 42 --prepare-only
python scripts/ablations/run_router_selection.py --experiment-id select01 --profile router_full_huber_g075_e1_bs2_ga4_r10_s42 --scale 2 --seed 42 --group B
```

训练采用原 `client_ddp` 入口，服务器可见 GPU 数要与 profile 冻结的设备数一致。
每个子进程任务独立载入共享准备。准备失败会停止调度，某组失败会保留其结果并
记录失败状态，且继续调度其余未运行的组。已运行的组不能用同一个 ID 和种子重跑。
如已有某组结果，使用 `--group` 或 `--groups` 补跑尚未启动的组。正式训练没有安全中途续跑，`--resume`
明确报错，失败后重新运行使用新实验 ID。

### 两台服务器分别跑 C 和 A/B

两台机器应从同一绝对路径访问共享项目和 `runs/ablations/`，使用相同代码、
profile、数据、模型和可见 GPU 数。先在任意一台运行一次 `--prepare-only`。
共享准备完成后，分别启动下面两条命令：

```bash
# 服务器 1：只跑 C
python scripts/ablations/run_router_selection.py --experiment-id select03 --profile router_full_huber_g075_e1_bs2_ga4_r10_s42 --scale 2 --seed 42 --groups C

# 服务器 2：顺序跑 A、B，同时服务器 1 可以继续跑 C
python scripts/ablations/run_router_selection.py --experiment-id select03 --profile router_full_huber_g075_e1_bs2_ga4_r10_s42 --scale 2 --seed 42 --groups A B
```

两边共用同一准备状态和 manifest。状态写入时短暂持有 `.manifest.lock`；
训练时只依赖 manifest 中已登记的组，其他服务器可登记不同组。相同规模、
种子和组只能登记一次。两台机器如果各有独立存储，需要先提供同路径的共享目录，
否则同名实验会各自创建准备状态。

## 输出和汇总

```text
runs/ablations/
├── shuffled_router/<experiment-id>/2clients/seed_42/  # A 组结果
├── router/<experiment-id>/2clients/seed_42/           # B 组结果
├── all_components/<experiment-id>/2clients/seed_42/   # C 组结果
└── router_selection/<experiment-id>/
    ├── manifest.json
    ├── 2clients/seed_42/
    │   ├── configs/
    │   └── shared_preparation/
    └── summary/
```

三组通过同一实验 ID 在 manifest 中关联。已存在的旧布局结果仍可用原 ID 汇总；
新布局用新的实验 ID 启动。

`shared_preparation/` 保存版本 0 的 LoRA A/B、每客户端每模块容量，以及现有 probe
输出的 Router 权重、AdamW 状态和标签尺度。共享文件按 SHA-256 校验，每组从磁盘
分别反序列化，自己的检查点和日志写入各组目录。manifest 保存代码提交和源码摘要、
配置快照位置、分区标注/系统画像/Plan 摘要、模型目录文件清单指纹、准备状态和结果
路径。模型清单指纹使用相对路径、大小和修改时间。图片使用相同只读根目录，
dry-run 不逐张校验图像，也不加载权重。

`events.jsonl` 中 `router_diagnostics.ablation_selection` 保存模式、种子、准备 ID、
候选 rank、校准 k、实际选择数和索引、原评分、归一化分数、实际选择评分、A 组排列
及冲突系数。C 组实际选择评分为空。汇总给出校准 k/R 和实际选中比例的频数，以及
A 在同一下载分数上与不打乱时的选择差异。k=R 的模块不纳入差异分母。现有排序诊断
继续反映对梯度代理标签的拟合。

```bash
python scripts/ablations/summarize_router_selection.py --experiment-id select01
```

结果为 `summary/per_seed.csv`、`per_seed.json` 和 `across_seeds.json`。六任务
平均使用各任务现有的报告指标等权计算，依次为分类 accuracy、字幕七项
`FCIT_caption_average`、VQA accuracy、ChartVQA accuracy、FigureQA accuracy、
Grounding IoU@0.5 accuracy。它是本消融用于并列查看的复合分数，正式评估仍以各任务
原始指标为准。缺任一任务时复合分数留空。任务结束分数只取最后一次成功聚合后的
精确服务器版本，并且必须与最终分数来自同一评估集。常规中间评估使用验证集，
因此通常缺少该时点的最终评估集分数。本消融不增加评估，缺失值按原因记录。

可训练 LoRA 参数量统计实际可训练的 A/B 元素，不含私有 Router。上传量累计实际
delta 张量字节，含收到后被拒绝的上传，不含索引、诊断日志或传输协议开销。
正式运行 wall time 包含模型启动、训练与评估，共享准备另记。CUDA 峰值取各训练
rank 的 PyTorch allocator 最大值。实测成本与虚拟 Plan 时间分别解释。
每个指标单独统计有效种子数、均值和样本标准差；单种子标准差留空。
