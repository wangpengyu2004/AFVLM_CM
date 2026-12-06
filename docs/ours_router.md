# ours_router：容量预估、私有 Router 与近期任务冲突选择

使用独立入口比较随机支持、Router 支持和全分量训练，见
[分量选择消融](router_selection_ablation.md)。

客户端与选择流程沿用 **2026-11-04** 确认的设计：
**完整预估并预热 Router → 初始化共同全局 LoRA → 贡献评分减冲突惩罚选择
→ 完整下载背景下训练选中紧凑 LoRA → 按完整功能距离立即增量聚合 → 更新近期方向。**
新模板在普通聚合与提交之间加上多任务 Router 分量缩放。

新增默认配置 `local_frozen_background: true`、
`staleness_mode: full_functional_absolute`。缺少这两个字段的旧冻结 profile
仍执行紧凑前向和选中支持的相对陈旧度；需生成新 profile，不能直接续接旧算法 checkpoint。
完整候选监督另由 `router_supervision: full_candidates` 启用；缺少该字段仍使用原选中集合监督。
本版只使用Huber回归和原模块标签尺度EMA，`router_rank_lambda: 0.0`。
Spearman、Top-k/Top-1重合率仅作诊断，不进入训练目标。
旧配置缺少 `router_rank_lambda` 时同样采用Huber-only训练路径。

最新窗口为 **每任务最近 L=3 次成功聚合上传，并且记录年龄不超过 T=24 次全局成功聚合**。
不是每客户端三次，不是每分量三次，也不是全局最近18次。

此版本仍注册为 `ours_router`。旧 `ours`、`ours_hc` 和其他基线保留。
源码不自动迁移旧冻结配置：缺少模式参数时仍为 legacy；显式
`overlap_switch` 仍运行前一版集合开关/历史保护。新模式为 `conflict_router`。

## 配置与直接启动

共同训练参数在 `configs/base.yaml`；候选容量在
`configs/models/llava15_7b_router_lora.yaml`；本方法参数在
`configs/methods/ours_router.yaml`。默认候选 rank32、LoRA alpha64；
默认本地训练由 base 控制，当前 epoch1、每卡 batch2、梯度累积4、学习率2e-5、
文本上限2048。八卡有效批量64，与其他方法共同采用新预算；训练循环、采样、DDP和
多模态collator代码不变。单卡客户端使用batch2/累积32对齐64，不要求继续保持128。
旧bs4/累积4的profile仍保留原预算，必须新建profile/Plan；不要复用旧128预算的Plan。

在服务器项目根目录、已配置的 Python 环境中生成新的不可变 profile：

```bash
python tools/generate_system_profiles.py --profile router_full_huber_g075_e1_bs2_ga4_r10_s42
```

生成所有普通方法在2/5/10三档的完整配置，以及 system profile、TrainPlan、manifest。
profile 名称只是标识，不会代替 YAML 设置参数。生成前检查 base，勿仅修改名字。
离线无 GPU 的电脑生成八卡参考配置时，可额外传 `--reference_world_size 8`；
服务器默认自动识别可见 GPU，无需在 base 手填卡数。

数据、epoch、batch等预算未变时，可以复用既有 Plan：
在同一生成命令末尾加 `--reuse_plans_from 你的旧profile名称`。
新算法不要求更改虚拟系统条件；不得覆盖旧 profile，不能把旧模式配置直接当成新方法。
准备阶段的额外训练和初始化不属于正式 Plan。

选择一个规模运行即可，无需另一套生成器或 torchrun 命令：

```bash
bash scripts/run_one.sh ours_router 2 router_full_huber_g075_e1_bs2_ga4_r10_s42
bash scripts/run_one.sh ours_router 5 router_full_huber_g075_e1_bs2_ga4_r10_s42
bash scripts/run_one.sh ours_router 10 router_full_huber_g075_e1_bs2_ga4_r10_s42
```

启动器按 capability 自动选择 client_ddp，全部可见 GPU 共同训练一个客户端。
YAML 的 client_parallel + executor_policy: capability 是统一入口，不表示本方法实际
使用每卡一个客户端。私有 Router 需要协调执行器，不能强制改成 worker pool。
普通生成器、run_one、数据、评估协议及正式 Plan 的起始/到达顺序均保持原设计。

## 可选服务器校正

### 多任务 Router 分量缩放（新模板）

`server_calibration_enabled: true` 与 `server_calibration_mode: multitask_router_gate`
启用此模式。全秩预热后为每个客户端登记一份推理快照。正式上传只附带推理头参数、模块映射、
模块尺度和有效标记，以及客户端、任务与本地轮次。服务器仅在到达时更新快照，同一事件中允许
使用当前上传带来的新快照。已结束任务保留最后一份有效快照，仍参与后续候选评分。

服务器先按原 `alpha` 得到普通聚合候选。所有缓存 Router 对同一候选的 A/B 分量特征评分，
用同一快照的 `scale + eps` 恢复量纲，再在每个模块内对同任务的有效客户端取均值。
只给本次普通聚合确实改变、且当前任务和至少一个其他任务均有有效评分的分量求缩放系数。
对整个上传联合求解 `lambda * ||z||² / 2 - s_qᵀ z + mu * mean_p(max(0, -s_pᵀ z))`。
因此同一个任务先跨模块汇总有符号变化，再对预计损失上升计入惩罚。零延迟上传同样适用。
这个目标评估的是额外缩放的预测损失变化。新版不叠加等待区间或已结束任务的几何惩罚。

只将选中的候选 B 列乘以 `1 + z`，并复核实际存储精度下的预算和目标下降。每列的缩放
上限为 `min(tau, xi * ||F_j|| / (||W'_j|| + eps))`。其中 `F_j` 是该分量的普通写回变化，
`W'_j` 是普通候选的完整分量。`router_gate_tau`、`router_gate_xi`、`router_gate_peer_weight`
分别默认 `0.05`、`1.0`、`1.0`。`server_calibration_lambda` 默认 `1.0`。
无足够评分时直接提交普通候选。每次上传仍只提交一次，Router 选择窗口记录最终实际写回。

预热通信量在 `client_calibration.json` 中报告。正式快照的张量和控制字段字节数在
`events.jsonl` 的 `router_diagnostics.communication` 中报告，可分别与 LoRA 因子通信对比。
`router_diagnostics.multitask_router_gate` 记录用到的快照版本、缩放系数和任务损失代理。
这些通信是按协议统计的逻辑负载。客户端优化器状态继续留在客户端，本地训练不增加 VLM 前向。

### 旧版几何校正

`ours_router` 方法模板启用了 `server_calibration_enabled`。缺少该字段的旧冻结配置继续使用
原聚合。启用时，服务器先按原来的 `alpha` 将上传的
LoRA 因子增量写入当前模型，得到普通候选。每个有上传分量的模块分别进行以下操作：

1. 用同一份上传和同一 `alpha` 在下载快照上计算参考方向。候选和参考都使用完整的
   功能变化 `scaling * (B_after @ A_after - B_before @ A_before)`。
2. 读取下载版本（不含）至到达时的服务器版本（含）之间的全部其他任务写回。每次写回
   在整个模块上归一化，内积包含不同 LoRA 分量之间的交叉项。有有效记录的任务等权，
   任务内记录均分权重。Router 的近期窗口只用于分量选择，不限制服务器校正的记录数。
3. 任一有效历史方向出现负投影时，按 `server_calibration_mode` 校正。`b_then_a`
   先固定普通候选 A 求 B，再固定实际保留的 B 求 A。普通候选仍是两步共同的比较基准。
   缺少该字段的旧 profile 使用 `b_only`，沿用原 B 校正和验收规则。
4. 最终仅提交一次，历史记录实际变化，包括服务器校正涉及的额外 A 行和 B 列。上传索引和通信量
   仍按客户端实际提交的分量统计。随后 Router 会使用更新后的真实历史。

`b_then_a` 还保护本次上传的全部有效分量。用同一个 `alpha` 在下载快照上分别计算各分量的
功能变化，范数超过 `conflict_min_norm` 的分量都参与，按范数占比分配权重。总权重为
`server_calibration_client_weight`，默认 `1.0`。
对等待历史和结束任务，惩罚最终写回的负投影。客户端分量只惩罚相对于普通候选的投影削弱。
A 步使用实际保留的 B，因此继承 B 步对所有方向的影响，也包含 A、B 校正之间的乘积项。
即使 B 步没有通过验收，A 步也可从普通候选尝试。按真实存储精度检查完整目标下降和总校正
沿整模块参考方向的投影容差，A 步无法改善时保留已通过验收的 B 候选或普通候选。

`server_calibration_finished_weight` 是旧几何校正的已结束任务冲突项权重。
设为 `0` 或沿用缺少此字段的旧 profile 时，校正仅使用版本区间内的方向。
服务器确认某任务的所有计划作业都已提交或收到终态后，从该任务最近三次成功写回中，
每个模块按由新到旧的顺序冻结最多两个非零方向。两个方向的绝对余弦需要小于 `0.95`。
这些记录独立于 Router 窗口。后续上传即使下载版本等于到达版本，也会检查冻结方向。
两项历史冲突分别在有有效方向的任务之间等权，任务内按有效方向数平分。同一写回符合两项
条件时，会分别贡献给两项。权重不随年龄增长。
`finished_task_protection` 记录任务冻结时选中的上传。校正诊断同时记录两个来源的有效方向数、
负投影数和冲突前后值。开启这项保护需从新运行开始，旧 checkpoint 不含冻结记录。

`server_calibration_lambda` 默认 `1.0`。顺序校正中两步共用这个正则系数。
服务器在 CPU 保留最早在途下载版本之后的完整写回。最早下载版本推进后，服务器释放该版本
及更早的校正记录。计算时逐模块逐条读取低秩因子，只有存在冲突时才构造因子空间求解张量。
启用后，在 `events.jsonl` 的
`result_metadata[].router_diagnostics.server_calibration` 记录版本区间、有效记录数、触发与
实际校正的模块数、冲突量、参考投影误差、额外修改的分量索引、耗时和缓存字节数。
早期使用 Router 窗口做校正的 checkpoint 缺少完整版本历史，需要从新运行开始。

通过 `configs/methods/ours_router.yaml` 生成新的配置快照即可使用服务器校正。
数据、训练预算和虚拟系统参数相同时，可以沿用旧 Plan，例如：

```bash
python tools/generate_system_profiles.py --profile router_multitask_gate --reuse_plans_from YOUR_OLD_PROFILE
bash scripts/run_one.sh ours_router 2 router_multitask_gate
```

旧冻结 profile 仍按各自配置运行。A/B/C 分量选择消融派生配置关闭服务器校正，继续比较分量选择。

### 去掉聚合权重的单独实验

方法模板 `configs/methods/ours_router.yaml` 的 `method.params.server_unit_alpha` 默认是
`false`。需要去掉聚合权重时，将它改为 `true` 再生成新的 profile。
如果要与已有运行严格配对，复制该次运行的 `resolved_config.yaml`，在副本的
`method.params` 下设 `server_unit_alpha: true`，并指定新的 `output.directory`。
这样会保留原 Plan、seed 和其他参数。
服务器对通过原有接收条件的上传使用 `alpha=1.0`。普通候选和校正参考方向都使用这个值，
依旧计算可靠性并在事件中记录原本的 `original_alpha` 与实际 `uniform_alpha`。
缺少该字段或设为 `false` 时使用原聚合权重。

## 1．一次完整预估与共同初始化

每个客户端从同一初始 LoRA 独立训练完整候选 rank，默认一个本地 epoch，仅用训练集。
在每个完整 optimizer step，读取已累积且同步的、更新前的 A/B 和梯度：

```text
u_j = -sum(b_j * grad_b_j)
Feature_j = concat(a_j/max(norm(a_j),eps), b_j/max(norm(b_j),eps),
                   norm(a_j), norm(b_j))
```

特征和标签来自同一更新前状态，并完全 detach；主 LoRA 正常 AdamW 更新后，
私有 FP32 MLP 用独立优化器做有符号 Huber 回归。没有 v 标签，没有额外 VLM
前向/反向，Router 的损失和预测不进入主模型损失。当前主训练无 GradScaler；
已有梯度 hook 位于完整累积/DDP同步之后、主 optimizer 更新之前。
若以后引入 AMP scaler，必须保留“unscale 后读梯度”的约束。

Router 当前模板设置 router_sharing: layer：每个客户端、每个 Transformer 层拥有
独立评分网络，同一层 Q/K/V/O 共用该层网络；不同层即使维度一致也不共享权重。
保留原结构：输入 -> Linear(hidden32) -> SiLU -> Linear(1)，仅一个隐藏层，
对当前LLaVA投影即8194->32->1，没有增加隐藏层或改成64维。
评分和预估/正式监督均按真实 layers.N 模块名定位同一网络，不依赖客户端编号。
同层模块必须有相同输入/输出特征维度；不满足时明确报错，不静默拆成多个网络。
32层时每客户端32个网络、约839万参数；12客户端权重和Adam状态常驻估算约1.125GiB/卡，
不含临时内存。Router每次更新后立即清除已消费梯度，不再为所有闲置客户端保留梯度；
当前正在回归的一个客户端仍临时需要约32MiB梯度。Router权重和Adam状态仍在GPU，
不在每个optimizer step搬运Adam状态；真实峰值仍须服务器测量。
各层参数独立，沿用原客户端AdamW参数组、全局损失平均和梯度裁剪规则。

默认 hidden32/SiLU、学习率0.001、Huber delta1、weight_decay0、eps1e-8、
梯度范数上限1。模块内标签使用绝对幅度 EMA（beta0.9）作尺度，第一次有效值初始化；
它不是方向历史。全零标签跳过，不把未观测分量填成零标签。
如果整个预估没有任何有效 Router 监督，明确报错，不冒充已经预热的评分器。

旧冻结配置缺少 router_sharing 时仍使用原 dimension 共享，旧私有checkpoint仍可加载。
新的按层私有checkpoint包含router_layout，拒绝静默加载维度共享权重或不匹配的层映射。
服务器应生成新profile启用按层配置；本地不预生成。仅改变Router结构不要求新建系统
画像/Plan，预算兼容时仍可用 --reuse_plans_from 旧profile名称。旧实验结果不能直接
当作新结构结果，两种结构的评分/选择和正式性能可能不同。

预估结束，用有效更新 kappa*B*A 的奇异值平方能量估计容量：
达到95%累计能量的最小整数 rank，默认下限1、上限不超过候选 rank。
使用 QR 后 rank 规模的小核心做 SVD，不物化完整 BA，不重排或旋转 A/B；
容量不足/零能量会记录 energy_valid、threshold_met、bounded_by_maximum。
当前预估假设初始有效 LoRA 输出为零；代码显式拒绝非零 B 的初始状态，
防止把端点 BA 错当成相对更新。后续各模块容量固定，选择位置可变。

所有客户端预估后，形成正式训练的共同版本零起点：

```text
omega_i = (1 / number_of_tasks) * n_i / sum_{clients in task(i)} n
A_global_0 = sum_i omega_i * A_probe_i
B_global_0 = sum_i omega_i * B_probe_i
```

这是明确的工程选择：任务等权、同任务内部按样本数加权。
分别平均 A/B 不等价于平均 BA，不声称无损融合。
私有 Router、其 optimizer 与标签尺度保留；正式 LoRA optimizer 重新初始化。
初始化不计入正式上传、评估间隔或 server_version；正式方向窗口从空开始。
额外预估成本与初始化权重完整记录，不能忽略它们与无准备阶段基线的成本差异。

## 2．虚拟下载时评分，固定支持紧凑训练

客户端下载完整全局 A/B，为所有候选分量打分并提供固定背景：

```text
s_j = private_router(Feature(A_global[j], B_global[:,j]))
s_normalized_j = s_j / (max(abs(s)) + eps)
z_j = s_normalized_j - conflict_penalty * c_task,j
S = TopK(z, calibrated_rank)
```

默认 conflict_penalty=0.3 是对话中的工程起点，不是调优结论。
只有本任务和至少另一个任务在该位置均有有效累计方向时才扣分；
未知位置暂不惩罚，也不放进平均分母，不设中性先验或强制探索。
即使客户端首次正式参与，若选择时已有有效冲突信息，也照常使用。
精确并列用独立固定种子打破，不消耗主模型/dropout随机流。

评分和冲突快照取自 **Plan 的虚拟下载事件**。物理训练稍后执行不会重新选择；
rank0 广播整个控制选择，DDP各副本索引/形状相同。
客户端提取选中的 A 行/B 列组成真正的小 Parameter，未选分量复制为下载时的固定背景。
本地前向为 W0 + kappa*(B_unselected_download*A_unselected_download + B_selected*A_selected)。
固定背景不进优化器、不上传，仍须保留经过输入激活的梯度。内部按选中/未选顺序
临时拼接因子计算，PEFT原有dropout仅作用一次、scaling仅作用一次；不构造稠密BA。
参数与上传保持紧凑，但中间激活及因子前向使用完整rank，不能声称总计算等同紧凑模型。
本地结束恢复原始因子及forward，后续客户端和全局评估不带临时背景。
始终保留全局 kappa=alpha_global/R_global，不按局部 rank 改缩放。
单次参与的索引固定，Router继续旁路学习，只影响下一次参与。
不申请空位、不重置少用分量，不强制独占、换位或永久封禁。
结构切换沿用既有方法私有的 DDP 解包/重建路径，公共训练器不改变。

### 完整候选贡献监督

正式训练为每模块所有原始rank位置建立恒为1的叶张量h（requires_grad=True），
在A输出到B输入之间乘h，内部排列映射回原始全局索引。h不注册为Parameter或buffer，
不进LoRA/Router优化器、参数裁剪、快照或上传，也不决定选择/容量。
正常累积反向同时得到全部位置的h.grad，包括A/B冻结的背景位置。
每完整optimizer step读取u=-h.grad；h始终为1，读取后清空grad，本地结束移除全部gate。
DDP不自动同步这些普通叶张量，因此将所有模块梯度和存在标志打包，一次SUM
all_reduce后除以world_size。归约不修改A/B梯度；缺失或非有限标签显式报错。
输入为该步当前选中A/B与下载时冻结背景重建的完整候选特征，和标签来自同一更新前状态。
随后主LoRA正常更新，再用detach的完整特征/标签更新Router，Huber按各模块完整R平均。
预估阶段全部A/B可训练，继续用等价的B侧标签覆盖完整池，保持原有预热路径。
不额外调用VLM前向或反向；新增gate乘法/梯度、一次小向量归约和全候选特征存储。
R32、128模块时特征约128MiB/副本，归约向量含存在标志约16.5KiB/step，
实际激活/耗时仍需服务器测量。

### Router只使用Huber回归

使用原EMA幅度归一化后的detach标签y，在每个模块全部候选分量上计算
mean_j Huber(s_j,y_j)，再对有效模块等权平均。预估和正式训练均使用该目标。
`router_rank_lambda=0.0` 会直接跳过成对矩阵构造和排序损失计算，避免在标签
差距已预测正确时仍持续拉大分数间隔。特征与标签仍断开梯度，只有私有MLP被更新。
完整冻结背景、全候选gate标签、LoRA训练和上传范围保持不变。

Spearman、Top-k/Top-1重合率仍由已有预测计算并记录，不参与梯度更新。
为兼容显式启用过排序项的旧profile，保留可选实现及参数；当前默认不启用，
`router_rank_min_gap` 在权重为0时不生效。已有profile若显式写了非零权重，
需要改为0或重新生成配置；代码不会静默改变旧配置。
相同系统、数据与训练预算下可以复用Plan，无需重新生成虚拟到达条件。

## 3．按完整功能性距离统一立即聚合

上传：任务/客户端/版本、原始分量索引、相对下载快照的选中 A/B 增量、模块敏感度。
不上传骨干、Router 优化器或完整端点。多任务分量缩放模式单独附送 Router 推理快照。
协议中的 hc_* 是兼容字段名，不是门控。

模块敏感度沿用现有 Module-Gate：跳过首个 optimizer step，累计
abs(0.5*(<grad_A,A>+<grad_B,B>)) 的均值，默认 C=0.25+0.75*S/mean(S)。
新模式中敏感度仍用于原有本地更新能量诊断/极小更新过滤，但不参与rho或模块系数。

新rho只比较下载时和到达时的完整全局LoRA，包含未选分量和分量间交叉项：

```text
D = sum_m ||kappa_m*(B_current A_current - B_base A_base)||_F^2
d = sqrt(D)
rho = exp(-gamma * d)
alpha = server_step_size * rho
A_global[S,:] += alpha * delta_A
B_global[:,S] += alpha * delta_B
```

默认 gamma=0.75、server_step_size=1。同次上传所有模块/分量共用 alpha，无额外0.5上限。
该D使用小Gram矩阵计算，不物化完整权重。无更新能量分母、无本地敏感度权重。
gamma的数值尺度已改变，需检查新运行的absolute_staleness/reliability分布；
旧日志只有selected D，不能反推出完整D。此权重仍不保证更新改善所有任务。
新增导出staleness_mode/absolute_staleness/selected_functional_drift/local_frozen_background；
新模式relative_staleness为空，避免把绝对距离误解为旧比值。
未上传位置不写回。没有重叠开关、频率补偿、历史敏感度分母或任务结束年龄增强。
冲突不再次乘进当前聚合系数。极小能量、非有限值和重复身份仍校验。

## 4．精确近期功能方向：每任务 L=3，最大年龄 T=24

记录真实服务器本次聚合前后变化，而非原始客户端提议：

```text
E_u,m,j = kappa * (b_after a_after - b_before a_before)
```

代码使用等价、数值更稳定的 rank2 因子：

```text
L_u = [kappa*(b_after-b_before), kappa*b_before]
R_u = [a_after, a_after-a_before]^T
E_u = L_u @ R_u.T
<E_u,E_v> = sum((L_u.T @ L_v) * (R_u.T @ R_v))
```

仅缓存每次实际上传分量的因子及内积表 G，历史内积不重复计算；
新增记录只算与已有记录的内积，移除记录同步切除相应行列。
没有随机投影、完整权重矩阵、拼接 delta 的余弦或方向 EMA。
FP16输入提升为FP32因子，小Gram运算/累加用FP64，结果仍存在浮点误差。

全局每成功聚合一个正式上传 t 加1，记录本次 accepted_at：
同任务只保留最近3次成功上传，且 t-accepted_at<=24 才有效；
第24次仍有效、第25次失效。同任务不同客户端共用队列，
新记录只能刷新自己的时间，不能刷新旧记录或未上传位置。
失败、拒绝、重复上传、准备阶段均不进入此窗口。
任务结束后也不永久冻结旧方向，按同一有效期淘汰。

对每个模块、每个分量，把同任务有效记录相加成 M_q。
利用 Gram 分组求和计算 <M_q,M_k> 和范数：

```text
cosine_qk = <M_q,M_k> / (norm(M_q)*norm(M_k)+eps)
d_qk = max(0, -clip(cosine_qk,-1,1))
c_q = mean_{valid OTHER tasks k} d_qk
```

每任务一份累计方向，不按上传次数投票。
没有本任务方向、没有有效其他任务、累计变化抵消或近零时，都标记未知。
范数有效性同时考虑 conflict_min_norm=1e-12 与Gram抵消舍入容差。
这表示“近期功能方向兼容性代理”，不证明另一任务损失一定上升，也不保证频率公平。

候选全局参数和候选冲突窗口先计算并校验，既有 opt-in 事务回调在服务器模型/版本
成功应用后才发布记录。失败不推进方向时钟。保护其他方法的默认回调仍为空。
精确历史因子无损存于CPU内存，dtype和数值不变，小Gram表仍在服务器GPU。
新增聚合时按模块搬回历史因子，再在GPU做索引、FP64内积和累加；不把矩阵计算
改到CPU，不降低缓存精度，也不修改L/T窗口。局部反向传播不再同时占用整份方向因子
显存。缓存checkpoint字段不变，旧缓存可读取，恢复时也按上述设备布局放置。
协调DDP每个进程仍维护相同缓存，CPU内存消耗须乘进程数，并增加每次聚合的传输开销。
因子存储量仍随任务数*L*选择rank*(输入维度+输出维度)增长；factor_bytes是CPU存储字节，
gram_bytes是小Gram表字节，另记录factor_storage_device和gram_storage_device。
这项显存修正不要求重新生成配置或Plan，不会修改批量、梯度累积、优化步数或聚合公式。

本次共同默认已改为batch2/累积4。有效批量由128变64，optimizer steps也会改变，
因此新旧实验不是同一训练预算；所有对比方法应使用同一新profile重跑。
旧结果及配置保留。不要降低文本上限来丢弃多轮监督。

## 日志、导出与实现边界

正常 events/updates/task_metrics、最终指标和可选全局检查点继续使用。
新增/扩展：

- client_calibration.json / capacity_calibration.jsonl：容量、真实准备成本、初始化权重、
  每步任务/Router loss、有效监督数。
- client_private/TASK/client_N/router_latest.pt：客户端私有Router/optimizer，rank0本地保存；
  不属于联邦上传。预估结束时也保存，后续每次成功本地训练更新。
- router_diagnostics：C、D/U/rho、统一alpha、上传索引、下载时所有候选的原评分/归一化评分/
  冲突/有效比较数/最终分数、选择改变数和有效比较覆盖率、各任务窗口时间/年龄/内存。
- 方法checkpoint schema4：精确方向因子、小Gram、记录时钟、Plan、在途选择等；
  跨 legacy/overlap/conflict 模式不能静默迁移。全局检查点不包含全部客户端私有经验，
  本修改没有增加中途训练resume入口。

导出无需模型或图片：

```bash
python tools/export_ours_router_diagnostics.py runs/llava/afvlm_cm/profiles/router_full_huber_g075_e1_bs2_ga4_r10_s42/2clients/ours_router/seed42
```

输出 router_diagnostics 下的 updates、modules、local_steps、capacities、components、
resolutions、conflict_selection、conflict_windows、probe_steps CSV。
新增 router_ranking.csv：逐客户端、任务、optimizer step、模块记录 Spearman 排序相关性、
Top-k重合率和Top-1重合率。local_steps.csv 与 probe_steps.csv 同时包含有效模块均值和
有效模块数（router_spearman_mean、router_topk_overlap_mean、router_top1_overlap_mean）。
其中router_head标识实际使用的层网络；updates.csv另记录router_sharing与router_head_count。
预估/正式逐步日志以及probe_steps.csv/local_steps.csv新增router_regression_loss、
router_rank_loss、router_rank_pairs、router_rank_valid_modules、router_rank_lambda、
router_rank_min_gap；默认router_loss等于Huber回归损失，排序项与有效对数为0。
旧日志没有这些值
时导出留空，不把旧router_loss臆测拆成新损失。排序指标仍在本步Router更新前计算。

诊断复用现有 Router 更新前预测与同一 LoRA 更新前状态的有符号 u 标签，不增加前向、
反向次数或损失项；完整候选标签另需上述一次gate梯度归约。排序统计只由主进程计算；
小统计在每个完整step一次性传回CPU。
Spearman 使用并列平均秩；Top-k = 两个前k集合交集大小/k，默认k=ceil(观察数*25%)，
观察数>=2时保证k小于观察数，另记录Top-1。每行记录n、k、全局索引、候选rank和
独立随机排序的参考重合率k/n（Top-1为1/n），避免把不同池大小的数值直接等同。
常量预测/标签、仅一个分量、无有效监督时结果为null；Top-k截断边界存在并列时也
标记该项无效，不把任意并列打破当成真实排序能力。均值只统计对应指标有效的模块。

当前完整监督配置的预估和正式阶段scope均为full_candidate_components，索引覆盖0..R-1，
可检查完整候选上的Router排序。旧selected配置仍记录selected_components_only，
旧日志不补造未选标签；两种scope不能直接混合比较。诊断不包含冲突惩罚，Top-k统计
仍为预测/标签前25%集合重合率，不能等同于容量k对应的最终选择准确率。
这是同一训练梯度代理上的在线拟合诊断，不是独立验证集的排序泛化或真实性能证明。
旧日志没有这些观测时导出留空，不补造数据；旧配置无需为本次日志改动重新生成Plan。
新模式旧历史列留空，不能把它们当作零历史保护；conflict_selection覆盖所有候选而非
仅上传位置。拒绝时alpha为0。保留导出拒绝覆盖行为，可用 --output-directory 新目录。
日志是上传结束后写入，不是逐步恢复检查点。

最终仍评估完整全局 LoRA 在六个任务的表现，不启用私有Router或任务子模型。
公共训练/DDP、生成指标、数据、原Plan与其他方法配置不变。
额外容量预估、Router回归、方向缓存的内存/显存与传输成本、准备聚合须单独披露；
候选R32也不能宣称与r8基线有相同参数预算。
已提供非训练方程、事务、有效期、配置和兼容性检查；
真实8卡NCCL、峰值显存及最终性能必须在服务器正式实验验证。

## 历史配置兼容

- 缺少 rank_aggregation_mode 或显式 legacy：7c5638b 的预估后恢复初始模型、冷Router、
  原模块级敏感度/频率/历史/结束年龄聚合。
- 显式 overlap_switch：保留此前每客户端最近选择并集、重叠位置使用历史保护分式、
  非重叠位置乘rho、任务结束冻结支持和历史的实现。
- 当前模板 conflict_router：本文新设计。使用新profile，不编辑旧结果对应的冻结配置。
