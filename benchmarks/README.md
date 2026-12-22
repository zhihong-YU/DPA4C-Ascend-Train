# 训练基准数据

以下文件只包含统计值和实现摘要。在仓库根目录运行 `python3 -B benchmarks/verify.py`，无需昇腾运行时即可复算 MFU、覆盖率和配对判定。该脚本从检出的源码重新计算文件摘要，再逐条核对记录。重新检查张量误差和采样文件需要在训练环境中执行 [完整验证](../docs/reproduction.md)。

## 同负载 H100 复测

在仓库根目录运行 `python3 -B benchmarks/compare_h100.py`。按卡数和每卡帧数匹配 [performance.csv](performance.csv) 中的当前版与 [scaling.csv](scaling.csv) 中的扩展观测。详见[测例、计时和峰值分母](../docs/h100.md)。

| 数据表 | 内容 |
| --- | --- |
| [h100.csv](h100.csv) | H100 原生训练，每种配置 3 次独立进程或进程组。 |
| [h100_sync.csv](h100_sync.csv) | H100 双卡对照，两个进程各自保留完整的优化器状态，裁剪前同步梯度。 |
| [gemm.csv](gemm.csv) | 两台设备对同一组方阵的实测窗口。仅用于更换分母的敏感性分析。 |

前两张表的 `world_size` 为设备数，`frames_per_rank` 为每个进程的帧数，`replicate` 为本测例的独立运行序号。每进程均更新 150 步。计时 100 步的墙钟秒数记录为 `window_s`。双卡的内存、首末损失和峰值梯度范数各取较大值。`finite_checks` 表示损失、梯度范数和最终参数通过有限性检查，`identical_final_parameters` 表示所有进程的终态参数摘要一致，单卡天然满足后一项。这两列不衡量两个平台之间的训练精度。

## 如何关联各张表

`device` 表示本机物理卡号，容器内设备号固定为 0。`version` 用 C 表示上一轮实现，A 表示冻结的初始基线，B 表示本分支。数字后缀区分两次独立启动。只在**同一张卡、同一精度**内组成 B1/A1 和 B2/A2。重复性比较使用 A2/A1 和 B2/B1。B1/C 单列，便于了解相对上一轮的增量。

| 文件 | 粒度与用途 |
| --- | --- |
| [performance.csv](performance.csv) | 每个独立进程一行。包含执行顺序、100 步总时间、平均步时、逻辑 TFLOPS、MFU、吞吐、单步中位数和第 95 百分位，以及预热和计时窗口内的显存峰值。 |
| [accuracy.csv](accuracy.csv) | 初始与末步同权重 CPU 对照、首步梯度、裁剪、训练损失与最大范数。带 `label_` 前缀的四列是全批与训练标签的偏差。 |
| [comparisons.csv](comparisons.csv) | 同卡运行之间的比较。候选为分子侧，参照为分母侧。包含完整损失序列、第一次更新和终态张量树的差异。 |
| [updates.csv](updates.csv) | 首步裁剪后梯度、参数改变量，以及拟合网络第 3 层的误差占比与符号翻转。 |
| [matmul.csv](matmul.csv) | 图重放期的矩阵乘形状、任务数、独占时长和矩阵精度标记。 |
| [coverage.csv](coverage.csv) | 三步审计的调用数、同名封顶、重放校准、算子种类和内核统计。重放敏感性只针对 B 检查。 |
| [optimizer_replay.csv](optimizer_replay.csv) | 为最终版优化器提供保存的裁剪后梯度，独立比较第一次参数更新。 |
| [operators.csv](operators.csv) | B 的逐次、逐算子总调用数和命中次数。可和 [同名上限](../configs/operator_caps.json) 逐项核对。 |
| [profile.csv](profile.csv) | 预热阶段的独立设备采样。A、B、C 均有普通调用采样，B 另有模型图重放采样。 |
| [verification.csv](verification.csv) | 代码摘要、同一分支内相对窗口时间与并行窗口数。B 还包括图与即时执行比较、设备任务数和任务直方图变化。 |
| [optimization.csv](optimization.csv) | 开发阶段的代表性实验，含被淘汰的拼接实现。用于说明演化过程，不参加正式复测的汇总。 |

## 开发期计数

[sweep.csv](sweep.csv) 记录开发阶段的队列统计。这里按进程计数，包含基线与重测。正式 A/B/C 实验、独立的仓库训练验证和设备单测均不在此表内。

- `groups` 为实验组数，`jobs` 为计划进程数。`not_launched` 为有计划但未发起的进程数。`completed` 为完成 150 步训练并有数值和覆盖率记录的进程数，含 `base` 次初始基线。`failed` 为启动、编译、执行或中途检查失败，不能作为性能结果的进程数。汇总时在排队和待核对的数量 `pending`、`waiting` 都应为零。
- `strict` 是通过严格数值条件的次数，`initial_fail` 是未通过开发期首步状态筛查的次数，`no_pair` 为没有独立参照的早期运行。`low_coverage` 表示三种主覆盖率之一低于 80%。`high_g` 和 `high_update` 分别表示首步梯度相对 L2 至少 1e-3、首步参数更新相对 L2 至少 15% 的运行数。各项可重叠，不能相加计算淘汰数。
- 该汇总包含计划中断与诊断性试验。最终性能表单独采用同卡交替试验，无开发期最快值替换。

## 计算约定

- `step_ms` 是总窗口时间除以 100。跨运行汇总先取这些平均步时的中位数，再换算 MFU 和帧吞吐。每一轮权重相同。`step_median_ms` 与 `step_p95_ms` 只描述该轮内的 100 个独立步时。第 95 百分位取排序后的第 95 项。
- `position` 从 1 开始。偶数卡按 C、A1、B1、B2、A2 排列，奇数卡按 C、B1、A1、A2、B2 排列。窗口偏移以同一精度最早的正式计时窗口为零点，并行数只计算同一张表中与该窗口相交的其他窗口。不同卡可同时训练。
- `strict_pass` 和 `guard_pass` 分别指严格数值检查和异常检查。`outside` 检查裁剪之前的全部 2,188,865 个首步梯度元素。布尔量用 1 和 0 表示。空白代表这一版本没有对应的测试项。能量单位为 eV/原子，力单位为 eV/Å。
- `gradient-step001` 是首步裁剪后梯度的相对 L2。`updates-step001` 是首步实际参数改变量的相对 L2。`optimizer` 和 `ema` 为首轮状态误差。带 `final` 的列为完成 150 次更新后的比较。`largest_share` 是对首步参数更新误差平方和贡献最大的单个张量所占比例。`passes` 按 [配对条件](../docs/validation.md) 判断，模型与 EMA 的终态误差还要单独检查。
- 覆盖率按扩展 FlagGems 口径。数字列中 `hits` 表示命中次数，`calls` 是总次数。`cap_` 采用逐名称上限，`extra_` 记录估计值所用的补计数。`kernel_ms` 在覆盖表中为审计区间平均每步的内核时长之和。内核重叠时，时长之和可大于端到端步时。
- `code_sha256` 对 B 使用 [文件清单](../src/common/evidence.py) 中以相对路径为键、单文件 SHA-256 为值的映射，按键排序、去掉 JSON 间隔空格后再计算 SHA-256。A 与 C 是本次实验环境中各自的冻结源码快照，使用原运行器的文件清单。仓库仅提供本分支的训练实现。
- `optimization.csv` 的 `initial_state_pass` 是开发期筛查，检查首步各损失项最大绝对差小于 1e-5，以及裁剪后梯度、优化器与 EMA 的相对 L2 各小于 1e-4。单次开发样本与正式配对的判定范围不同。

## 采样时间线

`profile_window.py` 可在本地运行目录内复算采样窗口。它先核对采集级别和步数，再扫描所有内核的开始和结束时间。相同时间戳先处理结束事件。重放任务归并同名内核时去掉系统附加的数字后缀。

```bash
python3 -B benchmarks/profile_window.py "$DPA4_OUTPUT_ROOT/replicate-01"
```

`tasks` 是整个三步窗口的任务数。其余时长列单位为毫秒，按三步均摊。

- `stage_ms`、`computing_ms`、`free_ms`、`preparing_ms` 来自设备采集表。准备时间可与其他阶段重叠。
- `kernel_ms` 对所有任务时长求和。`union_ms` 计算至少有一个内核运行的区间并集。`overlap_ms` 计算至少有两个内核同时工作的区间并集。三路重叠也只计一次。
- `top_type_exclusive_ms` 是独占时长累计最多的内核类型所占时间。`matmul_only_ms` 统计 MatMulV2、MatMulV3 两类矩阵乘的独占部分。`gate_only_ms` 和 `index_only_ms` 分别统计专用门控内核和两类小矩阵索引内核的独占部分。某项为零也可能是当前版本没有该名称的内核。
- `matmul_gate_overlap_ms` 与 `matmul_table_overlap_ms` 分别度量矩阵乘和门控、表计算的交集。三路重叠可同时计入这两列，不能直接相加。

## 矩阵乘形状与独占时间

[matmul.csv](matmul.csv) 将 B 的图重放采样按物理卡、运行和逻辑形状分组，仅包含 `MatMulV2` 和 `MatMulV3`。用 [matmul.py](matmul.py) 在原运行目录复算。

```bash
python3 -B benchmarks/matmul.py "$DPA4_OUTPUT_ROOT/replicate-01"
```

- `m,k,n` 表示逻辑矩阵乘 (M × K) · (K × N)。先读取输出形状 M、N，再从输入元素总数恢复 K，同时核对两侧可能的转置。相同逻辑形状合并统计。
- `tasks`、`duration_ns`、`exclusive_ns` 为全部三步的任务数、任务时长总和、同一时刻没有其他设备内核运行的时长。两个时间列都以纳秒为单位，除以 3,000,000 即每步毫秒。按形状求和的独占时间与 [profile.csv](profile.csv) 的 `matmul_only_ms` 核对。
- `hf32_eligible` 记录采集文件中标记为 `HF32 Eligible = YES` 的任务数。此标记用于交叉检查分支配置，不能单独证明底层机器指令或者数值精度。
- 每个进程采样 300 次矩阵乘，分布在 57 种逻辑形状上。采样中某形状独占时间较长，可优先检查该处的数据依赖、分块和访存。实际端到端收益还需要用不采样的完整训练窗口测量。

## 首步更新量的差异

[updates.csv](updates.csv) 记录每一对同编号 B/A 中最影响更新量偏差的参数。两条分支的所有配对都定位到拟合网络的第 3 层权重 `atomic_model.fitting_net.nets._module_networks.0.layers.2.w`，形状为 384 × 384。

- `pair` 取 1 或 2，分别对应 B1/A1 或 B2/A2。`gradient_l2`、`update_l2` 为 23 个参数整组裁剪后梯度和实际参数改变量的相对 L2，并与 [comparisons.csv](comparisons.csv) 独立核对。
- `layer_gradient_l2`、`layer_update_l2` 只比较该层。`layer_share`、`fitting_share` 分别为这一层和整个拟合网络对全部参数更新误差平方和的贡献比例。两者相互包含。
- 后缀 `abs_max` 表示最大绝对差，`changed` 表示数值不等的元素数，`sign_flips` 表示两次对应值之积小于零的元素数。零变为非零不归入符号翻转。相对误差按差值的范数除以 A 的范数计算。统计在 CPU 上转为双精度后完成。

从两个已完成的独立训练目录重新分析时，使用当前实现作为第一个参数，参照作为第二个参数。该命令需要 PyTorch 和两次运行的首步张量文件。

```bash
python3 -B benchmarks/update_analysis.py "$DPA4_OUTPUT_ROOT/replicate-02" "$DPA4_OUTPUT_ROOT/replicate-01"
```

## 保持梯度不变的优化器复测

[optimizer_replay.csv](optimizer_replay.csv) 是正式复测结束后独立进行的单步诊断。使用 B 分支的优化器，逐次重放同一卡的 A1、B1、A2、B2 首步梯度。每个梯度单独启一个进程。文件中的 `version` 是梯度来源。这个实验与模型前后向图重放、正式 100 步计时均分开。

1. 固定初始参数、精度、首步学习率、模型结构和设备。使用 B 完成前向、求力、反传和裁剪。在调用优化器前记录新算出的梯度相对保存梯度的差异。
2. 只在这次运行的内存中，用保存的 23 个梯度张量替换裁剪后的梯度。写入后逐元素核对形状、类型和全部 2,188,865 个值。
3. 由 B 的优化器进行一次参数更新。对每个张量取更新后的值减初始值，分别与梯度来源和另一版本同编号的更新量比较。比较完成即退出，不产生性能样本。该诊断使用额外的运行期检查，未改动训练提交。

`original_gradient`、`injected` 分别对应替换前、替换后与保存梯度的差异。`update` 为本次更新量与同来源更新量的差异，`other_update` 为与另一实现同编号的差异。后缀 `l2`、`abs_max`、`changed` 依次为相对 L2、最大绝对差与不相等的元素个数。比较方向会改变相对 L2 的分母。当来源为 B 时，`other_update_l2` 应与 [comparisons.csv](comparisons.csv) 对应的 B/A 记录相同。

该试验需要原始的训练张量、历史对照及相应的实卡诊断环境。仓库中的离线复核只验证汇总数据之间的一致性，不能重建这些张量。
