# 复现与验收

实验按单卡完整训练计时。每个进程从同一初始权重独立启动。固定批次供数值回归与性能比较使用，不能据此评估泛化能力或长程收敛。

## 启动与复核

按[环境说明](installation.md)准备外部文件并导出路径。在仓库根目录执行以下命令。运行名只能包含字母、数字、点、下划线和连字符，以字母或数字开头，最多 80 个字符。

```bash
bash scripts/setup.sh --device
bash scripts/test.sh --device
bash scripts/benchmark.sh replicate-01
python3 scripts/summarize.py "$DPA4_OUTPUT_ROOT/replicate-01"
```

`benchmark.sh` 串行完成训练、同权重 CPU 验证和覆盖率核算。单独训练和配对验证可按以下方式执行。保留两次独立运行各自的输出目录。

```bash
bash scripts/train.sh replicate-02
bash scripts/validate.sh replicate-02 replicate-01
python3 scripts/summarize.py --paired "$DPA4_OUTPUT_ROOT/replicate-02"
```

以上第二次是重复性检查。验证优化幅度时，替换成同精度的独立基线作为第二个参数。对照目录须保留原始运行元数据、首步状态、完整步序列和终态。若使用多个报告，将路径依次传给 `summarize.py`。此命令读取已通过验证的本地报告，不能替代原始文件校验。建议显式设置输出路径，避免在多分支间混用同名结果。

- [train.sh](../scripts/train.sh) 生成一次完整结果，包含预热阶段的采样。
- [profile.sh](../scripts/profile.sh) 接收一个运行名，使用已有采样重新统计算子。图重放前后的对比由完整验证执行。
- [validate.sh](../scripts/validate.sh) 会重新计算 CPU 对照、检查运行时文件摘要和数值。需要在生成候选结果的代码版本上运行。以本次进程退出状态和新生成的报告共同判断。
- [summarize.py](../scripts/summarize.py) 用各次完整窗口的中位步时计算 MFU，另列步时范围与最差精度。各轮按相同权重计入。

## 固定负载与时间窗口

| 项目 | 设置 |
| --- | --- |
| 输入 | 32 个不同帧各出现 152 次，共 4,864 帧，每帧 16 个原子 |
| 规模 | 77,824 个原子，1,108,992 条有效边，另有两条用于边界保护的填充记录 |
| 训练 | 种子 42，学习率读取外部参考文件，梯度裁剪上限 5，HybridMuon，EMA 衰减 0.999 |
| 参数与几何 | 参数存储为 FP32，卷积 HF32 关闭，矩阵模式由当前分支锁定。CPU 保留 FP64 能量偏置和损失计算 |
| 正式窗口 | 50 步预热，随后连续 100 步计时，150 步都更新参数和 EMA |
| 输入和状态 | 每步准备输入和邻居，读取当前参数与梯度。预取不跨入第一个计时步。单卡进程不包括跨卡通信 |

以总窗口秒数除以 100 得到平均步时。窗口包含输入处理、建邻、能量和力、损失、反向及高阶导数、裁剪、优化器更新、EMA、主机与设备传输和同步。首次编译、预热、额外参考计算、采样导出和最终验证在正式窗口外。

每步逻辑计算量固定为 **4,858,283,032,336 FLOP**，取自 CPU 原生模型的算子清单，乘加按 2 FLOP 计。分子包含模型求力和训练反传，不给优化器、EMA、裁剪或重复计算额外加分。见 [benchmark.json](../configs/benchmark.json) 及 [contract.py](../src/common/contract.py)。

```text
step_ms = window_seconds × 1000 / 100
logical_TFLOPS = 4.858283032336 × 1000 / step_ms
MFU (%) = 100 × logical_TFLOPS / peak_TFLOPS
```

FP32 的分母沿用项目的标称值 88.4736 TFLOPS。HF32 沿用同机 GEMM 校准最佳值 158.37064143186365 TFLOPS，4096 阶方阵约 0.867831 毫秒。两类 MFU 的分母不同。比较不同精度的绝对速度时请用步时和帧吞吐。

## 采样和执行核对

- 第 7–9 步启用调用记录和算子审计。第 15 步后停用。第 23–25 步使用无调用记录的设备采样，第 37–39 步采集图重放。三段均使用 Level1 和 CPU、NPU 活动。检查设备任务表、时间线和数据库。
- 从第 29 步开始使用模型前向和反向图，包含捕获后的首次执行在内各 122 次。后续 121 次将 7 份输入和 2 份反向种子写入图内缓冲，共 847 和 242 次拷贝。第 44 步在提交本次更新前，用相同权重、输入、种子另跑一次即时执行，比较 4 个模型输出、1 个输入导数和 23 个参数梯度。共 5,875,783 个元素，每项要求相对 L2 小于 1e-5 或最大绝对差小于 1e-8。
- [evidence.py](../src/common/evidence.py) 还检查新邻居、预取、损失与梯度、Gram 和方阵变换的执行次数及参考元素数。设备采样只覆盖部分步骤，运行时任务数和主机 API 计数不可直接互换。

## 输出

| 文件 | 用途 |
| --- | --- |
| `result.json`、`steps.json`、`mfu.json` | 计时窗口、150 步学习率与损失、逻辑吞吐 |
| `timing-controls.json`、`execution-files.json` | 计时开关以及代码和配置摘要 |
| `core-replay.json`、`reports/device-tasks.json` | 活跃导数、输入更新次数、采样到的设备任务 |
| `reports/audit.json`、`reports/gradient.json` | 逐算子调用与命中、逐层首步梯度偏差 |
| `trained-cpu-validation.json` | 末步同权重误差和全批标签误差 |
| `reports/summary.json` | 分项结论、配对结果和总验收状态 |
| `final-state.pt` | 训练终态，包含模型、优化器和 EMA |

源码提交只包含聚合结果。原始采样、模型、状态和标签留在实验环境中。请只加载受信任的本地检查点。
