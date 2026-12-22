# 运行环境与输入准备

本项目复现单卡 DPA4C 训练实验。使用经过验证的 Ascend 容器，并将数据目录、运行时源码以只读方式挂载进容器。缓存和输出需要可写空间。仓库不含训练数据、权重、外部框架快照或驱动安装包。

## 已验证的环境

| 组件 | 实验环境 |
| --- | --- |
| NPU | Ascend910_9382，64 GiB，进程内设备编号 0 |
| CANN | 9.0.0 |
| Python | CPython 3.11.15 |
| PyTorch | 2.10.0+cpu，配套 torch_npu 2.10.0 |
| 编译栈 | Triton Ascend 3.5.1、与当前 CANN/PyTorch 匹配的 TorchAir |
| DeePMD | 基于 deepmd-kit 3.1.3 的项目源码，含 DPA4C 和 HybridMuon |
| FlagGems | 带 Ascend 扩展的项目快照，含 `_ascend` 后端 |

优先使用已配置的项目镜像。基础镜像需提供匹配的驱动接口、CANN、PyTorch、torch_npu、TorchAir、Triton Ascend、编译器以及框架依赖。[`requirements.txt`](../requirements.txt) 仅列出上层 Python 包。在新环境中可用 `python3 -m pip install -r requirements.txt` 补齐这些包。实际使用的两个源码树以 [runtime.json](../configs/runtime.json) 记录的文件数量与摘要为准，不能仅凭相同的软件包版本确认兼容性。

## 目录与环境变量

下面使用容器内示例路径。外部依赖请从项目维护者处取得对应版本，使用受信任的检查点和运行结果。执行训练前由调度系统为一个进程分配一张卡，容器内仅暴露该卡。不要对正在运行的任务切换分支或覆盖目录。

```bash
export DPA4_PYTHON=python3
export DPA4_CANN_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh
export DPA4_DEEPMD_ROOT=/opt/dpa4/deepmd-runtime
export DPA4_FLAGGEMS_ROOT=/opt/dpa4/FlagGems
export DPA4_DATA_ROOT=/mnt/dpa4/inputs
export DPA4_OUTPUT_ROOT=/mnt/scratch/dpa4/runs
export DPA4_CACHE_ROOT=/mnt/scratch/dpa4/cache
```

- `DPA4_DEEPMD_ROOT` 下应直接存在 `deepmd/`。
- `DPA4_FLAGGEMS_ROOT` 下应存在 `src/flag_gems/`。还会逐项校验 [flaggems.json](../configs/flaggems.json) 中的关键文件。
- `DPA4_DATA_ROOT` 按下列相对路径提供九个文件，允许使用指向已挂载数据的符号链接。每个文件的 SHA-256 见 [inputs.json](../configs/inputs.json)。
- `DPA4_OUTPUT_ROOT` 和 `DPA4_CACHE_ROOT` 默认为仓库下的 `runs/`、`.cache/`。并行任务使用不同运行名，建议分离编译缓存。

```text
inputs/
├── cpu-batch.pt
├── init.pt
└── reference/
    ├── batch-input-rank0.pt
    ├── gradients-step001-global.pt
    ├── initial-reference.npz
    ├── input.json
    ├── logical-flops-native-cpu.json
    ├── lr-rank0.json
    └── worker-rank0.json
```

## 预检

在仓库根目录执行下列命令。第一条仅运行可移植测试，设备测试会显示跳过。其余命令依赖上述路径和镜像。

```bash
bash scripts/test.sh
bash scripts/setup.sh
bash scripts/setup.sh --device
bash scripts/test.sh --device
```

`setup.sh` 调用只读预检，检查 Python、输入摘要、初始参数标识、学习率长度、计算量、外部源码与脚本语法。`--device` 还会初始化逻辑设备 0，验证设备数量并打印版本。首次运行会编译内核，耗时明显长于缓存命中后的执行。请保留断言，勿使用 `python -O`。

## 常见问题

| 现象 | 处理 |
| --- | --- |
| 设备初始化失败，或只能看到 0 张卡 | 确认调度分配、设备挂载、驱动与容器权限。监控列表为空也可能有独占上下文。 |
| 源码或输入摘要不匹配 | 先核实路径和快照，保留原始清单。只要输入、形状或框架发生变化，都应重建参考并重做数值验证。 |
| 首次编译或采样较慢 | 为缓存、采样数据和检查点预留空间，检查 CPU 绑定和后端编译日志。 |
| 同名运行已存在 | 为新实验选择另一运行名，保留旧结果以便配对。 |
| 单独运行验证时没有可见卡 | CPU 验证仍需能导入项目运行时和 Ascend 包。以脚本退出状态及完整报告为准，检查异常堆栈。 |
