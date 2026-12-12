# DBA V2.2 本机可复现实验

DBA V2.2 的 15 项实验、原始运行记录和 Word 报告。实验覆盖 DMST 固定槽、RWKV 持续状态、Notebook 规则检索、视觉隐向量通信、异步控制和训练梯度。

This archive contains the Python experiments, reference runs, and the Word report for DBA V2.2. The recurrent-state comparison uses a frozen RWKV-7 checkpoint with paired synthetic control trajectories.

- [下载 Word 报告 v5](docs/DBA_V2.2_隐向量通信架构与本机实验整合报告_v5.docx?raw=true)
- [RWKV 整链对照脚本](experiments/dba-v22-local/rwkv_chain_ablation.py) · [逐轨迹结果](experiments/dba-v22-local/rwkv_chain_ablation_results.json)
- [15 项实验的 SHA-256 清单](experiment-manifest.json)

在留出双门轨迹上，保留 RWKV 状态的局部遮挡动作准确率为 **100.0%**，每步重置为 **87.2%**。遮挡时切换目标，两组的仿真响应中位数为 **81 / 86 ms**，P90 为 **105 / 235 ms**。遮挡前门态可观测，遮挡期间门态保持稳定。原始记录中，模型单步计算 P95 在这台 RTX 5060 Laptop GPU 上约为 45 ms。

## 安装与复现

先克隆仓库。校验归档可直接使用 Python 3.11，无需安装第三方库。

```bash
git clone https://github.com/TNong611/dba-reproducible-experiments.git
cd dba-reproducible-experiments
python reproduce.py verify
```

GPU 实验使用 Python 3.11、PyTorch 2.11.0+cu128、NumPy 2.4.6 和 rwkv 0.8.32。RWKV 相关实验需要支持 BF16 的 NVIDIA GPU。原实验在 8 GB 显存的 RTX 5060 Laptop GPU 上完成。Notebook 实验使用 Node.js 22 或更高版本，已在 Node.js 24.14.0 上验证。

在虚拟环境内安装依赖。Windows 可以直接使用 `.venv\Scripts\python.exe`，Linux 可以使用 `.venv/bin/python`。

```bash
python -m venv .venv
# 以下命令使用虚拟环境的 Python
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

只跑 CPU 组时，可在支持的平台安装 `torch==2.11.0+cpu`，索引使用 `https://download.pytorch.org/whl/cpu`。Notebook 组只用到 Python 标准库和 Node.js。

### RWKV 整链对照

从 [BlinkDL 的 RWKV-7 World](https://huggingface.co/BlinkDL/rwkv-7-world/blob/0629eb5928f9e929b27d1e95dd57d124d249ce6b/RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth) 获取官方检查点，放入 `models/`，或用 `--model` 指定现有文件。加载时校验文件大小和 SHA-256。

- 文件名 `RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth`
- 大小 3,055,062,345 字节
- SHA-256 `23e13ff62ac6f80b28910ffc230324939e80ddb00b98f892a5951c0da071e700`

```bash
python reproduce.py rwkv-chain --model models/RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth
```

完整入口使用三个种子，重新训练共享动作头，并在 384 条留出轨迹上执行保留和重置两种策略。可用 `python reproduce.py rwkv-smoke --model <权重路径>` 做小规模运行检查。每次输出写到新的 `runs/` 目录，可用 `--out` 指定一个尚未创建的目录。

### 其余实验

| 分组 | 复现命令 | 实验 |
| --- | --- | --- |
| 固定槽 | `python reproduce.py fixed-slots` | 实时感知槽与状态槽替换、连续预测、KV 重放 |
| 视觉 | `python reproduce.py vision` | CNN → Transformer 隐向量基线、分辨率扫描、4/8/32 向量、4→1、按色定位 |
| Notebook | `python reproduce.py notebook` | 合成规则审核、跨进程检索和修订追溯 |
| RWKV 状态 | `python reproduce.py rwkv-state --model <权重路径>` | 双向选路通信、当前状态与生效规则联用 |
| CPU | `python reproduce.py cpu` | 虚拟时序、控制执行、控制梯度、历史 KV、缓存线性探针 |
| 全量 | `python reproduce.py all --model <权重路径>` | 按依赖顺序运行全部 15 项 |

视觉组自动获取并校验 UCI 数据包，依次生成视觉基线、分辨率扫描、向量数量、级联与按色定位结果。全量入口先跑 Notebook，再生成 RWKV 网格状态缓存，供 CPU 探针使用。单独运行 CPU 组时，探针使用随仓库分发的合成网格状态缓存。单独运行 RWKV 状态组时，规则联用使用归档中的合成规则结果。

Notebook 规则实验使用仓库内的 [MIT 版 CLI 0.4.0 快照](vendor/dsh-memory-dba)，在临时隔离目录生成合成记录，无需安装 npm 依赖。

## 如何核对结果

发布版完整复跑了 RWKV 整链对照，遮挡准确率和仿真切换时延与归档逐项一致。复跑中的实际单步计算 P95 为 189.80 ms（保留）和 85.23 ms（重置），记录的是不同运行时段的计算耗时。五项 CPU 实验和 Notebook 实验也已复跑核对。

每项脚本与 `*_results.json` 位于 [实验目录](experiments/dba-v22-local)。Word 的表 12 链接了每对文件。新运行生成独立结果，归档 JSON 保存报告所用的运行。训练精度、GPU 耗时和临时进程信息随设备及环境变化。遮挡正确率和响应时延的计分分母见报告第 8 章及整链 JSON。

清单为公开文件提供 SHA-256。影响实验运行环境的四个脚本有可移植调整，清单同时保留其原脚本哈希。归档中的两处本机路径已替换为公开标识，与 Notebook 规则结果关联的哈希随之更新。合成网格缓存保留原张量，缓存键使用检查点哈希和大小。

## 许可与来源

- 本项目自有代码、合成实验记录和报告采用 [MIT 许可](LICENSE)。
- Notebook CLI 快照使用其 [原 MIT 许可](vendor/dsh-memory-dba/LICENSE)，上游项目为 [dsh-memory-dba](https://github.com/TNong611/dsh-memory-dba)。
- 手写数字实验使用 Ethem Alpaydin 和 Cenk Kaynak 的 [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) 数据集（1998 年，UCI Machine Learning Repository）。数据及归档中的测试标签按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权。
- RWKV 权重由 [BlinkDL 的模型仓库](https://huggingface.co/BlinkDL/rwkv-7-world) 提供，按模型仓库的 Apache-2.0 许可使用。

