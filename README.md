# MTLCO 多时间尺度隐向量协同架构

MTLCO（Multi-Timescale Latent Coordination Architecture，原 DBA V2.2）的本机实验、参考运行记录与 Word 报告。DMST 按需发布目标，RWKV 跟踪持续变化的状态，共享感知—动作 Transformer 按本地周期读取条件并输出参考动作。Notebook 维护可审计的长期规则。模型间用隐向量承载语义，各控制层只采纳相邻上层的指令。

- [下载 MTLCO Word 报告 v7](docs/MTLCO_多时间尺度隐向量协同架构与实验报告_v7.docx?raw=true) · [第 8.5 节异步闭环实验与复算](experiments/mtlco-minimal-loop)
- [历史报告 v6](docs/MTLCO_多时间尺度隐向量协同架构与实验报告_v6.docx?raw=true)
- [19 项实验与变体的 SHA-256 清单](experiment-manifest.json) · [实验目录](experiments/dba-v22-local)
- [逐轨迹评分与缓存探针复算](experiments/dba-v22-local/audit_results.py) · [复算记录](experiments/dba-v22-local/audit_results.json)
- [历史报告 v5](docs/DBA_V2.2_隐向量通信架构与本机实验整合报告_v5.docx?raw=true)

## 主要结果

- **异步闭环实测**　双门仿真中，规则请求到正确执行的中位数为 246.9 ms，可见门重开后为 61.5 ms。补充实验中，遮挡解除前需要改向的 11 次均成功，使用新画面纠错的中位数为 46.9 ms，同时要求 RWKV 处理过新画面时为 140.8 ms。14,217 个执行间隔相对 10 ms 的绝对偏差 P95 为 0.437 ms。[实验说明与原始轨迹](experiments/mtlco-minimal-loop) · [标准库复算](experiments/mtlco-minimal-loop/rescore.py)
- 双门状态在遮挡中稳定时，保留 RWKV 状态与每步重置的动作准确率为 **100.0% / 87.2%**。遮挡中切换目标的仿真响应 P90 为 **105 / 235 ms**。永久遮挡且隐藏门关闭时，两组为 **54.07% / 83.82%**。两类轨迹的评分条件见报告第 8 章。[整链对照](experiments/dba-v22-local/rwkv_chain_ablation_results.json) · [永久遮挡](experiments/dba-v22-local/rwkv_hidden_flip_neverhidden_results.json)
- 给动作头加入门态变化训练后，混合测试的两组达到 **100% / 100%**。测试始终恰有一扇门关闭，可从可见门状态推断隐藏侧。反馈纠错仍需独立干预。[设置与结果](experiments/dba-v22-local/rwkv_feedback_attribution_g0.24_inj128mixed_testmixed.json)
- 在视觉专项中，主模型单图传 2 个 48 维 FP16 向量（192 B）时，红蓝两色都定位正确的比例为 **96.74%**。传 1 个（96 B）时为 **78.52%**，去 CoordConv 的单向量消融达到 **98.87%**。[向量数扫描](experiments/dba-v22-local/vision_spatial_results.json) · [单向量消融](experiments/dba-v22-local/vision_spatial_ablation_no_coord_k1.json)
- 网格双向接口保持每方向 8 B 语义载荷。完整训练配方在 +6 干扰的本地与上层测试均为 **384/384**（每个种子）。+12 在两批双向实验中的本地准确率为 **83.77%** 和 **83.51%**。[训练配方消融](experiments/dba-v22-local/grid_noise_ablation_results.json) · [五种通信模式](experiments/dba-v22-local/grid_noise_results.json)

## 安装与核验

先克隆仓库。校验归档仅需 Python 3.11 和标准库。

```bash
git clone https://github.com/TNong611/mtlco-reproducible-experiments.git
cd mtlco-reproducible-experiments
python reproduce.py verify
python experiments/mtlco-minimal-loop/rescore.py
```

GPU 复现入口使用 Python 3.11、PyTorch 2.11.0+cu128、NumPy 2.4.6 和 rwkv 0.8.32 核验。新视觉和网格历史记录使用 Python 3.14.3、NumPy 2.4.3 和同版 PyTorch。RWKV 实验需支持 BF16 的 NVIDIA GPU。本机 GPU 为 8 GB 显存的 RTX 5060 Laptop GPU。Notebook 实验使用 Node.js 22 或更高版本，在 Node.js 24.14.0 上核验。

```bash
python -m venv .venv
# 以下命令使用虚拟环境的 Python
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Windows 虚拟环境解释器在 `.venv\Scripts\python.exe`，Linux 在 `.venv/bin/python`。跑 CPU 与复算组时可用 `torch==2.11.0+cpu` 和索引 `https://download.pytorch.org/whl/cpu`。Notebook 只需 Python 标准库和 Node.js，依赖随仓库发布的 [MIT 版 CLI 0.4.0 快照](vendor/dsh-memory-dba)。

### 检查点与运行组

从 [BlinkDL 的 RWKV-7 World](https://huggingface.co/BlinkDL/rwkv-7-world/blob/0629eb5928f9e929b27d1e95dd57d124d249ce6b/RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth) 获取官方检查点，放入 `models/` 或以 `--model` 指定文件。冻结编码器以 BF16 运行，加载前核验检查点字节数与 SHA-256。

- 文件名 `RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth`
- 大小 3,055,062,345 字节
- SHA-256 `23e13ff62ac6f80b28910ffc230324939e80ddb00b98f892a5951c0da071e700`

| 分组 | 入口 | 实验 |
| --- | --- | --- |
| 固定槽 | `python reproduce.py fixed-slots` | 实时槽替换、连续预测、KV 重放 |
| 视觉基础 | `python reproduce.py vision` | CNN → Transformer 基线、分辨率、4/8/32 向量、4→1、按色定位 |
| 视觉空间 | `python reproduce.py vision-spatial` | K=20/8/4/2/1，六个编码或接收端消融，各三种子 |
| Notebook | `python reproduce.py notebook` | 合成规则审核、跨进程检索、修订追溯 |
| RWKV 状态 | `python reproduce.py rwkv-state --model <权重路径>` | 双向选路，以及状态与规则联用 |
| 网格干扰 | `python reproduce.py grid-noise --model <权重路径>` | +6/+12，五种通信模式和五种训练配方 |
| RWKV 整链 | `python reproduce.py rwkv-chain --model <权重路径>` | 原版稳定遮挡与切换目标对照。可用 `rwkv-smoke` 作小规模检查 |
| RWKV 隐藏门关闭 | `python reproduce.py rwkv-hidden-flip --model <权重路径>` | 随机恢复可见与永久遮挡，保留状态对每步重置 |
| RWKV 训练覆盖 | `python reproduce.py rwkv-feedback --model <权重路径>` | 增益单独提高、隐藏门关闭训练、混合训练与混合测试 |
| CPU | `python reproduce.py cpu` | 虚拟时序、控制执行、训练梯度、历史 KV、旧缓存线性探针 |
| 复算 | `python reproduce.py audit` | CPU 复算新增结果的汇总、逐轨迹评分和网格缓存线性探针 |
| 全量 | `python reproduce.py all --model <权重路径>` | 按依赖顺序运行 19 项实验及受控变体 |

每次运行写入新建的 `runs/` 子目录。可用 `--out` 指定一个尚未创建的目录。视觉脚本自动获取并校验 UCI 数据。全量运行先生成 Notebook 规则和原双门状态缓存。网格干扰组使用随包发布的当前缓存，按历史与检查点摘要核验。直接运行网格脚本时可移走当前缓存，用同一模型重新提取状态。视觉空间主表的原版由三次 K=20 和一次低 K 作业合并。[合并工具](experiments/dba-v22-local/merge_spatial_results.py)

## 阅读归档和复算结果

原有 15 项实验及 v5 报告可在本仓库查阅。新增归档有 18 份 JSON，其中四份 `_v1` / `_v2_long` 网格 JSON 及对应缓存记录早期历史生成协议。`grid_noise_results_v2_long.json` 的历史摘要和 +12 token 中位数对应旧协议。当前复现入口重新生成现行协议的结果。

`experiment-manifest.json` 区分公开文件摘要与本机原件摘要。公开网格缓存保留原张量，缓存身份使用检查点内容摘要和历史摘要。网格 JSON 中的本机模型路径改为权重文件名。两份隐藏门关闭记录及两份早期反馈记录保留了历史脚本摘要。旧 `window_counts` 中恢复可见的桶包含遮挡前帧，且旧脚本仅累计首个种子。反馈归档原窗也包括部分轨迹的遮挡前帧。公开入口按各轨迹的实际遮挡区间累计所有种子，报告采用复算后的分窗数字。[CPU 复算](experiments/dba-v22-local/audit_results.json)

版本核验覆盖视觉主表与消融、网格汇总与缓存探针，以及五份 RWKV 逐轨迹记录。视觉空间、隐藏门关闭和反馈训练入口完成了缩小规模的 GPU 运行。归档的 GPU 准确率以各自训练配置为准，实际耗时随设备与运行负载变化。整链的 50 / 10 ms 参数与目标切换时延来自仿真时钟。

五模式与训练配方两批网格实验按 30 轮、三个种子复跑。完整配方在 +6 条件下仍为 384/384。+12 的本地结果分别为 83.51% 和 83.51%。[五模式复跑](experiments/dba-v22-local/grid_noise_replay_results.json) · [训练配方复跑](experiments/dba-v22-local/grid_noise_ablation_replay_results.json)

## 许可与来源

- 项目自有代码、合成实验记录和报告采用 [MIT 许可](LICENSE)。
- Notebook CLI 快照使用其 [原 MIT 许可](vendor/dsh-memory-dba/LICENSE)。[上游项目](https://github.com/TNong611/dsh-memory-dba)
- 手写数字实验使用 Ethem Alpaydin 和 Cenk Kaynak 的 Optical Recognition of Handwritten Digits 数据集（1998，UCI Machine Learning Repository）。数据及归档中的测试标签按 CC BY 4.0 授权。[数据集](https://doi.org/10.24432/C50P49) · [许可](https://creativecommons.org/licenses/by/4.0/)
- RWKV 权重由 BlinkDL 提供，按模型仓库的 Apache-2.0 许可使用。[模型仓库](https://huggingface.co/BlinkDL/rwkv-7-world)
