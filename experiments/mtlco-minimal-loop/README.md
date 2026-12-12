# MTLCO 最小异步闭环

双门仿真使用本机单调时钟。合成相机与 CNN 每 50 ms 更新，DMST 每 150 ms 检查请求，收到匹配版本的 Notebook 规则后发布目标。冻结的 RWKV-7 1.5B 每 80 ms 更新条件。共享感知—动作 Transformer 每 35 ms 读取当前图像向量、条件与执行反馈。执行器每 10 ms 解码最新参考，超过 250 ms 则等待。Notebook 使用临时目录和仓库内的 Node.js 实现。DMST 仅用四个实时槽和一个历史目标，训练目标由规则和偏好决定。

## 从仓库根目录复算

仅需 Python 3.11 标准库。默认先用 SHA256SUMS 校验两份原始记录和四个脚本，再从 events 和 trace.applied 重算，按轮剔除 1.5 秒预热，跨轮不拼接间隔。n 为窗口内成功数，denominator 为该项分母，分位数按成功样本线性插值。

~~~bash
python experiments/mtlco-minimal-loop/rescore.py
~~~

| 事件至首次符合条件的动作 | 成功 | 中位数 / ms | P95 / ms |
|---|---:|---:|---:|
| 规则请求，要求执行新目标版本 | 24/24 | 246.9 | 351.9 |
| 可见开门，要求新图像 | 24/24 | 61.5 | 80.3 |
| 可见开门，同时要求 RWKV 处理新图像 | 24/24 | 162.0 | 212.0 |
| 遮挡解除后纠错，要求新图像 | 11/11 | 46.9 | 73.5 |
| 遮挡解除后纠错，同时要求 RWKV 处理新图像 | 11/11 | 140.8 | 190.6 |

主实验 close 在遮挡中关门，24 次中 22 次在重新可见前方向已正确。补充实验 reopen 先让相机看到关门，再在遮挡中开门，分散揭露时刻。12 次中只统计揭露前最后一次动作错误的 11 次。规则窗口 950 ms，视觉窗口 800 ms。两种视觉口径对同一轨迹评分，未改变控制策略。三轮共 14,217 个执行间隔，中位数 10.016 ms，相对 10 ms 的绝对偏差 P95 为 0.437 ms，最大 1.576 ms。实际执行时刻与调度线程启动时刻分别记录。

## 重跑

按[根目录说明](../../README.md)安装依赖并将指定权重放在 models 下。需支持 BF16 的 NVIDIA GPU 和 Node.js。输出路径须为新文件。两条命令各自训练小模型，种子 101，单试次 3.95 秒。复跑时操作系统调度、相机相位和负载会影响延迟及需要纠错的样本数。

~~~bash
python experiments/mtlco-minimal-loop/run_minimal_loop.py --model models/RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth --trials 12 --runs 2 --output runs/close.json
python experiments/mtlco-minimal-loop/run_minimal_loop.py --model models/RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth --trials 12 --runs 1 --occluded-change reopen --output runs/reopen.json
python experiments/mtlco-minimal-loop/rescore.py runs/close.json runs/reopen.json
~~~

原始 JSON 保留采集时源码摘要。主实验完成后增加 reopen 选项，发布时调整了入口与 planner 的依赖路径，发布文件摘要单列于 SHA256SUMS。此实验独立于原 19 项清单。所测为离散仿真动作，未包含硬件传感、电机响应或物理轨迹跟踪。
