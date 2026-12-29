# v0.23 的 EdgeShard 式 profiling：采集、规划和手动复验

这里的功能是：**先测各 PP stage 的实际执行成本，再用动态规划推荐每张卡的层数，
最后关闭采集、按推荐层数重新启动，检查模型是否正确运行。**
推荐方案是一个需要实机复验的候选，不是“运行规划器就已经证明更快”。
“EdgeShard 式”指采用按设备成本、通信和内存约束分配连续模型层的方法，
不表示逐项复刻原论文的完整系统。

本文对应干净官方 `v0.23.0` 基线上的 `ysy/hetero-pp-v023` 分支，
使用匹配的 vLLM-Ascend `0.23.0.post1`。旧 profiling 的 v0.13 历史记录保留原版本；
不能用它代替本分支新 CPU/Gloo 路径的采集结果。

## 1. 当前范围与启动前提

310P、半核 910B4、满核 910B4 的三机命令见[三机各一卡的 Gloo PP3](hetero_pp_start_zh.md#三机各一卡的-gloo-pp3)。

CPU/Gloo 入口支持两机各两卡的 PP4 和三机各一卡的 PP3，使用 TP=1、FP16、eager、同步调度。
每张卡对应一个 Ray actor，设备顺序由启动参数确定。代码准入允许
`LlamaForCausalLM` / `Qwen2ForCausalLM` 的普通 dense 文本模型；
本轮实际只验证 CodeLlama-7B-Instruct / Llama，没有 Qwen2 实机验收。
默认按给定卡数和顺序切分。可通过下方开关减少参与设备。PD、量化、LoRA 和图执行仍不在此入口范围内。
入口显式拒绝列举的自定义 tokenizer、HF、注意力和加载参数。
本轮只验证本文的基础配置集合；完整 EngineArgs JSON 留档不等于生成器会通用重放
所有 EngineArgs，也不能据此保证任意 additional_config、LoRA 等自定义组合可用。

本轮目标硬件是 hw/hw2 两个容器各两张 910B3，共四张不同的物理卡，
**两个容器位于同一物理宿主机**。这既不是 310P 验收，也不是跨物理机网络性能测试。
原 `shared-clock` 通信成本配对要求两端有已验证相同的单调时钟域；
两台独立物理机的时间戳不能直接相减，NTP 对时也不足以满足这个条件。
2026-11-12 新增 `--comm-timing ack`，允许不同单调时钟域，用发送端计时和
接收完成确认测交接成本，详见第 3.1 节。该新增模式的 CPU/Gloo 测试与既有
910B 实机证据分开；尚未把它标为跨物理机 NPU 性能验收通过。

先按[CPU/Gloo 手动启动指南](hetero_pp_cpu_gloo_zh.md)准备匹配环境、核对源码导入位置，
并分别启动 Ray head 与 worker。采集前不要同时运行 API 或另一套占卡任务。
下面假设在 hw 上已有：

```bash
export REPO=/path/to/vllm-v023
export VENV=/path/to/matched/venv
export PY="$VENV/bin/python"
export MODEL=/same/path/to/CodeLlama-7b-Instruct/model
export PLAN=/path/to/layout_uniform.json
export RAY_ADDRESS=172.20.183.252:16379
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export VLLM_USE_V2_MODEL_RUNNER=0
```

`PLAN` 是原来的 topology JSON，本轮采集使用 32 层模型的 `8/8/8/8`：
节点 IP、SoC 和 stage 顺序都要正确。模型路径和源码应在双方一致可用。
`TRACE` 是本地结果目录，不要求共享存储。各 worker 先在本机相同容器路径写记录，
采集结束后 controller 通过已有 Ray/EngineCore RPC 收回缺失的 rank 原始文件与完成回执，
核对 SHA 后才发布完整 manifest。每 rank 导出上限 64 MiB，超限报错并保留原件。

## 可选的设备选择

在原有采样命令的每一端加上 `--profile --device-selection`，只写一次 `--profile`。
采样阶段仍使用全部设备。普通 `--profile` 保留原来的全卡分层。
选卡只优化 prefill latency，不能与 `--profile-ttft` 或 `--profile-closed-loop` 同用。

有完整采样目录时，直接在一端离线重算，不占用 NPU。

```bash
bash examples/online_serving/hetero_pp/start_hetero_pp_docker.sh --replan-devices "$TRACE"
```

打开输出目录的 `device_selection.json`。其中 `fixed_partitions` 是全卡对照，
`device_order` 是原采样中的 rank，`partitions` 是对应层数。
`selected_stages` 给出原主机和限核比例，`unused_profile_ranks` 列出未选卡。
rank 是原流水线序号，实际卡号要从原来的 `--devices` 映射读取。

- 源设备固定为 rank 0。每个选中设备承担一段连续层，显存检查包含 KV 和首尾权重。
- 默认只有相邻卡的有向传输实测值，因此可提前结束。若实测 0 到 2 可直传，
  离线重算时可增加 `--link-ms 0,2,3.5`，其中 3.5 是示例毫秒数。
  支持多次指定，不允许覆盖已有边。没有直连测量的边不会参与搜索。
- `--return-ms 0,0.1,0.2,0.3` 可按原 rank 顺序提供各末卡到源卡的 token
  回传耗时，示例单位为毫秒。省略时不计此项。输出层迁移的时间用原末卡估计，
  没有单列输出头耗时时用末卡固定开销超过其他卡中位数的部分估计。
- 输出为规划结果。不会自动修改运行中的服务。实际 TTFT 需要重新部署并压测。

部署时移除 profiling 开关，保留原来的模型、预算、KV 参数和网络设置，
按推荐替换设备、层数和算力参数。下表中的物理卡号为示例。

| 方案 | 两端共同参数 | 本机设备 |
| --- | --- | --- |
| 双机 Gloo 2＋1 | `--pp-size 3 --two-plus-one --transport gloo --layers 17,17,14 --npu-core-fractions 1,1,1/3` | head 用 `--devices 0,1`，peer 用 `--devices 0` |
| 910B 单卡 | `--pp-size 1 --layers 28 --npu-core-fractions 1/7` | 仅在源主机用 `--devices 0`，省略 peer |

2＋1 要提供 head 和 peer 地址，不传 middle。两端默认都是 910B。
原生多机 HCCL 的每机卡数仍须相等。单卡沿用原生 worker 初始化，无跨卡传输。

## 2. 先采集：只收真实测量，不立即选层数

为每次采集选择一个**全新或空**目录。入口发现非空目录会拒绝，
不会删除旧 raw、拼接上次测量或覆盖成功回执。

```bash
export TRACE=/shared/path/edgeshard_profile_run001
test ! -e "$TRACE"

"$PY" -m vllm.entrypoints.cli.main pp-profile "$MODEL" \
  --hetero-plan "$PLAN" --trace-dir "$TRACE" --collect-only \
  --compute-model layer-measured --comm-timing ack \
  --input-len 64 --output-len 1 --num-prompts 4 \
  --num-iters-warmup 8 --num-iters 16 --seed 7 \
  --dtype float16 --enforce-eager --no-async-scheduling \
  --max-model-len 512 --max-num-batched-tokens 256 --max-num-seqs 4 \
  --block-size 128 --num-gpu-blocks-override 64 \
  --gpu-memory-utilization 0.5 \
  --enable-chunked-prefill --no-enable-prefix-caching
```

这就是 `vllm pp-profile` 的显式 Python 入口，确保使用 `$PY` 所在的匹配环境。
它选用真正的 `HeteroPPExecutor` 类；不要改成普通 Ray executor 或旧 HCCL worker。
上面使用新 ACK 口径，适用于同机或跨物理机的三条链路。要复用原共享时钟口径，
显式换成 `--comm-timing shared-clock`；不传参数时，实时采集仍默认 `shared-clock`。

每次 `generate()` 输入四条合成 token prompt。八轮预热共 32 条，十六轮正式
采集共 64 条，总计 96 条不同的 prompt。DP 只使用正式采集的纯 prefill step。
每请求只输出首个 token（`max_tokens=1`、`ignore_eos=True`、greedy），
到首 token 即结束，不做后续 decode。统计和切分推荐均只使用纯 prefill 样本，
不混入 decode 或 mixed step；这不是完整 GSM8K 题目或模型质量评测。
`--num-prompts 4` 是采集负载的批量参数，不是原研究实验每点 128 请求的那套协议。

采集参数由 head 显式传给 Ray actors；不能只指望已启动的 Ray daemon
自动继承 head 后来设置的环境变量。warmup 切换、flush 和内存读取前，
执行器会等已提交的 RPC 收尾，避免 `generate()` 返回后还有 bookkeeping 工作在途。

`--collect-only` 结束后，应有以下证据：

| 文件 | 作用 |
| --- | --- |
| `pp_stage_pp0_tp0.jsonl` 至 `pp_stage_pp3_tp0.jsonl` | 四个 rank 的逐 step 原始测量，含 warmup 标记 |
| `flush_receipts.json` | 四个 worker 的完成、计数、待处理量、错误与 raw SHA 回执 |
| `memory_observations.json` | 真实 storage、KV geometry、allocator 及设备内存观察 |
| `pp_memory_profile.json` | 显式内存约束，例子采用 version 2 fixed-block policy |
| `memory_evidence.json` | 原始内存观察与推导假设，说明哪些是测量、哪些是外推 |
| `engine_args.json`、`engine_config.json`、`model_config.json` | 原输入参数、实际运行配置、实际 checkpoint 配置 |
| `profile_manifest.json` | 统一 session、源码、模型/config/topology、实际 runtime 和上述文件的 SHA 绑定 |

只看到 raw 文件还不够。controller 要收到四个完整 flush 回执、验证实际身份和
SHA、读取内存证据，并完成服务收尾后，才写 `profile_manifest.json` 的完整回执。
发生错误时保留原目录诊断，不能把失败目录清空后当同一轮重试成功。

当前采集不再给 `logits_processor`（输出 head）安装独立计时 hook。
`lm_head_ms` 为 `null`，`lm_head_timing=included_in_stage_residual`；
它不是零耗时，仍包含在 `execute + sample` 的 stage 总耗时以及未拆分开销中。
规划器将末 stage 的这笔开销保留在 `t_fixed_ms`，并标记
`head_in_fixed_cost=true`，只调整 decoder 层数，不把该设备改作中间 stage。
旧的独立 head 计时记录仍可单独分析，但不能与新口径混合拟合。
逐层、stage 总区间和通信的校验继续保留；取消 head 拆分并不证明设备计时故障已修复。

默认 `event` 模式使用同步采集路径：每个 execute/sample RPC 结束后，在记录 Event 的
同一线程同步目标 stream，立即读取总区间、各模块区间和起止偏移，再释放 Event。
后台队列只保留数值快照，最多 8 条待写记录，不调用 NPU Event API。
raw 和完成回执中的 `event_resolution=recording_thread_stream_synchronized`
用于区别旧后台读取版本。负值、非有限值或明显越界会在采集时直接拒绝并保存诊断。
如果底层 `elapsed_time()` 本身报错，日志会另打印 `PP Event read failed`，
包含 `pp_rank / step / kind / field`，并保留失败 Event 配对、已读取数值及原始异常。

### 2.0 310P 保守计时：host-sync

对于 310P 上负 Event 耗时或 `event timestamp invalid`，可显式选择 `host-sync`。
四个 stage 统一使用同一种计时模式，不自动回退、不混合新旧 trace。
每层及 embedding/final norm 的边界先 `torch.npu.synchronize(device)`，再读
CPU 单调时钟；整个 execute/sample 同样分别计时，不包含两次 RPC 间的空档。
profiler 不创建、不读取设备 Event。head 不单独打点，其工作仍计入末 stage 固定成本。

尚未启动容器/Ray：在两台宿主机使用原命令，追加以下两项，先 head 再 peer：

```bash
bash examples/online_serving/hetero_pp/start_hetero_pp_docker.sh \
  --head 53 --peer 54 --model /本机/模型目录 --layers 18,18,6,6 \
  --profile --profile-compute-timing host-sync
```

IP、模型路径、设备和内存参数沿用本机已跑通配置；这里的 `53/54` 是示例。
head 自动采集、回收 peer trace、打印表格和输出 DP。peer 不重复运行采集脚本。
普通部署、`--profile` 和 `--profile-ttft` 共用在线 API 的组批规则。
部署显式设置了 `--max-num-batched-tokens` 或 `--max-num-seqs` 时，采集命令也传相同的参数。
省略其中任一项时，采集器用本机模型、平台和普通服务的启动参数解析在线默认值。
日志中的 `在线服务组批配置` 显示两个值；head 会核对 profiling 引擎实际采用的值。
采集的上下文和显存比例仍默认 512 和 0.8。沿用固定 KV 策略时，默认块数取 64 与
`ceil(采集上下文 / block_size) × max_num_seqs` 的较大值；显式块数不足会报所需下限。
比较两种分层时，两轮正式服务的配置应一致。
Gloo 与 HCCL 的采集和普通服务均通过启动脚本关闭前缀缓存。

### 两机四张 910B，用 HCCL 对不同核心额度做 profile

两个宿主机都执行以下命令，按本机实际情况填写模型路径和空闲卡。
两边的 IP、端口、分层、核心额度和 profiling 容量参数保持一致。
入口在每台机器读取一次 checkpoint 文件计算 SHA，目录路径可以不同。
四个 worker 在加载权重前核对 checkpoint、分层、限核及实际运行配置。
参数不同会报出具体字段和 rank。

```bash
bash examples/online_serving/hetero_pp/start_hetero_pp_docker.sh \
  --head 53 --peer 55 --model /本机/模型目录 --devices 0,1 \
  --transport hccl --layers 12,12,12,12 \
  --npu-core-fractions 1,1,1/2,1/4 --profile
```

四个值依次对应 PP stage 0 到 3。用 `1,1,1,1` 跑全额对照，用
`1,1,1/2,1/4` 跑混合额度。910B worker 通过 CANN 限制 Cube Core 和
Vector Core，分数向下取整到整数核心。进程额度不改变显存容量。
Gloo 和 HCCL 的普通服务也接受相同参数。

head 运行采集、统计和 EdgeShard DP，peer 运行原生 `mp` headless
worker。head 和 peer 可各用本机日志目录，head 通过 worker RPC 收集
四个 rank 的记录。head 完成后，若 peer 容器仍在前台，按 Ctrl+C 结束本轮
headless worker。

结果在 head 日志下的 `profiles/edgeshard_*`。检查
`profile_manifest.json` 的 `transport=native_hccl`、四个 rank 的
`pp_tensor_backend=hccl`，以及 stage 2/3 的 `npu_core_limit` 读回值。
跨机交接耗时在 `stage_and_link_timing_summary.csv` 的
`stage1->2` 行。激活张量走 HCCL，交接计时也包含 CPU 元数据和 ACK。
推荐层数见 `recommended_hetero_plan.json`。将输出的回测参数加到两端启动命令，
各自填写本机的 `--model` 和 `--devices`。原分层对照只替换 `--layers`，
两轮使用相同核心额度、容量和组批设置。固定 KV block 数不足时，采集会在加载
权重前给出所需的最小 block 数。
此 HCCL 启动入口的采集和普通服务默认使用同步调度、V1 runner 和 chunked
prefill，并关闭前缀缓存。生成的回测参数保留同步调度、采集时的 checkpoint、
V1 runner、seed 和 chunked prefill 设置。

### 单机两卡或两机各一卡，用 HCCL 做 PP2 profile

用 `--pp-size 2` 选择两段 PP，每段一张 910B。以下示例沿用现有的 CANN 核心额度，
`1,1/2` 分别给 Stage 0 全额和 Stage 1 半额。它按进程限制 Cube/Vector Core，
显存容量保持原值。脚本使用当前映射的设备。

单机在宿主机执行一次。多网卡环境可用 `--head` 指定本机 IP，或用 `--interface`
指定网口。默认按模型层数均分，48 层模型从 `24,24` 起测。

```bash
bash examples/online_serving/hetero_pp/start_hetero_pp_docker.sh \
  --pp-size 2 --model /本机/模型目录 --devices 0,1 \
  --npu-core-fractions 1,1/2 --profile
```

双机在两台宿主机使用同样的拓扑和核心额度，每端各选一个本地卡号。先启动 head，
再启动 peer。下面的 IP、模型路径和设备号按实际环境填写。

```bash
# head
bash examples/online_serving/hetero_pp/start_hetero_pp_docker.sh \
  --pp-size 2 --head 192.168.23.28 --peer 192.168.23.29 \
  --model /head/模型目录 --devices 0 --npu-core-fractions 1,1/2 --profile

# peer
bash examples/online_serving/hetero_pp/start_hetero_pp_docker.sh \
  --pp-size 2 --head 192.168.23.28 --peer 192.168.23.29 \
  --model /peer/模型目录 --devices 1 --npu-core-fractions 1,1/2 --profile
```

两种模式都由 head 自动完成 32 条预热、64 条正式 prefill、统计和 DP。
每条请求生成 1 个 token。看 head 的 `profiles/edgeshard_*` 目录：

- `stage_and_link_timing_summary.csv` 有两个 stage 的计算和 `stage0->1` 的交接耗时。
- `recommended_hetero_plan.json` 的两个 `stages[].layers` 是推荐层数。
- `profile_manifest.json` 记录两个 rank 的实际层区间、HCCL 后端和核心额度。

启动正式服务时去掉 `--profile`，把 head 输出的回测参数加到命令里，
保留各自的 `--model`、`--devices` 和网络参数。回测参数包含推荐的 `--layers A,B`、
checkpoint SHA、组批和 KV 容量。做均分对照时只换回原层数。双机的 API 由 head
启动，peer 只运行模型 worker。

已有容器且 Ray 已连好、推理服务已退出：只在 head 容器中运行：

```bash
export MODEL=/workspace/model
export PLAN=/本机/当前已跑通的PP4配置.json
export RAY_ADDRESS=141.147.135.53:16379
export TRACE_ROOT="$HOME/edgeshard_profiles"
export PY=/已有匹配环境/bin/python
PROFILE_COMPUTE_TIMING=host-sync \
  bash examples/online_serving/hetero_pp/profile_edgeshard.sh
```

单独使用 Python CLI 时，传 `pp-profile ... --compute-timing host-sync`。
默认仍是 `event`；新 trace、四 rank 回执和 `profile_manifest.json` 均有
`compute_timing=host-sync`、`timing_source=synchronized_host_perf_counter`。
`execute_compute_ms/sample_compute_ms` 是新通用计算区间；host-sync 的
`execute_device_ms/sample_device_ms` 为 `null`，避免冒称设备 Event 计时。

本模式测的是包含主机提交与同步成本的同步 profile，逐层屏障会改变正常任务重叠。
它用于保守估计和生成候选；推荐分层的实际 TTFT 仍在关闭 profile 后测量。
默认每条只输出 1 token，只统计纯 prefill。每轮 4 条请求，预热 8 轮（32 条），
正式采集 16 轮（64 条）。
完成后检查四个 rank receipt 的 `complete=true/errors=[]/pending=0`，
以及总 manifest `complete=true/compute_timing=host-sync`；
统计和 DP 均会拒绝跨 rank 或跨轮混用 Event/host-sync 数据。
只需提供这一行就能确定失败的测量字段；这项错误信息补充不代表修复了底层时间戳问题。
错误原值不会用绝对值或大负值归零代替；守恒计算原先的 0.01 ms 浮点容差不变，
并额外保存 `raw_non_layer_compute_ms` / `raw_runner_overhead_ms`。

这是 profiling 专用模式，会改变提交重叠并增加主机开销；不是原生性能测量。
`execute_event_resolution_host_ms` / `sample_event_resolution_host_ms` 单列同步与
解析开销，不额外累加到设备计算或交接成本。推荐方案仍需关闭 trace 后实机复验。

如果离线规划提示 `layer-measured durations must be finite and nonnegative`，
不要重新跑模型。对已有本轮目录执行只读检查，打印异常字段的 rank、step 和原值：

```bash
bash examples/online_serving/hetero_pp/profile_edgeshard.sh --check-timing "$TRACE"
```

该检查仅使用 Python 标准库，不初始化 NPU、不要求完整 manifest、不修改任何记录。
最多显示前 20 个非法字段；`lm_head_ms=null` 属于正常未单独计时，不会被报为错误。

### 2.1 单文件脚本与通信速率统计

如果尚未启动容器和 Ray，优先按
[双端启动指南的自动 profiling 模式](hetero_pp_start_zh.md#自动-profiling不需要共享目录)
在两台宿主机运行 `start_hetero_pp_docker.sh --profile`。
该模式复用原环境探测和 Ray 连接，head 自动调用下方脚本；不需要先启动 API，
也无需手工填写 Python/plan 路径。它的显存默认值为原启动入口的 0.8。

也可使用 `examples/online_serving/hetero_pp/profile_edgeshard.sh`，在文件顶部
填写 `MODEL`、`PLAN`、`RAY_ADDRESS`、本地结果目录 `TRACE_ROOT`，并指定匹配服务
环境的 Python 路径 `PY`，只在 head 容器中执行：

```bash
bash examples/online_serving/hetero_pp/profile_edgeshard.sh
```

它采用上面的小规模采集配置，采集后打印计算/交接耗时表及三条相邻链路的有效
交接速率，再运行离线 latency 目标 DP。仅保留纯 prefill step，阶段由真实调度 token
计数判定；decode/mixed 不参与本表和切分推荐。排除预热，零 payload 只计排除数量，
不计入速率样本。汇总和逐交接记录分别保存到采集目录的
`communication_speed_summary.csv`、`communication_speed_samples.csv`。

耗时表 `stage_and_link_timing_summary.csv` 包含四个 stage 的 `compute` 行与
三条链路的 `handoff` 行，列出样本数、平均值、P50/P90/P95/P99，单位 ms，
另存总和、最小值和最大值。逐步计算保存在 `stage_compute_samples.csv`。
计算时长取 `compute_wall_ms`，这是 `execute_compute_ms + sample_compute_ms`
两个区间的和，不包含两个 RPC 之间的空档。Event 模式为设备区间，
host-sync 模式为同步主机区间，表和逐步 CSV 均标明 `compute_timing`；
旧 Event trace 兼容原 `execute_device_ms + sample_device_ms` 字段。
包含末 stage 的采样区间。缺少有效时长或区间不守恒会拒绝汇总，
不会把缺失值补成零。交接时长取配对核验后的 `send_ack_ms`，包含零 payload
交接；速率统计则排除零 payload。各阶段/链路的分位数不能直接相加得到请求延迟。

- `mean_gbps`：逐交接有效速率的算术平均。
- `aggregate_gbps`：总 payload 字节数乘 8，除以各交接耗时之和；不是整轮墙钟吞吐。
- P10/P50/P90/P95/P99：逐交接速率排序后按 `(n-1)×q` 线性插值。
  P10 表示慢侧，P90/P99 表示快侧；CSV 另存最小值、最大值、样本数、payload 范围。

所有速率单位为 Gbps，窗口使用第 3.1 节的 ACK 完成交接口径，包括 D2H、Gloo、
H2D 和 DONE 确认，不是物理网卡带宽。all 行会混合不同 payload，阶段拆分也不
代表固定 payload 测速；当前小规模配置的样本量有限，分位数不代表稳定性能边界。
统计会核对完整采集 manifest、四份 raw SHA、step 配对和两端 ACK 证据；这是通信
统计的输入检查，不代替后续 DP 的完整配置/内存校验或推荐方案实机复验。

已有完整 ACK 采集可以只重算统计，不启动 Ray、模型或 NPU：

```bash
PY=/path/to/matched/venv/bin/python \
  bash examples/online_serving/hetero_pp/profile_edgeshard.sh --stats-only "$TRACE"
```

### 2.2 退出阶段的 TBE 子进程提示

如果出现 `TBE Subprocess ... main process disappeared` 或 CANN
`repository_manager/utils/common.py` 的 `ProcessLookupError`，随后
`MPClient` 完成清理并进入第 2/3 步打印 prefill 统计，说明本轮采集已正常返回，
这段提示发生在进程退出阶段；不需要仅因该提示重跑已完成的采集。
只有最终打印推荐配置，才能同时确认第 3/3 步离线规划也完成。
先用采集时的版本完成本轮统计/DP，再更新代码；离线规划会核对源码 SHA，
更新后分析旧 trace 应使用对应的采集版本，不修改旧 manifest 绕过校验。

执行器正常结束时先排空已提交的模型调用、完成四个 worker 的清理，再请求 Ray
actor 正常退出，让 Python/CANN 的退出回调执行。整个关闭流程共用最多 20 秒的
等待期限；已有异常或退出超时仍强制清理本执行器拥有的 actor，并保留原异常。
不会停止整个 Ray 集群，也不修改 CANN 文件或过滤原始错误日志。
若采集中途退出、未进入统计，应查看 TBE 提示之前的首个 worker/EngineCore 异常。

## 3. 测到的“计算”和“通信”分别是什么

`layer-measured` 用实际模块事件测每层 decoder、首端 embedding、末端 norm
和 LM head。v0.23 的 `execute_model` 与 `sample_tokens` 是两个独立 RPC，
因此同一 step 会合并这两段的事件耗时，并明确保留各自耗时；二者之间的 RPC
空档不算设备计算。LM head 和 sampling 不是同一个操作，未执行的模块标为缺失，
不能把“没有观察到”写成零成本。

通信走同一个 CPU/Gloo 通道，包含真实 D2H、Gloo 和 H2D 的完成依赖。
原 `shared-clock` 配对窗口来自实际发送/接收 host 时间戳，
不由“配置了多少 Gbit/s”换算出来。
它含 CPU 复制、元数据、分配、Gloo 排程和同步，**不等于纯网卡传输时间**。

profiling 还在发送前增加完成事件检查，防止把尚未完成的计算尾部再次计入通信成本。
这段 readiness 等待已有计算计时覆盖，不会另加一次成本。
这种 instrumentation 可能改变原有的元数据与设备尾部重叠；
trace-off 服务没有这项 profiling 检查。因此不能直接把 profile 中的耗时当原生服务延迟。

### 3.1 跨物理机：READY/DONE ACK 计时

实时采集加 `--comm-timing ack`，head 会把该设置显式传给所有 Ray actors，
无需修改 Ray daemon 环境。三个相邻 hop 都采用相同口径：

1. 接收端进入本 step，发送 `READY`，然后调用原来的 tensor 接收通道。
2. 发送端等本地计算完成，再等到 `READY`。从此后发送数据之前记录 `t0`。
3. 原有通道发送元数据和实际 tensor，保留 hidden states/residual 等原始内容。
4. 接收端等全部 Gloo 接收及 CPU→NPU 复制完成，再发送 `DONE`。
5. 发送端收到 `DONE`，记录 `t1`，交接成本为本机时钟的 `t1−t0`。

这个窗口包含元数据、D2H、Gloo、分配、H2D 和 DONE 返回成本；
不包含发送端等待 READY 的时间，也不包含已经单独计时的计算就绪检查。
它不是纯网卡传输时间、物理单向延迟或 NPU 原生互联带宽，不应除以二。
`payload_bytes×8/(耗时ms×10^6)` 可称为本次 payload 的 **有效交接速率（Gbps）**，
该 payload 不含控制消息/元数据的线缆开销，不是对物理链路速率的验收。

控制帧使用同一显式 CPU/Gloo group 的保留 tag `17000/17001`，
与原 header tag `0`、tensor tag `100..163` 分开。
帧通过 SHA256 绑定协议版本、READY/DONE、session、step、batch、源/目的 rank、
payload 字节数。DONE 只在实际接收完成后发送；错误身份、丢失确认或超时会失败，
不自动重试，不发布完整 profile manifest。每条控制消息等待有上限
`min(topology timeout_s, 60)` 秒，另保留 Gloo group 和父执行器的原有超时。

四份 `pp_stage_pp*_tp0.jsonl` 会增加这些字段：

| 字段 | 含义 |
| --- | --- |
| `comm_timing` | 本轮为 `ack`；旧口径为 `shared-clock` |
| `send_ack.identity` / `recv_ack.identity` | 两端相同的 session、step、batch、rank、字节数 |
| `send_ack.ready_start_ns/ready_end_ns` | 发送端等待 READY 的本地时间，单列、不加进交接成本 |
| `send_ack.start_ns/end_ns` | 发送端数据开始至收到 DONE 的本地时间 |
| `recv_ack.data_ready_ns` | 接收通道返回、所有 H2D 已完成的本地时间 |
| `recv_ack.done_start_ns/done_end_ns` | 接收端发送 DONE 的本地时间 |
| `send_start_ns/end_ns`、`recv_start_ns/end_ns` | 原发送/接收窗口仍保存，不与 ACK 窗口重复相加 |

`profile_manifest.json` 和每个 worker 的 flush receipt 都绑定 `comm_timing`。
离线 `--skip-run` 默认读取 manifest 中的口径；显式传入另一种口径会拒绝，
不能把旧 trace 改标为新测量。分析时完整配对记为 `paired_ack`，
规划器来源记为 `measured_serving_ack`，每条 hop 只加入一次成本；
`pp_partition_plan.json` 的 rank 成本中可检查该来源和 `t_comm_out_ms`。
两种口径不能混在一轮或多个拟合 trace 中。ACK 可用于设备选择，未采集的直连边需要另行提供实测值。

READY/DONE 会改变 profiling 的握手和部分重叠。推荐分区仍须在 trace-off 模式
重新部署，核对输出 IDs，并另测 TTFT/TPOT/吞吐。没有启用 tracing 的服务不增加
任何 READY/DONE；原成功数据和历史 shared-clock 结果不改写。

raw 中 `device_id` / `profile_device_id` 是全局 profiling 身份 `0/1/2/3`，
用于把设备成本与 stage 绑定；`local_device_id` 才是节点内逻辑卡号，
可能为 `0/1/0/1`。两者都不是可随意替换的物理 PCI 卡号。

## 4. 离线规划：只用 prefill 成本推荐层数

`--skip-run` 不加载模型、不占 NPU，只校验既有证据并做 DP。
它拒绝没有本分支 manifest 的旧 trace，也拒绝 session、源码、topology、
config、transport 或 raw SHA 不匹配的数据。

下面复制一份小型采集证据，保留原采集目录，单独生成 prefill latency 推荐。
这不产生新测量，不重复运行 warmup 或请求。

```bash
export LATENCY=/shared/path/edgeshard_analysis_latency_run001
test ! -e "$LATENCY"
cp -a "$TRACE" "$LATENCY"

"$PY" -m vllm.entrypoints.cli.main pp-profile \
  --hetero-plan "$PLAN" --trace-dir "$LATENCY" \
  --skip-run --objective latency --workload prefill \
  --output-json "$LATENCY/latency_plan.json"
```

本次只考虑首 token：`prefill + latency` 最小化 prefill 的各 stage 代表性计算成本之和，
加相邻 hop 的 prefill 实测交接成本。首 token 所需的末 stage 工作仍计入总成本。
规划 JSON 和 `recommendation_receipt.json` 会记录 `workload=prefill`。
该模型不包含完整 HTTP、排队、动态调度和请求到达过程，不能直接等同于用户端实测 TTFT。

默认 `microbatch` 汇总让每个入选的非预热 prefill step 等权。
设备上的“代表层耗时”来自本机已加载层的均值；把它用于其他同结构层是模型近似，
不是所有层都在所有卡上实测过。换负载、batch/context 分布或执行模式，要重新评估代表性。

每个分析目录会生成 `recommended_hetero_plan.json` 与
`recommendation_receipt.json`。推荐只改变原 topology 的 `layers`，
不改 node IP、SoC、设备顺序和其他 topology 字段。
此入口固定 PP4、warmup 由 `is_warmup` 排除，不开放改变 PP 数量或跳过内存检查的发布路径。

## 5. 内存检查为什么仍有假设

例子的 `--num-gpu-blocks-override 64` 是明确的固定 KV policy，不是测得的自动 KV 容量。
如果使用自动 KV、又没有给出匹配配置的显式 `--memory-profile`，入口会拒绝继续，
不会把未经检查的候选写成可直接发布的方案。

自动构造的 fixed-block 内存约束按设备分别计算：

1. 权重部分取这张卡实际见到的 decoder storage 最大值，外推其他同结构层。
   可能保守计入共享 buffer；这并不是每卡实测了完整模型。
2. 每层 KV 由 native page size 乘固定 block 数量得到，必须与实际 KV pool
   的独立 storage owner 总字节数严格守恒。不吻合会拒绝，不能猜一个容量。
3. 非 KV 预留使用观测的峰值 reserved，扣除本机已加载模型和真实 KV pool，
   再计入当前非 PyTorch 占用。另留显式 1 GiB safety margin；这不是实测分配。
   不会把包含 KV 的峰值与完整 KV 估算重复相加。

DP 每个候选都要在这些界限内。但这是**当前负载、同结构层、原设备顺序和首末角色固定**
条件下的候选约束，不是任意分区、任意未来负载都不会 OOM 的保证。
因此下一步实际加载推荐方案不能省略。

## 6. 关闭 profiling，按推荐 plan 启动服务

先确认采集进程结束、四个 actor 已退出且卡空闲；保留 Ray 集群供新服务使用。
选定一个分析目录，例如默认 latency 候选：

在最后启动 HTTP 服务前，先做推荐分区的模型正确性复验。
生产 collector 本身不保存 `LLM.generate()` 的完整 token 输出；
本轮因此使用独立 public-generate 记录器，完整委托原调用后保存实际
input IDs、output IDs 和 text，不替换 model/worker/forward。
再在 tracing 关闭的推荐分区上重放同样的 input IDs，逐条对照 profile on/off
全部输出，并复验独立 heldout 单请求和 batch=4 参照。
该记录器与结果属于本轮独立验证证据，不是 collector 自动提供的功能。

模型对照和退出检查结束、卡再次空闲后，才启动 API 做最后的服务检查：

```bash
unset VLLM_PP_STAGE_TRACE VLLM_PP_TRACE_SESSION VLLM_PP_COMPUTE_MODEL
export VLLM_HETERO_PP_PLAN="$(cat "$LATENCY/recommended_hetero_plan.json")"
export VLLM_USE_V2_MODEL_RUNNER=0

"$PY" -m vllm.distributed.hetero_pp.serve \
  --model "$MODEL" --served-model-name codellama7b \
  --pipeline-parallel-size 4 --tensor-parallel-size 1 \
  --dtype float16 --enforce-eager --no-async-scheduling \
  --max-model-len 512 --max-num-batched-tokens 256 --max-num-seqs 4 \
  --block-size 128 --num-gpu-blocks-override 64 \
  --gpu-memory-utilization 0.5 \
  --enable-chunked-prefill --no-enable-prefix-caching --seed 7 \
  --no-disable-cascade-attn \
  --host 127.0.0.1 --port 18080
```

这条手写命令对应本文的采集配置。若你的采集参数不同，以该目录打印的专用
trace-off 命令和配置回执为准，不要随手改 context、KV blocks 或 HBM 比例。
原始参数与平台最终 effective 值可能不同；本轮 cascade 参数的 effective 值为 False，
已显式保存并用 `--no-disable-cascade-attn` 重放。
不要换成普通 `vllm serve`，否则可能退回别的执行器和通信路径。

按 [CPU/Gloo 手动指南](hetero_pp_cpu_gloo_zh.md)检查 startup reports、真实层区间、
设备与源码身份，再发送 `return_token_ids=true` 的 HTTP 请求并核对完整 IDs。
HTTP 是最后的服务复验，不能替代前面的 profiler 完整性和 profile on/off 对照。
还要检查退出成功、通信组清理和卡空闲；“有结果文件”不等于后台退出正确。

如果还想比较速度，需要另行设计 trace-off、相同负载和指标边界的对照测量。
规划目标分数更低、推荐了不同层数、一次请求更快，都不能单独证明稳定收益。

## 7. 本轮验收证据位置

源码与本地验收目录：`output/edgeshard_v023/`。
本轮汇总见[验收记录](../design/edgeshard_v023_validation.md)。
该目录保留 red/green 回归、环境核对、独立运行 session 和完整实际验证回执。
最终 v5 采集四 rank 各 98 行（32 warmup、66 正式），生成 latency `1/1/1/29`
和 stage-bottleneck `9/8/7/8` 两个候选。两种推荐分区都实际加载，
各 17 请求 / 272 输出 token 的完整 IDs/text 与参照相等。
最后 HTTP 200、16 输出 IDs/text 一致，API 正常退出；两端四卡和自有进程、端口已检查清理。

相关 CPU 回归两端各 217 项通过，已改文件的 pre-commit 和 mypy 3.10/3.12 通过；
这不等于完整仓库 pytest 或全 CI。Ray CLI 的受控 SIGINT 退出码 1 和原生 manager
收尾日志原样保留，不声称全程没有 warning。

因此，本轮这条四卡 910B 功能链路已有完整证据。v4 的中间候选仍单独保留，
不能当最终方案；不同轮次的候选变化也不证明稳定最优。
仍未验证 Qwen2、310P、跨物理主机网络或性能收益。

## 在 EdgeShard 的 Latency 和 Throughput 分层之间选择

对同一部署和一档目标负载，只选一个分层。每个分位依次输入均分 PP 在基础并发下的
TTFT、Latency 和 Throughput 分层在目标并发下的 TTFT，单位为毫秒。
下面用示例值说明同时考核 P90 和 P99 的情况。

```bash
.venv/bin/python examples/online_serving/hetero_pp/select_edgeshard.py \
  --p90 100 60 80 --p99 200 210 170
```

Latency 的两个分位分别降低 40% 和 −5%，Throughput 分别降低 20% 和 15%。
取每个方案中较小的降幅，15% 高于 −5%，因此两项共用 Throughput 分层。
只考核 P90 时只传 `--p90`，该例会选 Latency。若两个方案的最低降幅相等，保留 Latency。
同一分位有多组预测时可重复传参，先按各自基线计算降幅，再取该分位的最小降幅。

脚本只比较给定数据。输入预测值时，结果是部署建议。验证哪种分层实际更快时，
需在相同目标负载下分别测量两种分层。

## 按目标并发推荐 TTFT 分层

在已经跑通的部署命令后加 `--profile-ttft 48`。默认按并发 48、150 条请求、每条输出一个 token 的预测 P90 TTFT 选层。
例如 `--profile-ttft 48 --ttft-metric p99 --profile-requests 300 --output-tokens 8` 改为优化 300 条请求的 P99。目标可选 `p90`、`p99`、`mean`。各节点沿用部署时相同的设备、分层、传输及组批配置。

采集使用 32 条独立预热和 64 条正式合成请求，输入长度循环取 16、32、48、64 token。校准器按目标并发、序列上限和 token budget 设置批宽，同时采较小和相邻批宽。多 token 输出时，在部分轮次的 decode 期间加入新请求，以获取混合批。规划器用各卡实测的单层耗时做岭回归，输入包括批内请求数、prefill 和 decode token 数、历史上下文、stage 序号和核配额。有向链路耗时单独估计。

末级另外测量计算 logits 和采样的耗时，按 prefill、decode、混合批分别拟合。规划器先从每批的非层开销扣除这两段耗时，再按实际处理行数拟合并加回一次。在 `ttft_plan.json` 查看 `fit.<批类型>.stages[-1].terminal_cost`。`linear_logits_and_sampler` 表示用了行数模型，`measured_rows` 给出校准范围。若旧记录缺少计时、同一批类型只有一种批宽，或 logits、采样的实际行数与批内请求数不同，该类型采用原来的固定开销，`reason` 记录原因。

规划器保留设备顺序，在显存模型允许的全部连续切分上分别重算组批、首 token 和完成时间。每个请求收到完整输出才补发。TTFT 从本地客户端提交计到首 token，主机时延取自校准时记录的本地引擎调用；HTTP 和生产流量到达波动仍需用普通服务实测。P90/P99 对逐请求 TTFT 取 nearest rank。合成输入与 GSM8K 的实际长度分布可能不同。

head 输出推荐 `--layers` 和本轮目录。主要文件如下。

| 文件 | 内容 |
| --- | --- |
| `ttft_plan.json` | `optimum.partition` 为推荐切分，`ranking_ms` 给出每个可行切分的均值、P90 和 P99。`optimum` 和 `comparisons[0]` 保存推荐切分与采样切分的逐批和逐请求预测。每批记录相同 token 组成的实测次数；`calibration_batch_errors` 可按 batch ID 查各 stage 的预测值、实测值和两者之差 |
| `ttft_calibration_clients.json` | 每条正式输入的提交、入队、每批成员及派发、结果返回、首 token 和完成的本地单调时钟记录；客户端请求与引擎内部 ID 可对应 |
| `pp_stage_pp*_tp0.jsonl` | 每批实测 shape、每层耗时及有向链路时间，与调度记录使用相同 batch ID |

已有本版采样，可在 head 直接重算多个负载，无需重新加载模型。

```bash
bash examples/online_serving/hetero_pp/start_hetero_pp_docker.sh \
  --replan-ttft /实际日志目录/profiles/edgeshard_本轮 12:150 96:300 48:600 --ttft-metric p99
```

Linux 和 macOS 上，规划器自动用本机 `c++` 在临时目录构建 CPU 回放库，一次规划进程编译一次。无可用编译器时自动使用相同成本模型的 Python 回放。`ttft_plan.json` 中的 `replay_backend` 为 `cpp` 或 `python`。使用加速器时，规划器会用 Python 对采样切分和推荐切分逐请求复核，允许的数值误差为 0.01 ms。

离线重算可以加 `--request-lengths lengths.json`，按实际发送顺序提供长度，如 `[{"prompt":45,"output":256},{"prompt":73,"output":256}]`。条数须与目标请求数一致，每条的输出长度须与采样一致。若原采样缺少回放需要的混合批，可在离线命令上加 `--mixed-trace /路径/补充采样目录`，提供相同模型、设备、传输和服务配置下含混合批的 TTFT 采样。

如果第 3 步报 `no measured mixed batches`，保留第 1 步的采样目录。纯 decode 批再多也无法提供同一批内同时执行 prefill 和 decode 的实测耗时。多 token 校准只有一组多请求时也会分两次提交。第二次提交期间，多进程引擎会等已派发的计算结束，保留正在生成的请求，等新请求入队后再恢复调度。此操作仅用于校准。是否采到混合批，以日志出现 `mixed 实测` 为准。

已有另一份含混合批的记录时，在 head 上按原来的并发、请求数和目标重算。下例使用并发 96、150 条请求和 P90。两个目录的采集源码哈希、模型、分层、设备配置、传输、计时方式、引擎配置及输出长度必须一致。没有兼容记录时，在所有节点更新到相同版本，按原命令重新采集。

```bash
bash examples/online_serving/hetero_pp/start_hetero_pp_docker.sh \
  --replan-ttft "$TRACE" 96:150 --ttft-metric p90 --mixed-trace "$MIXED_TRACE"
```

输出长度沿用采样配置。扩大并发时，查看 `batches_outside_measured_token_range` 判断有多少批使用了采样范围外的估值。旧采样仍可使用原离线固定组批入口，`--profile` 仍走原 EdgeShard latency DP。

### 旧采样的固定组批模型

已有逐层 prefill trace 时，可以固定 batch 顺序，比较不同切分下所有请求的平均首 token 延迟。入口使用 SciPy 的 HiGHS 混合整数求解器（SciPy ≥ 1.9），按原设备顺序分配连续层，并检查原有显存约束。以下命令在仓库根目录运行。

```bash
.venv/bin/python -m vllm.distributed.pp_ttft_partition "$TRACE_DIR" \
  --requests 150 --concurrency 4 --batch-pattern 3x64,1x64 \
  --output output/ttft_plan.json
```

`3x64,1x64` 表示三条 64-token 输入成一批，再单条成一批，循环至 150 条。最后一批按剩余请求数截短。每种形状（含尾批）都要有各 rank 配对的非预热、完整 prompt 样本。程序按形状估计各卡的固定开销、每层平均耗时及链路服务时间。`--compare 12,12,12,12` 可添加要对照的切法，默认会列出采集时的切法。

模型假设每条请求生成一个 token，初始发出并发数条请求，收到完整响应即刻补发。每批等其成员全部到达后才能进入流水线。每张卡和每条有向链路分别按 FIFO 工作，链路允许与计算重叠。`--inflight` 指定最多有几批在途，默认等于 PP 数。JSON 保存各形状的校准样本数、各批各资源的完成时刻和逐请求 TTFT。推荐只针对给定组批和成本模型，实机效果需另行验证。

以下自包含算例采用假设耗时，复现并发 48、固定七批 30/18/30/18/30/18/6 的比较：

```bash
.venv/bin/python -m examples.online_serving.hetero_pp.fixed_batch_ttft_example \
  --output output/ttft_example_48.json
```
