# 910B PP2 的本地 SSD KV 换页

原生 HCCL worker 使用各自的 HBM 页池。每页包含一个请求的一个 token 区间在本 stage 所有层的 K 和 V。超过本地页数时，worker 按最近使用顺序选择本批不用的页，先保留 D2H 快照，再异步写入本地临时文件。读回发生在收到调度输出之后，可以早于收到上游激活。模型执行前必须等本批冷页读完并按本 rank 的物理页表安装。正常退出时临时数据文件自动释放，读盘时间线保留。读盘错误会中止该执行。

第一版针对 eager 的私有、无共享、单一 full-attention KV 组，使用同步调度。逻辑块仍由 vLLM 分配。达到全局逻辑块上限时 vLLM 原有抢占行为仍会发生。实验时用更多逻辑块，让压力先发生在本地 HBM 页池。每个 rank 至少能容纳一个最大长度请求。调度器将一个 forward 的总工作集限制为最小 rank 的容量，容量吃紧时轮转正在运行的请求。本实现使用 vLLM 原有跨 stage 的 batch 成员。

## 启动

在两个节点上使用原来的 `start_hetero_pp.sh` 或 `start_hetero_pp_docker.sh`。Docker 方式需要事先建好可写宿主 SSD 目录。下面是相同的逻辑参数，每台机器的目录可以不同。示例用于制造换页压力，读速率单位为 MiB/s，0 表示不限速。

```bash
bash examples/online_serving/hetero_pp/start_hetero_pp_docker.sh \
  --head "$HEAD_IP" --peer "$PEER_IP" --pp-size 2 --devices 0 \
  --model "$MODEL" --layers 16,16 --max-model-len 256 --block-size 128 \
  --num-gpu-blocks-override 32 --max-num-seqs 6 --max-num-batched-tokens 256 \
  --kv-ssd-dir "$LOCAL_SSD_DIR" --kv-resident-blocks 2,3 --kv-read-mib-s 128,64
```

两端都填写按 rank 排列的同一对数值。示例层数对应 32 层模型。每个 worker 只分配指定数量的可用物理页和一个保留页。用 `findmnt -T "$LOCAL_SSD_DIR"` 和 `lsblk -o NAME,TYPE,ROTA,MOUNTPOINTS` 核实挂载设备。实际读写使用 Linux O_DIRECT、对齐缓冲区和匿名临时文件。如果文件系统拒绝直接 I/O，程序报错。本节点共用一条有序 I/O 队列，按设定间隔提交最多 1 MiB 的直接读；物理设备的瞬时传输速度仍由设备决定。限速只覆盖 KV 直接读。

## 两端各两张 910B 的四阶段实验

下面的配置使用一条 PP4 流水线。head 的本地逻辑卡 0、1 对应 stage 0、1，
peer 的本地逻辑卡 0、1 对应 stage 2、3。对 32 层 CodeLlama 模型，每卡放 8 层。
在已准备好的两个容器中分别运行同一条命令；每端的 `LOCAL_SSD_DIR` 指向本地可写目录。

```bash
bash examples/online_serving/hetero_pp/start_hetero_pp.sh \
  --head "$HEAD_IP" --peer "$PEER_IP" --transport hccl --pp-size 4 --devices 0,1 \
  --model "$MODEL" --layers 8,8,8,8 --max-model-len 256 --block-size 128 \
  --num-gpu-blocks-override 32 --max-num-seqs 6 --max-num-batched-tokens 256 \
  --npu-core-fractions 1/2,1,1/4,3/4 --kv-resident-blocks 2,5,3,4 \
  --kv-read-mib-s 128,64,96,48 --kv-ssd-dir "$LOCAL_SSD_DIR" --kv-capture \
  --gpu-memory-utilization 0.55 --seed 7
```

四个值都按全局 stage 顺序填写。该模型使用 FP16 时，每个 stage 的一个 KV 块为
16 MiB，对应 32、80、48、64 MiB 的可用驻留空间。worker 额外分配一个保留块。
核对每个节点的两份 `kv-read-r*-*.jsonl`，可以分别验证四个 rank 都发生过直接读回。

## 正确性与读速率

在每台机器的 vLLM 环境依次跑不限速和目标速率，目标应低于实测不限速值。此处使用和 worker 相同的读取函数。检查完整读回内容、进程块设备读字节和实际时间；速率相对目标偏差超过 10% 会失败。再交换两个速率重复测试，可排除一端磁盘本身较慢的解释。

```bash
python examples/online_serving/hetero_pp/verify_stage_ssd.py bench "$LOCAL_SSD_DIR" --mib-s 0 --mib 256
python examples/online_serving/hetero_pp/verify_stage_ssd.py bench "$LOCAL_SSD_DIR" --mib-s 64 --mib 256
```

先在足量 HBM、关闭 SSD 选项的同模型服务上执行第一行。再启动启用换页的服务执行第二行。测试并发提交固定 token 输入，逐请求对比完整贪心输出 token ID。检查两个 rank 的 `kv-read-r*-*.jsonl` 均有实际读记录；空文件表示该 stage 的本次负载没有触发读回。

```bash
python examples/online_serving/hetero_pp/test_ssd_serving.py --output baseline.json
python examples/online_serving/hetero_pp/test_ssd_serving.py --reference baseline.json --output paged.json
```

## 验证真实重叠

服务启动参数增加 `--kv-capture`。每台机器的 `LOCAL_SSD_DIR/traces` 将接收该节点的 profiler 输出。
MP worker 可能只写出 `FRAMEWORK/` 和 `PROF_*/` 原始采集数据。待客户端完成 `/stop_profile`
后，在每台机器上使用运行 vLLM 的 Python 环境离线导出：

```bash
python -c 'from torch_npu.profiler.profiler import analyse; import sys; analyse(sys.argv[1])' "$LOCAL_SSD_DIR/traces"
find "$LOCAL_SSD_DIR/traces" -name trace_view.json
```

性能采集使用 vLLM 的 torch profiler（含 CPU 和 NPU activities），在启用 profiler 的服务上对上述客户端增加 `--profile`，或在同一时段采集等价的 CANN trace。使用 stage 1 的读盘日志和 stage 0 的 `trace_view.json`，分别复制到分析端。两台主机须有可验证的时间同步误差界限；无法界定误差时，只比较同主机日志。两端 epoch 时间基准必须相同。以下 100 微秒仅为命令示例，需替换为实测的相对误差上界。

```bash
python examples/online_serving/hetero_pp/verify_stage_ssd.py overlap \
  "$STAGE1_READ_LOG" "$STAGE0_NPU_TRACE" --compute-rank 0 --clock-error-us 100
```

工具通过 `hetero_pp.forward` 的 host→device flow 选取实际 AI Core/Vector 计算 kernel，按时钟误差收缩 kernel 区间，然后求其与真实 `preadv` 系统调用区间的并集交集。它排除了限速 sleep、读队列等待、H2D 和 kernel 间隙。正值说明至少有这段时间是 KV 读调用在途且 NPU 正在计算。实验同时报告 TTFT、TPOT 和吞吐，单凭重叠时间无法推断服务加速。

## 四卡逐 stage 重组

在两端已有的 native HCCL 分页启动命令各加上 `--stage-rebatch`。首轮跨批正确性实验可再加
`--rebatch-max-reqs 2 --rebatch-hold-ms 100`。前者限制每次 forward 的请求数，后者限制下游
为另一个已在途的上游批最多等待多少毫秒。默认上限分别取服务的 `max_num_seqs` 和 3 ms。
单请求尾部在上游排空后可立即执行。当前支持 eager V1、TP1、私有 KV 的文本生成。

可通过请求中的 `vllm_xargs.pp_ttft_ms` 和 `vllm_xargs.pp_tpot_ms` 指定正数毫秒预算。
第一项从请求到达算起，第二项从上一生成 token 的引擎完成时间算起。确定性策略优先选择已过期的请求，
随后考虑批来源和本地冷页。未指定预算的工作单元使用 1 秒老化阈值。该策略没有提供 SLO 保证。

固定组批与重组服务应使用相同模型、核数、容量、读速和采样配置。在 head 的服务环境运行：

```bash
python examples/online_serving/hetero_pp/test_rebatch_serving.py --url "$BASE_URL" --witness --output fixed.json
python examples/online_serving/hetero_pp/test_rebatch_serving.py --url "$REBATCH_URL" --witness --output regrouped.json --reference fixed.json
```

要测试错峰到达、流式返回、中途断开和单请求收尾，用相同命令移除 `--witness` 并更换输出文件名。
重组 worker 在分页日志里记录 `stage_batch`，成员含请求 ID、代次、token 起点、行数和上游 forward 序号。
收集本轮两个容器的日志，对已完整排空的见证负载按请求 ID 过滤后执行：

```bash
grep -h '"op": "stage_batch".*rb-witness' head/kv-read-*.jsonl peer/kv-read-*.jsonl > witness.jsonl
python examples/online_serving/hetero_pp/verify_stage_rebatch.py witness.jsonl --stages 4
```

核对器在每一条边检查区间守恒、生产者身份、跨来源合批，以及同源成员推迟到另一次 forward 的证据。
`pread` 里的 `upstream_sequence` 可定位触发预取的上游 forward。用这个序号匹配 profiler 中
对应的设备 kernel，才能判断该批计算与它自己的下游预取有多少重叠。主机侧
`kv_install_enqueued_ns` 和 `forward_enqueued_ns` 记录提交时间，设备执行时间取自 profiler。

### 跨级预读历史 KV

使用 `--stage-rebatch --rebatch-policy rl --rebatch-rl-model actor.json --rebatch-prefetch cross-stage`。
例如 stage 0 已经派发 C，stage 2 可以从自己的 SSD 读取 C 的历史页到主机内存，此时 stage 1 可以还没有派发 C。
stage 2 仍可先执行已收到激活的 A。只有执行 C 时才安装 C 的设备页，同一 token 区间仍须逐级传递激活。

控制器比较立即读取和等相邻上游派发后再读时预计暴露的读盘等待。它优先服务当前已知的本地需求，
并检查 SSD 队列和主机预读页额度。通过以下命令在模拟器上固定组批权重、搜索预读阈值。

```bash
python examples/online_serving/hetero_pp/train_rebatch_rl.py --tune-read-ahead actor.json --read-speed-factor 4 --count 60 --output actor-cross.json
```

从中心日志的 `read_ahead` 取得目标级和 decision，在目标机器的分页日志用同一 decision 关联
`pread` 与 `read_ahead_used`。后者的 `ready` 表示执行批准备页面时该异步读取是否已完成。
将目标和相邻上游放在同一台机器，可直接比较其主机时间戳。跨机器对时和设备 kernel 时间需单独核验。

在上述跨级预读配置中，添加 `--rebatch-dispatch ready-rl` 可在下游派发
forward 前用同一个 RL checkpoint 重选批成员。主循环继续轮询，各级先发预读。
只有已收到激活的请求参与执行选择。历史页可以驻留 HBM 或已完整读到主机；
读盘 ETA 仅用来安排就绪查询或短等。预读主机槽位不足时保留按需换入路径。
`dispatch_choice` 记录预读成员、已收到激活的候选及其尚缺页数、真正派发的成员，
以及调度器在有激活但尚未派发时累计的等待。计算 worker 等待读取的时间仍由
`stage_meter.read_wait_ns` 记录。
