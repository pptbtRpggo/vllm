# 用 910B4-1 的 vNPU 跑 EdgeShard

这里按每张物理卡 64 GiB、20 个 Cube 核设计。启动前核对驱动列出的模板。
整卡仍可使用原来的 `--npu-core-fractions`，不要和下面的参数混用。

| PP 阶段比例 | 模板 | Cube 核 | 标称显存 |
| --- | --- | ---: | ---: |
| 1/2 | `vir10_3c_32g` | 10 | 32 GiB |
| 1/2 | `vir10_3c_16g` | 10 | 16 GiB |
| 1/4 | `vir05_1c_16g` | 5 | 16 GiB |

临时创建 1/2 卡时优先用 32 GiB 模板。驱动仅提供 16 GiB 的 10 核模板时，
按实际容量规划能放的层数。启动时同时校验显存和 Cube 核数。

三机 Gloo profiling 支持 910B 整卡、910B 半卡、310P 整卡依次连接。
在三端指定 `--pp-size 3 --head-soc 910b --middle-soc 910b --peer-soc 310p`、
`--vnpu-fractions 1,1/2,1 --create-vnpus --profile`，仅中间机器创建临时 vNPU。

## 在两张空闲卡上临时创建

下面用物理卡 3、4 举例。需要当前用户有相应的 npu-smi 查询、创建和回收权限。
把 `MODEL` 设为宿主机模型目录。先带 `--dry-run` 查看映射，实际执行时去掉它。

```bash
bash examples/online_serving/hetero_pp/start_hetero_pp_docker.sh \
  --model "$MODEL" --pp-size 2 --devices 3,4 --layers 14,14 \
  --vnpu-fractions 1/2,1/4 --create-vnpus \
  --max-model-len 4096 --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.9 --block-size 128 --profile --dry-run
```

若管理员已分配专用实例，把 `--create-vnpus` 替换成 `--vnpu-ids ID0,ID1`。
ID 按本机 `--devices` 顺序填写。预分配模式不创建、不回收实例。临时模式在正常退出和可捕获的中断后核对本轮创建记录、设备节点和占用状态，再逐个回收。
若进程被强杀、设备仍被占用或身份变化，需管理员检查残留。

模板模式使用 Gloo 和 Ray。Qwen2-VL 仅跑语言模型部分。
两台机器分别指定共同的 `--head`、`--peer`、分层和全局比例，本机独立指定卡号。
例如 PP4 的 `--vnpu-fractions 1,1,1/2,1/4` 在首台使用两张整卡，在末台使用两张虚拟卡。
同机两卡必须同为整卡或同为虚拟卡。正式服务去掉 `--profile`，将 `--layers` 改为推荐值。

## 可选的 HBM 模拟

默认不补时。另加 `--simulate-hbm-bandwidth FULL,HALF,QUARTER`，
三个数依次是整卡、半卡、四分之一卡的实测带宽，单位为十进制 GB/s。
请使用同一方法标定。驱动的实际带宽不变。

每步有 1 到 186 个调度 token 时，按本地 decoder 权重读取一次估算。
以 GB 为单位的权重大小乘以 `max(0, 1/目标带宽 - 1/实测带宽)` 得到等待秒数。
目标带宽为整卡带宽乘以模板比例。较大批次跳过补时。这个阈值是模拟假设。
输出的 `hbm_target_ms`、`hbm_wait_ms` 分别是目标与实等时间。
原始设备计时独立保留。阶段统计和 EdgeShard 每层代价只计一次实际等待。
若所有批都超过阈值，模拟等待全部为零。此选项用于普通 EdgeShard profiling 和对应服务。

## 双机四张 910B 整卡的 CANN 限核与 HBM 补时

两端使用 Gloo，指定 `--head-soc 910b --peer-soc 910b --pp-size 4`，
`--layers 12,12,12,12 --npu-core-fractions 1,1,1/2,1/4` 和
`--simulate-hbm-bandwidth 1233.8,1233.8,1233.8`。不传任何 vNPU 参数。
三个值分别是整卡参考带宽、半核阶段与四分之一核阶段补时前的带宽，单位 GB/s。
示例假设限核后带宽与整卡相同，目标分别为 616.9、308.45 GB/s。
按实测带宽替换示例值。小批补时规则与上述模板模式一致，整卡显存保留。
`--profile --profile-mixed` 和普通服务使用相同的限核与补时开关。
