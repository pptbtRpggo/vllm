#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# 在 head 的匹配服务环境内运行；当前推理服务已退出。
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
# 修改下面四项，或运行前 export 同名变量。
MODEL="${MODEL:-}"                    # 容器内模型目录，两边相同路径可用
PLAN="${PLAN:-}"                      # 当前运行的 PP topology JSON
RAY_ADDRESS="${RAY_ADDRESS:-}"         # 例如 141.147.135.53:16379
TRACE_ROOT="${TRACE_ROOT:-}"           # 本地结果根目录；自动回收远端 rank 记录
PROFILE_COMPUTE_TIMING="${PROFILE_COMPUTE_TIMING:-event}" # event / host-sync
PROFILE_TRANSPORT="${PROFILE_TRANSPORT:-gloo}"
PROFILE_PP_SIZE="${PROFILE_PP_SIZE:-4}"
PROFILE_NNODES="${PROFILE_NNODES:-2}"
PY="${PY:-${VIRTUAL_ENV:-$REPO/.venv}/bin/python}"

check_timing() {
  "$PY" - "$1" <<'PY'
import json
import math
import sys
from pathlib import Path

directory = Path(sys.argv[1])
paths = sorted(directory.glob("pp_stage_pp*_tp0.jsonl"))
if not directory.is_dir() or not paths:
    raise SystemExit(f"没有找到 pp_stage_pp*_tp0.jsonl：{directory}")
checked = invalid = 0
for path in paths:
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("is_warmup", False):
                continue
            shape = row.get("batch_shape")
            if shape is not None:
                ctx = sum(s["prompt_tokens"] for s in shape)
                gen = sum(s["query_tokens"] - s["prompt_tokens"] for s in shape)
            else:
                ctx, gen = row.get("num_ctx_tokens", 0), row.get("num_generation_tokens", 0)
            if ctx <= 0 or gen != 0:
                continue
            checked += 1
            fields = {k: row.get(k) for k in (
                "compute_wall_ms", "non_layer_compute_ms", "runner_overhead_ms")}
            fields.update({k: row[k] for k in (
                "embedding_ms", "lm_head_ms", "final_norm_ms") if row.get(k) is not None})
            layers = row.get("layer_compute_ms")
            if isinstance(layers, dict) and layers:
                fields.update({f"layer_compute_ms[{k}]": v for k, v in layers.items()})
            else:
                fields["layer_compute_ms"] = layers
            for name, value in fields.items():
                if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                    continue
                invalid += 1
                if invalid <= 20:
                    print(f"{path.name}:{line_number} pp_rank={row.get('pp_rank')} "
                          f"step={row.get('step')} field={name} value={value!r} "
                          f"type={type(value).__name__}")
print(f"checked_prefill_rows={checked} invalid_fields={invalid}")
print("只读数值检查，不修改原数据、不加载模型；不代替完整 profile 验收。")
if not checked:
    raise SystemExit("没有非预热的 prefill 记录，请核对本轮结果目录。")
raise SystemExit(1 if invalid else 0)
PY
}

profile_statistics() {
  "$PY" - "$1" "$REPO" <<'PY'
import csv
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

directory = Path(sys.argv[1]).resolve()
manifest = json.loads((directory / "profile_manifest.json").read_text())
compute_timing = manifest.get("compute_timing", "event")
transport = manifest.get("transport")
if compute_timing not in ("event", "host-sync"):
    raise ValueError("未知 compute timing")
if (manifest.get("complete") is not True
        or manifest.get("version") != 1
        or transport not in ("cpu_gloo", "native_hccl")
        or manifest.get("comm_timing") != "ack"):
    raise ValueError("速率统计需要完整的 PP ACK profile manifest")
pp_size = manifest.get("engine_config", {}).get("pipeline_parallel_size", 4)
supported = (2, 4) if transport == "native_hccl" else (2, 3, 4)
if type(pp_size) is not int or pp_size not in supported:
    raise ValueError("不支持的 profile stage 数")

# 只加载无 Torch 依赖的配对校验器；离线统计不初始化 NPU/Ray。
source = Path(sys.argv[2]) / "vllm/distributed/pp_comm_trace.py"
spec = importlib.util.spec_from_file_location("pp_comm_trace", source)
pairing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pairing)
by_rank = []
for rank in range(pp_size):
    name = f"pp_stage_pp{rank}_tp0.jsonl"
    content = (directory / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest.get("raw_files", {}).get(name):
        raise ValueError(f"原始文件 SHA 不匹配：{name}")
    indexed = {}
    for line in content.decode().splitlines():
        row = json.loads(line)
        if (row.get("pp_rank") != rank or row.get("tp_rank") != 0
                or row.get("pp_size") != pp_size or row.get("tp_size") != 1
                or row.get("trace_session") != manifest["trace_session"]
                or row.get("transport") != transport
                or row.get("comm_timing") != "ack"
                or row.get("compute_timing", "event") != compute_timing
                or type(row.get("is_warmup")) is not bool
                or type(row.get("step")) is not int):
            raise ValueError(f"rank{rank} 原始记录身份或模式错误")
        key = row["step"]
        if key in indexed:
            raise ValueError(f"rank{rank} 重复 step：{key}")
        indexed[key] = row
    by_rank.append(indexed)
if any(set(rows) != set(by_rank[0]) for rows in by_rank[1:]):
    raise ValueError("各 stage 的 step 不完整匹配")

samples, handoff_samples = [], []
warmup_count = zero_count = 0
for rank in range(pp_size - 1):
    for step, sender in sorted(by_rank[rank].items()):
        receiver = by_rank[rank + 1][step]
        status, timing = pairing.paired_transfer(sender, receiver)
        if status != "paired_ack":
            raise ValueError(f"stage{rank}->{rank + 1} step{step}: {status}")
        if any(sender.get(key) != receiver.get(key) for key in (
                "is_warmup", "num_ctx_tokens", "num_generation_tokens")):
            raise ValueError("两端的预热标记或 batch 阶段不匹配")
        if sender["is_warmup"]:
            warmup_count += 1
            continue
        ctx, gen = sender.get("num_ctx_tokens"), sender.get("num_generation_tokens")
        if any(type(n) is not int or n < 0 for n in (ctx, gen)) or ctx + gen == 0:
            raise ValueError("缺少有效的 prefill/decode token 计数")
        phase = "mixed" if ctx and gen else "prefill" if ctx else "decode"
        if phase != "prefill":
            continue
        payload, elapsed = sender["send_bytes"], timing["send_ack_ms"]
        handoff_samples.append(dict(
            item=f"stage{rank}->{rank + 1}", kind="handoff", phase=phase,
            step=step, elapsed_ms=elapsed,
        ))
        if payload == 0:
            zero_count += 1
            continue
        samples.append(dict(
            link=f"stage{rank}->{rank + 1}", phase=phase, step=step,
            payload_bytes=payload, handoff_ms=elapsed,
            speed_gbps=payload * 8 / (elapsed * 1e6),
        ))


def percentile(values, q):
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


compute_samples = []
for rank, rows in enumerate(by_rank):
    for step, record in sorted(rows.items()):
        if record["is_warmup"]:
            continue
        fields = ("compute_wall_ms", "execute_compute_ms", "sample_compute_ms")
        if compute_timing == "event" and "execute_compute_ms" not in record:
            fields = ("compute_wall_ms", "execute_device_ms", "sample_device_ms")
        values = [record.get(key) for key in fields]
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
               for v in values):
            raise ValueError(f"stage{rank} step{step} 缺少有效的计算时长")
        if compute_timing == "host-sync" and (
                record.get("timing_source") != "synchronized_host_perf_counter"
                or record.get("execute_device_ms") is not None
                or record.get("sample_device_ms") is not None):
            raise ValueError("host-sync 不得标注为设备 Event 耗时")
        elapsed, execute, sample = values
        if not math.isclose(elapsed, execute + sample, rel_tol=1e-6, abs_tol=0.01):
            raise ValueError(f"stage{rank} step{step} 计算区间不守恒")
        ctx, gen = record["num_ctx_tokens"], record["num_generation_tokens"]
        phase = "mixed" if ctx and gen else "prefill" if ctx else "decode"
        if phase != "prefill":
            continue
        compute_samples.append(dict(
            item=f"stage{rank}", kind="compute", phase=phase, step=step,
            elapsed_ms=elapsed + record.get("hbm_wait_ms", 0),
            hbm_wait_ms=record.get("hbm_wait_ms", 0), compute_timing=compute_timing,
            execute_compute_ms=execute, sample_compute_ms=sample,
            execute_device_ms=record.get("execute_device_ms"),
            sample_device_ms=record.get("sample_device_ms"),
        ))

timing_summary = []
items = [f"stage{rank}" for rank in range(pp_size)] + [
    f"stage{rank}->{rank + 1}" for rank in range(pp_size - 1)]
for phase in ("prefill",):
    for item in items:
        group = [s for s in compute_samples + handoff_samples
                 if s["item"] == item and s["phase"] == phase]
        if not group:
            continue
        durations = sorted(s["elapsed_ms"] for s in group)
        row = dict(item=item, kind=group[0]["kind"], phase=phase, samples=len(group),
                   total_ms=sum(durations), mean_ms=statistics.mean(durations),
                   min_ms=durations[0])
        row.update({f"p{q}_ms": percentile(durations, q / 100)
                    for q in (50, 90, 95, 99)})
        row["max_ms"] = durations[-1]
        timing_summary.append(row)

summary = []
for rank in range(pp_size - 1):
    link = f"stage{rank}->{rank + 1}"
    link_samples = [s for s in samples if s["link"] == link]
    if not link_samples:
        raise ValueError(f"{link} 没有非预热、正 payload 的 prefill 交接样本")
    for phase in ("prefill",):
        group = [s for s in link_samples if s["phase"] == phase]
        if not group:
            continue
        speeds = sorted(s["speed_gbps"] for s in group)
        payloads = [s["payload_bytes"] for s in group]
        total_ms = sum(s["handoff_ms"] for s in group)
        row = dict(link=link, phase=phase, samples=len(group),
                   payload_min_bytes=min(payloads), payload_max_bytes=max(payloads),
                   total_bytes=sum(payloads), total_handoff_ms=total_ms,
                   mean_gbps=statistics.mean(speeds),
                   aggregate_gbps=sum(payloads) * 8 / (total_ms * 1e6),
                   min_gbps=speeds[0])
        row.update({f"p{q}_gbps": percentile(speeds, q / 100)
                    for q in (10, 50, 90, 95, 99)})
        row["max_gbps"] = speeds[-1]
        summary.append(row)

for name, rows in (("communication_speed_samples.csv", samples),
                   ("communication_speed_summary.csv", summary),
                   ("stage_compute_samples.csv", compute_samples),
                   ("stage_and_link_timing_summary.csv", timing_summary)):
    with (directory / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

print("\nPrefill 计算与交接耗时（ms；每个 step/链路交接一个样本，预热排除）")
print(f"{'Item':<12} {'Type':<8} {'Phase':<8} {'N':>5} "
      f"{'Mean':>9} {'P50':>9} {'P90':>9} {'P95':>9} {'P99':>9}")
print("-" * 90)
for row in timing_summary:
    numbers = " ".join(f"{row[key + '_ms']:9.4f}" for key in (
        "mean", "p50", "p90", "p95", "p99"))
    print(f"{row['item']:<12} {row['kind']:<8} {row['phase']:<8} "
          f"{row['samples']:5d} {numbers}")
print("-" * 90)
print(f"compute_timing={compute_timing}")
if any(s["hbm_wait_ms"] for s in compute_samples):
    print("阶段总耗时已加上 HBM 模拟等待，原始执行和采样耗时单列，见 CSV。")
if compute_timing == "host-sync":
    print("compute=execute+sample 的同步主机区间和，含 CPU 提交/同步成本；每层边界同步。")
else:
    print("compute=execute+sample 的设备事件区间和，不含两个 RPC 之间的空档。")
path = "HCCL 张量与 Gloo 控制/元数据" if transport == "native_hccl" else "D2H/Gloo/H2D"
print(f"handoff=发送端 ACK 完成窗口，含 {path} 和 DONE；含零 payload 交接。")
print("计算和通信的分位数不能直接相加得到请求延迟；本表不是 HTTP/排队延迟。")
print(f"耗时表：{directory / 'stage_and_link_timing_summary.csv'}")
print(f"逐步计算：{directory / 'stage_compute_samples.csv'}")

print(f"\n有效交接速率（Gbps）：含 {path} 和 DONE，按应用层 payload 计算。")
print(f"排除预热交接 {warmup_count} 条、零 payload 交接 {zero_count} 条。")
print(f"{'链路':<12} {'阶段':<8} {'样本':>5} {'均值':>9} {'汇总速率':>9} "
      f"{'P10':>9} {'P50':>9} {'P90':>9} {'P95':>9} {'P99':>9}")
for row in summary:
    numbers = " ".join(f"{row[key + '_gbps']:9.4f}" for key in (
        "mean", "aggregate", "p10", "p50", "p90", "p95", "p99"))
    print(f"{row['link']:<12} {row['phase']:<8} {row['samples']:5d} {numbers}")
print("均值=逐交接速率算术平均；汇总速率=总字节/各交接耗时之和，不是墙钟吞吐。")
print("分位数按速率排序后线性插值；P10 表示慢侧，P90/P99 表示快侧。")
print("此表仅统计纯 prefill step。多 token TTFT 规划另行使用 decode 和 mixed 采样。")
print("采集轮次少时分位数仅为描述性统计，不代表稳定链路性能。")
print(f"统计表：{directory / 'communication_speed_summary.csv'}")
print(f"逐交接：{directory / 'communication_speed_samples.csv'}")
PY
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'EOF'
用法：在 head 容器中编辑本文件顶部配置后运行：
  bash examples/online_serving/hetero_pp/profile_edgeshard.sh
只统计已有完整 ACK 采集（不占 NPU、不重跑模型）：
  bash examples/online_serving/hetero_pp/profile_edgeshard.sh --stats-only /本地目录/某轮结果
只读检查原始耗时字段（不需要完整 manifest，不加载模型）：
  bash examples/online_serving/hetero_pp/profile_edgeshard.sh --check-timing /本地目录/某轮结果

也可用环境变量传入 MODEL、PLAN、RAY_ADDRESS、TRACE_ROOT、PY。
310P 保守计时：PROFILE_COMPUTE_TIMING=host-sync bash 本脚本
各 stage 统一使用 NPU 同步后的 CPU 单调时钟；不读取 profiling Event 时间戳。
默认 event；host-sync 包含主机提交/同步成本，结果不可与旧 Event trace 混合。
PY 是当前能运行异构 vLLM 的 Python 路径；默认当前虚拟环境或项目 .venv。
Gloo 需要事先连接 Ray；HCCL 使用两端统一入口 --transport hccl --profile。
TRACE_ROOT 为本地结果根目录；采集结束后自动通过 worker RPC 回收 peer 记录。

流程：每轮 4 条合成输入。8 轮预热（32 条）+ 16 轮正式采集（64 条）。
每请求只输出首个 token，不做后续 decode。
只统计 prefill 的 stage 和相邻链路成本并做 latency DP，排除预热，保存汇总与逐步 CSV。
使用 ACK 测通信。采集时按在线 API 的组批上限配置固定 KV blocks。
统一 --profile 入口会传入上下文、token budget、max seq、显存比例及 KV block 配置。
不启动/停止 Ray，不安装依赖，不自动切换服务到推荐配置。
EOF
  exit 0
fi
if [[ "${1:-}" == --check-timing && $# == 2 ]]; then
  if [[ ! -x "$PY" ]]; then PY=$(command -v python || true); fi
  [[ -x "$PY" ]] || { echo '请用 PY 指定已有 Python 路径。' >&2; exit 2; }
  check_timing "$2"
  exit 0
fi
if [[ "${1:-}" == --stats-only && $# == 2 ]]; then
  profile_statistics "$2"
  exit 0
fi
native_peer=false
if [[ "${1:-}" == --native-profile-peer && ${PROFILE_TRANSPORT} == hccl && $# -gt 1 ]]; then
  native_peer=true; shift
elif (($#)); then echo '未知参数；使用 --help 查看说明。' >&2; exit 2; fi

[[ -d "$MODEL" ]] || { echo '请设置 MODEL 为可读模型目录。' >&2; exit 2; }
[[ -r "$PLAN" && -f "$PLAN" ]] || { echo '请设置 PLAN 为当前 PP topology JSON。' >&2; exit 2; }
engine_transport=(--pp-transport "$PROFILE_TRANSPORT" --pipeline-parallel-size "$PROFILE_PP_SIZE")
case "$PROFILE_TRANSPORT" in
  gloo)
    [[ -n "$RAY_ADDRESS" ]] || { echo '请设置 RAY_ADDRESS=head_IP:端口。' >&2; exit 2; }
    export RAY_ADDRESS
    if [[ ${PROFILE_VNPU:-0} == 1 || ${PROFILE_LANGUAGE_ONLY:-0} == 1 ]]; then
      engine_transport+=(--language-model-only)
    fi
    ;;
  hccl)
    [[ -n "${PROFILE_MASTER_ADDR:-}" && -n "${PROFILE_MASTER_PORT:-}" ]] ||
      { echo 'HCCL profiling 请用统一启动入口。' >&2; exit 2; }
    native_args=(--distributed-executor-backend mp --nnodes "$PROFILE_NNODES" --node-rank 0
      --master-addr "$PROFILE_MASTER_ADDR" --master-port "$PROFILE_MASTER_PORT")
    engine_transport+=("${native_args[@]}")
    ;;
  *) echo 'PROFILE_TRANSPORT 只能是 gloo 或 hccl。' >&2; exit 2 ;;
esac
[[ "$TRACE_ROOT" == /* ]] || { echo '请设置 TRACE_ROOT 为本地结果目录的绝对路径。' >&2; exit 2; }
[[ -x "$PY" && -f "$PY" ]] || { echo '请设置 PY 为匹配服务环境的 Python 绝对路径。' >&2; exit 2; }
[[ "$PROFILE_COMPUTE_TIMING" == event || "$PROFILE_COMPUTE_TIMING" == host-sync ]] || {
  echo 'PROFILE_COMPUTE_TIMING 只能是 event 或 host-sync。' >&2; exit 2;
}

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=0
# The unified launcher provides the normal API argv, including individual omissions.
# A standalone invocation can supply the same deployment overrides via PROFILE_*.
serving=(--model "$MODEL" --pipeline-parallel-size "$PROFILE_PP_SIZE" --dtype float16
  --enforce-eager --no-async-scheduling --enable-chunked-prefill --no-enable-prefix-caching)
if [[ "$PROFILE_TRANSPORT" == hccl ]]; then
  serving+=("${native_args[@]}" --worker-cls vllm.distributed.hetero_pp.native_worker.Native910BWorker)
fi
if [[ -n "${PROFILE_MAX_MODEL_LEN:-}" ]]; then serving+=(--max-model-len "$PROFILE_MAX_MODEL_LEN"); fi
if [[ -n "${PROFILE_MAX_NUM_BATCHED_TOKENS:-}" ]]; then serving+=(--max-num-batched-tokens "$PROFILE_MAX_NUM_BATCHED_TOKENS"); fi
if [[ -n "${PROFILE_MAX_NUM_SEQS:-}" ]]; then serving+=(--max-num-seqs "$PROFILE_MAX_NUM_SEQS"); fi
if [[ -n "${PROFILE_GPU_MEMORY_UTILIZATION:-}" ]]; then serving+=(--gpu-memory-utilization "$PROFILE_GPU_MEMORY_UTILIZATION"); fi
if [[ -n "${PROFILE_BLOCK_SIZE:-}" ]]; then serving+=(--block-size "$PROFILE_BLOCK_SIZE"); fi
if [[ -n "${PROFILE_NUM_GPU_BLOCKS:-}" ]]; then serving+=(--num-gpu-blocks-override "$PROFILE_NUM_GPU_BLOCKS"); fi
if ! config_output=$("$PY" "$REPO/examples/online_serving/hetero_pp/profile_batching.py" \
  "$PROFILE_TRANSPORT" "${PROFILE_MAX_MODEL_LEN:-512}" "${PROFILE_BLOCK_SIZE:-128}" \
  "${serving[@]}"); then echo "$config_output" >&2; exit 1; fi
resolved=$(sed -n 's/^PP_BATCH_LIMITS //p' <<< "$config_output")
[[ "$resolved" =~ ^[1-9][0-9]*\ [1-9][0-9]*\ [1-9][0-9]*$ ]] || { echo '无法读取服务的组批配置' >&2; exit 2; }
read -r tokens slots blocks <<< "$resolved"
batch_options=(--max-num-batched-tokens "$tokens" --max-num-seqs "$slots" --num-gpu-blocks-override "$blocks")
echo "在线服务组批配置：max_num_batched_tokens=${tokens} max_num_seqs=${slots}；profiling 固定 KV blocks=${blocks}"
if "$native_peer"; then exec "$@" "${batch_options[@]}"; fi
calibration=()
output_tokens=1
width=$((tokens / 64))
if ((slots < width)); then width=$slots; fi
if [[ ${PROFILE_MIXED:-0} == 1 ]]; then
  output_tokens=6
  calibration=(--mixed-shapes --long-prefill-token-threshold "${PROFILE_MIXED_CHUNK:-512}")
elif [[ -n "${PROFILE_CLOSED_LOOP:-}" ]]; then
  [[ -z "${PROFILE_TTFT_CONCURRENCY:-}" && "$PROFILE_CLOSED_LOOP" =~ ^[1-9][0-9]*:[1-9][0-9]*$ ]] || { echo '闭环规划需要独立的 并发数:请求数' >&2; exit 2; }
  IFS=: read -r concurrency requests <<< "$PROFILE_CLOSED_LOOP"
  output_tokens=${PROFILE_OUTPUT_TOKENS:-1}
  if ! [[ "$output_tokens" =~ ^[1-9][0-9]*$ ]] || ((64 + output_tokens > ${PROFILE_MAX_MODEL_LEN:-512})); then
    echo '固定输出长度超出采集上下文' >&2; exit 2
  fi
  if ((concurrency < width)); then width=$concurrency; fi
  if ((requests < width)); then width=$requests; fi
  ((width >= 1)) || { echo '闭环采集需要 token budget 至少为 64' >&2; exit 2; }
  calibration=(--calibration-width "$width" --staggered-calibration)
elif [[ -n "${PROFILE_TTFT_CONCURRENCY:-}" ]]; then
  [[ "$PROFILE_TTFT_CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || { echo '目标并发须为正整数' >&2; exit 2; }
  requests=${PROFILE_TTFT_REQUESTS:-150}
  metric=${PROFILE_TTFT_METRIC:-p90}
  output_tokens=${PROFILE_OUTPUT_TOKENS:-1}
  [[ "$metric" =~ ^(p90|p99|mean)$ && "$requests" =~ ^[1-9][0-9]*$ && "$output_tokens" =~ ^[1-9][0-9]*$ ]] || { echo '无效的 TTFT 指标、请求数或输出长度' >&2; exit 2; }
  ((64 + output_tokens <= ${PROFILE_MAX_MODEL_LEN:-512})) || { echo '固定输出长度超出采集上下文' >&2; exit 2; }
  if ((PROFILE_TTFT_CONCURRENCY < width)); then width=$PROFILE_TTFT_CONCURRENCY; fi
  if ((requests < width)); then width=$requests; fi
  ((width >= 1)) || { echo 'TTFT 采集需要 token budget 至少为 64' >&2; exit 2; }
  calibration=(--calibration-width "$width" --staggered-calibration --ttft-calibration)
elif [[ "$PROFILE_TRANSPORT" == hccl ]] && ((width < 4)); then
  ((width > 0)) || { echo 'HCCL 采集要求一轮能容纳一条 64-token 输入' >&2; exit 2; }
  calibration=(--calibration-width "$width")
fi
# 由 pp-profile 分配本轮 session 和 trace 配置，避免继承旧采集环境。
unset VLLM_PP_STAGE_TRACE VLLM_PP_TRACE_SESSION VLLM_PP_COMPUTE_MODEL VLLM_PP_COMPUTE_TIMING

mkdir -p -- "$TRACE_ROOT"
TRACE=$(mktemp -d "$TRACE_ROOT/edgeshard_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "本轮结果：$TRACE"
echo "日志：$TRACE.log"
echo "计算计时：${PROFILE_COMPUTE_TIMING}（各 stage 一致）"
if [[ -n "${PROFILE_DATASET:-}" ]]; then
  calibration+=(--profile-dataset "$PROFILE_DATASET")
  echo "1/3 采集训练集，输出上限 $output_tokens token"
else
  echo "1/3 采集各 stage 和链路耗时，每请求固定输出 $output_tokens 个 token"
fi
# 日志放在 trace 目录外，保证 collector 启动前目录为空。
"$PY" -m vllm.entrypoints.cli.main pp-profile "$MODEL" \
  --hetero-plan "$PLAN" --trace-dir "$TRACE" --collect-only \
  "${engine_transport[@]}" \
  --compute-model layer-measured --comm-timing ack \
  --compute-timing "$PROFILE_COMPUTE_TIMING" \
  --input-len 64 --output-len "$output_tokens" --num-prompts 4 \
  --num-iters-warmup 8 --num-iters 16 --seed 7 ${calibration[@]+"${calibration[@]}"} \
  --dtype float16 --enforce-eager --no-async-scheduling \
  --max-model-len "${PROFILE_MAX_MODEL_LEN:-512}" \
  "${batch_options[@]}" \
  --block-size "${PROFILE_BLOCK_SIZE:-128}" \
  --gpu-memory-utilization "${PROFILE_GPU_MEMORY_UTILIZATION:-0.5}" \
  --enable-chunked-prefill --no-enable-prefix-caching 2>&1 | tee "$TRACE.log"

echo '2/3 打印 prefill 的 stage 计算、链路交接耗时及有效速率表（不占 NPU）'
profile_statistics "$TRACE" 2>&1 | tee -a "$TRACE.log"

if [[ -n "${PROFILE_CLOSED_LOOP:-}" ]]; then
  echo '3/3 根据批次完成时间补发请求，对候选分层预测平均 TTFT'
  "$PY" -m examples.online_serving.hetero_pp.replan_ttft "$TRACE" "$TRACE" \
    "$PROFILE_CLOSED_LOOP" --closed-loop --prompt-tokens 64 --output-tokens "$output_tokens" 2>&1 | tee -a "$TRACE.log"
  exit 0
fi
if [[ -n "${PROFILE_TTFT_CONCURRENCY:-}" ]]; then
  echo "3/3 用各卡实测分阶段成本逐切分重算组批，按 $metric 排名" | tee -a "$TRACE.log"
  "$PY" -m examples.online_serving.hetero_pp.profile_ttft "$TRACE" \
    --requests "$requests" --concurrency "$PROFILE_TTFT_CONCURRENCY" --objective "$metric" \
    --output "$TRACE/ttft_plan.json" 2>&1 | tee -a "$TRACE.log"
  echo "TTFT 分层结果：$TRACE/ttft_plan.json"
  echo "两种分层回测沿用同一正式部署配置。本轮已核对 --max-num-batched-tokens $tokens --max-num-seqs $slots"
  exit 0
fi
selection=()
result="$TRACE/latency_plan.json"
if [[ ${PROFILE_DEVICE_SELECTION:-0} == 1 ]]; then
  selection=(--device-selection)
  result="$TRACE/device_selection.json"
fi
echo '3/3 仅以 prefill latency 做离线 DP 推荐（不占 NPU）'
"$PY" -m vllm.entrypoints.cli.main pp-profile \
  --hetero-plan "$PLAN" --trace-dir "$TRACE" --pp-transport "$PROFILE_TRANSPORT" \
  --pipeline-parallel-size "$PROFILE_PP_SIZE" \
  --skip-run --objective latency --workload prefill \
  ${selection[@]+"${selection[@]}"} --output-json "$result" 2>&1 | tee -a "$TRACE.log"

echo "采集与规划完成：$TRACE"
if [[ ${PROFILE_DEVICE_SELECTION:-0} == 1 ]]; then
  echo "选卡及分层推荐：$result"
else
  echo "推荐配置：$TRACE/recommended_hetero_plan.json"
fi
echo '推荐方案仍需重新加载、验证输出并测性能；不是已验证的性能最优方案。'
