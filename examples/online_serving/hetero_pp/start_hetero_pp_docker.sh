#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Host entrypoint. Declared node SoCs select images; TorchNPU verifies them inside.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail

# You can fill only these IP suffixes here, or pass --head / --peer below.
IP_PREFIX="${IP_PREFIX:-141.147.135}"
head="${HEAD_IP:-${HEAD_LAST:-}}"
peer="${PEER_IP:-${PEER_LAST:-}}"
head_soc="" peer_soc="" middle="" middle_soc="" transport="" pp_size=4 two_plus_one=false
model="${HOST_MODEL_DIR:-}"
profile_dataset=""
device_selection=false
other_planner=false
log_dir="${HOST_LOG_DIR:-${HOME:?需要 HOME 或 HOST_LOG_DIR}/vllm_hetero_pp_logs}"
image_910b="${IMAGE_910B:-quay.io/ascend/vllm-ascend:v0.23.0-openeuler}"
image_310p="${IMAGE_310P:-quay.io/ascend/vllm-ascend:v0.23.0-310p-openeuler}"
image="${IMAGE:-}"
devices="${HOST_NPU_DEVICES:-}"
ray_port="${RAY_PORT:-16379}" api_port="${SERVICE_PORT:-8000}"
master_port="${MASTER_PORT:-29501}"
layers="${PP_LAYERS:-}"
npu_core_fractions=""
vnpu_fractions="" vnpu_ids="" hbm_bandwidth="" create_vnpus=false
gloo_links=""
interface="" dry_run=false debug_shell=false profile=false verify_overlap=false trace_root=""
forward=()

usage() {
  cat <<'EOF'
各宿主机使用同一入口（不依赖宿主机 npu-smi / TorchNPU）：
  bash start_hetero_pp_docker.sh --head 53 --peer 54 --model /host/model
  bash start_hetero_pp_docker.sh --pp-size 2 --model /host/model --devices 0,1
  bash start_hetero_pp_docker.sh --pp-size 3 --head 63 --middle 55 --peer 53 --model /host/model --devices 0 --npu-core-fractions 1,1/2,1
节点 IP 可填最后一个数字，默认前缀 141.147.135，也可填完整 IPv4。
先在 head 运行，等待时启动其他节点。各宿主机可使用不同的模型目录。
选项：
  --head VALUE         主端 IP 或末段；也可设置 HEAD_LAST / HEAD_IP
  --peer VALUE         另一个节点 IP 或末段；也可设置 PEER_LAST / PEER_IP
  --middle VALUE       PP3 的中间节点；三个地址按 stage 0、1、2 排列，各一张卡
  --gloo-links A,B左,B右,C   四个数据 IPv4；使用此项时 head/middle/peer 填管理 IP
  --pp-size 1|2|3|4      默认 PP4；PP3 用 Gloo；PP2 用 HCCL，省略两端地址表示单机
  --head-soc 910b|310p  head 型号，PP3 默认 310p，其他默认 910b
  --middle-soc 910b|310p  PP3 中间卡型号，默认 910b，末端也默认 910b
  --peer-soc 910b|310p  末端型号：双机 PP4 Gloo 默认 310p，其他默认 910b
  --two-plus-one       双机 Gloo PP3 部署，head 两卡、peer 一卡。单卡用 --pp-size 1
  --transport gloo|hccl PP3/PP4 默认 gloo + Ray；PP2 默认 hccl，原生 mp 仅支持 910B
  --model DIR          本机完整模型目录，挂载到容器 /workspace/model
  --log-dir DIR        宿主机可读日志根目录，默认 $HOME/vllm_hetero_pp_logs
  --devices 0,1        宿主机本地卡号；三机 PP3 或双机 PP2 每端传一个卡号
  --interface NAME     默认按到对端的路由自动识别
  --image IMAGE        覆盖本机镜像；也可分别设置 IMAGE_910B / IMAGE_310P
  --name NAME          本机容器名，默认 hetero-pp-head / hetero-pp-worker
  --ray-port PORT      默认 16379，两端一致；其他 Ray/Gloo 端口仍动态分配
  --master-port PORT   HCCL/mp 主端端口，默认 29501，两边一致；不启动 Ray
  --api-port PORT      默认 8000；gloo 在 head 回环监听，hccl 在所有网卡监听
  --layers LIST        每个 stage 一个层数；双机 910B→310P 默认 18,18,6,6，其他组合均分
  --vnpu-fractions LIST   910B4-1 Gloo，按全局 stage 顺序，例如 1/2,1/4
  --vnpu-ids LIST         已分配给自己的本机虚拟卡 ID，只列虚拟卡，按 --devices 顺序
  双机四卡混用示例：--vnpu-fractions 1,1,1/2,1 --npu-core-fractions 1,1,1,1/4
  同时传 --simulate-hbm-bandwidth，第三项使用未限核整卡的带宽。
  --create-vnpus          仅在指定空闲整卡上创建临时实例，退出时回收
  --simulate-hbm-bandwidth FULL,HALF,QUARTER  实测 GB/s，按小批的权重读量补时
  --npu-core-fractions LIST
                       每个 stage 一个核心比例，例如三机 PP3 用 1,1/2,1
  --profile           Gloo 或 HCCL：head 采集/打印统计/生成 DP，不启动 API
  --profile-mixed-chunk 0|512    混合采样每请求分块上限，0 表示仅约束整批
  --profile-mixed      与 --profile 同用，Gloo 采集大批、混合批和解码批
  --device-selection  与 --profile 同用，按 prefill latency 联合选卡和分层
  --replan-devices DIR  用已有采样离线选卡，可附 --link-ms 0,2,3.5 和 --return-ms 0,0.2,0.3
  --profile-dataset FILE   训练 JSONL，使用原生对话模板，TTFT 输出上限默认 1024
  --profile-ttft C    按并发 C 回放候选分层，默认优化 P90 TTFT
  --ttft-metric p90|p99|mean  --profile-requests N（默认 150） --output-tokens N（默认 1）
  --profile-closed-loop C:N [--output-tokens N]
                       采集 32 条预热及 64 条正式请求，按目标并发和总请求数预测分层
  --replan-ttft DIR C:N [C:N ...]
    加 --closed-loop 根据完成时间补发并重新组批，可选 --prompt-tokens、--output-tokens、
    --search-budget 和 --host-timing FILE。--request-lengths FILE 按发送顺序指定每条请求长度。
    TTFT 重算可用 --mixed-trace DIR 补充相同环境下实测的混合批。
    加 --explain-batches 导出推荐分层的预测组批表。
    加 --calibration-table FILE 用参考服务的组批和返回时刻校准各批型耗时。
    --exact-model 使用下界剪枝直到证明模型最优；与 --search-budget 互斥。
                       放在第一个参数，只在 head 上用已有 trace 离线重算。例如：
    bash start_hetero_pp_docker.sh --replan-ttft /路径/edgeshard_本轮 12:150 96:300 48:600
                       每组为 并发数:总请求数，可附 --image、--python、--log-dir 或 --dry-run
  --verify-overlap    仅 Gloo 在线：head 自动验证 Stage 0/1 NPU 批次重叠
  --async-scheduling / --no-async-scheduling
  --enable-chunked-prefill / --no-enable-chunked-prefill
                       可选，显式设定 HCCL 普通服务的调度与 chunked prefill
  --model-runner-v1    HCCL 回测使用与采集一致的 V1 runner
  --seed N            HCCL 普通服务的模型随机种子
  --expected-checkpoint-sha256 SHA
                       HCCL 回测所使用的 checkpoint 内容 SHA256
  --trace-root DIR    可选，本机结果目录；不需要共享，默认随本轮日志保存
                       head 通过 worker RPC 收回并校验 peer 记录
  --profile-timeout N profiling 全流程上限秒数，默认 3600
  --profile-compute-timing event|host-sync
                       host-sync 对每个 stage 逐层同步计时；三机 PP3 含 310P 时默认启用
  --block-size N / --num-gpu-blocks-override N
                       profiling 默认 block size 128，块数按上下文和服务的序列上限确定
  --startup-timeout N  转发到容器内启动入口
  --max-model-len N / --max-num-batched-tokens N / --max-num-seqs N
  --gpu-memory-utilization N / --cann-env PATH / --python PATH
                       可选，转发给容器内入口；路径是容器内路径
                       profiling 和普通服务的两个组批上限均沿用在线 API 的配置
  --chat-template codellama-instruct / PATH
                       内置 CodeLlama-Instruct 模板或容器内文件路径；省略沿用 tokenizer
  --dry-run            只显示命令，不启动 Docker，不初始化 NPU
  --shell              只进 Bash，不启动服务/预检，不创建实验日志目录
                       无需 --model；型号参数选择镜像，IP 参数选择角色/网卡
                       两种角色都禁用 seccomp 过滤，覆盖镜像 ENTRYPOINT
                       退出保留容器，可用 docker start -ai 容器名再次进入
EOF
}
die() { echo "错误：$*" >&2; exit 2; }
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$script_dir/../../.." && pwd)"

if [[ ${1:-} == --replan-ttft || ${1:-} == --replan-devices ]]; then
  [[ -n ${2:-} && $2 != -* ]] || die "$1 需要已有的 edgeshard_... 采样目录"
  replan=ttft
  if [[ $1 == --replan-devices ]]; then replan=devices; fi
  # The collection container may own this directory with mode 0700. Docker's
  # bind mount and the offline reader check it under the original image user.
  trace="$2"
  [[ "$trace" == /* ]] || trace="$(pwd -P)/$trace"
  shift 2
  scenarios=()
  replan_args=()
  host_mount=()
  lengths_mount=()
  calibration_mount=()
  mixed_mount=()
  interpreter=python
  while (($#)); do
    if [[ $replan == devices ]]; then
      case "$1" in
        --link-ms|--return-ms)
          [[ -n ${2:-} && $2 != -* ]] || die "$1 缺少参数"
          replan_args+=("$1" "$2"); shift 2; continue ;;
        --dry-run|--image|--python|--log-dir) ;;
        *) die "--replan-devices 不支持 $1" ;;
      esac
    fi
    case "$1" in
      --dry-run) dry_run=true ;;
      --closed-loop|--explain-batches|--exact-model|--fit-dispatch) replan_args+=("$1") ;;
      --ttft-metric)
        [[ ${2:-} =~ ^(p90|p99|mean)$ ]] || die "$1 需要 p90、p99 或 mean"
        replan_args+=("$1" "$2"); shift ;;
      --mixed-trace)
        [[ -n ${2:-} && $2 != -* && $2 != *,* ]] || die "$1 需要补充采样目录"
        mixed="$2"
        [[ "$mixed" == /* ]] || mixed="$(pwd -P)/$mixed"
        mixed_mount=(--mount "type=bind,src=$mixed,dst=/work/ttft_supplement/trace,readonly")
        # Preserve optional per-link byte factors for compatibility checks.
        for path in "$trace" "$mixed"; do
          receipt="$(dirname -- "$path")/wire_verified.json"
          [[ -f "$receipt" ]] || continue
          dst="$receipt"
          [[ "$path" != "$mixed" ]] || dst=/work/ttft_supplement/wire_verified.json
          mixed_mount+=(--mount "type=bind,src=$receipt,dst=$dst,readonly")
        done
        replan_args+=("$1" /work/ttft_supplement/trace); shift ;;
      --output-tokens|--prompt-tokens|--search-budget)
        [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || die "$1 需要正整数"
        replan_args+=("$1" "$2")
        shift ;;
      --host-timing|--request-lengths|--calibration-table)
        [[ -f ${2:-} && $2 != *,* ]] || die "$1 需要可读的 JSON 文件路径"
        host_file="$2"
        [[ "$host_file" == /* ]] || host_file="$(pwd -P)/$host_file"
        if [[ "$1" == --host-timing ]]; then
          dst=/work/host_timing.json
          host_mount=(--mount "type=bind,src=$host_file,dst=$dst,readonly")
        elif [[ "$1" == --calibration-table ]]; then
          dst=/work/calibration_table.json
          calibration_mount=(--mount "type=bind,src=$host_file,dst=$dst,readonly")
        else
          dst=/work/request_lengths.json
          lengths_mount=(--mount "type=bind,src=$host_file,dst=$dst,readonly")
        fi
        replan_args+=("$1" "$dst")
        shift ;;
      --image|--python|--log-dir)
        [[ -n ${2:-} && $2 != -* ]] || die "$1 缺少参数"
        case "$1" in
          --image) image="$2" ;; --python) interpreter="$2" ;; --log-dir) log_dir="$2" ;;
        esac
        shift ;;
      *)
        [[ $1 =~ ^[1-9][0-9]*:[1-9][0-9]*$ ]] || die "需要 并发数:总请求数，例如 96:300，收到 $1"
        scenarios+=("$1") ;;
    esac
    shift
  done
  [[ $replan == devices || -n "${scenarios[*]-}" ]] || die '至少指定一组 并发数:总请求数，例如 96:300'
  [[ "$log_dir" == /* ]] || log_dir="$(pwd -P)/$log_dir"
  [[ "$repo$trace$log_dir" != *,* ]] || die 'Docker 挂载路径不能含逗号'
  image="${image:-$image_910b}"
  [[ "$image" != -* ]] || die '无效镜像名'
  result="$log_dir/${replan}_replan_preview"
  if ! "$dry_run"; then
    (umask 077; mkdir -p -- "$log_dir")
    result="$(mktemp -d "$log_dir/${replan}_replan_XXXXXX")"
    echo "宿主机结果目录：$result"
  fi
  command=(docker run --rm --network none
    -e HOME=/tmp -e TORCH_DEVICE_BACKEND_AUTOLOAD=0
    --mount "type=bind,src=$repo,dst=/work/vllm,readonly" -w /work/vllm
    --mount "type=bind,src=$trace,dst=$trace,readonly"
    --mount "type=bind,src=$result,dst=/work/${replan}_results"
    ${host_mount[@]+"${host_mount[@]}"}
    ${lengths_mount[@]+"${lengths_mount[@]}"}
    ${calibration_mount[@]+"${calibration_mount[@]}"}
    ${mixed_mount[@]+"${mixed_mount[@]}"}
    --entrypoint "$interpreter" "$image" -m "examples.online_serving.hetero_pp.replan_$replan"
    "$trace" "/work/${replan}_results" ${scenarios[@]+"${scenarios[@]}"} ${replan_args[@]+"${replan_args[@]}"})
  if "$dry_run"; then printf '%q ' "${command[@]}"; echo; exit 0; fi
  exec "${command[@]}"
fi

name="${CONTAINER_NAME:-}"
while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --dry-run) dry_run=true; shift ;;
    --shell) debug_shell=true; shift ;;
    --gloo-links)
      (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || die '--gloo-links 缺少数据 IP'
      gloo_links="$2"; shift 2 ;;
    --two-plus-one) two_plus_one=true; forward+=("$1"); shift ;;
    --profile-mixed-chunk)
      [[ ${2:-} =~ ^(0|512)$ ]] || die '--profile-mixed-chunk 需要 0 或 512'
      forward+=("$1" "$2"); shift 2 ;;
    --profile-mixed) forward+=("$1"); shift ;;
    --profile) profile=true; shift ;;
    --device-selection) device_selection=true; forward+=("$1"); shift ;;
    --create-vnpus) create_vnpus=true; shift ;;
    --vnpu-fractions|--vnpu-ids|--simulate-hbm-bandwidth)
      [[ -n "${2:-}" && "$2" != -* ]] || die "$1 缺少参数"
      case "$1" in
        --vnpu-fractions) vnpu_fractions=$2 ;;
        --vnpu-ids) vnpu_ids=$2 ;;
        --simulate-hbm-bandwidth) hbm_bandwidth=$2 ;;
      esac
      shift 2 ;;
    --profile-dataset)
      [[ -f "${2:-}" && -r "$2" && "$2" != *,* ]] || die '--profile-dataset 需要可读 JSONL'
      profile_dataset="$(cd -- "$(dirname -- "$2")" && pwd -P)/$(basename -- "$2")"
      forward+=("--profile-dataset" "/work/pp_training.jsonl"); shift 2 ;;
    --profile-closed-loop)
      other_planner=true
      [[ ${2:-} =~ ^[1-9][0-9]*:[1-9][0-9]*$ ]] || die '--profile-closed-loop 需要 并发数:请求数'
      profile=true; forward+=("$1" "$2"); shift 2 ;;
    --ttft-metric)
      [[ ${2:-} =~ ^(p90|p99|mean)$ ]] || die "$1 需要 p90、p99 或 mean"
      forward+=("$1" "$2"); shift 2 ;;
    --profile-requests|--output-tokens)
      [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || die "$1 需要正整数"
      forward+=("$1" "$2"); shift 2 ;;
    --profile-ttft)
      other_planner=true
      [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || die '--profile-ttft 需要正整数并发数'
      profile=true; forward+=("--profile-ttft" "$2"); shift 2 ;;
    --verify-overlap) verify_overlap=true; shift ;;
    --async-scheduling|--no-async-scheduling|--enable-chunked-prefill|--no-enable-chunked-prefill|--model-runner-v1)
      forward+=("$1"); shift ;;
    --head|--middle|--peer|--head-soc|--middle-soc|--peer-soc|--pp-size|--transport|--model|--log-dir|--devices|--interface|--image|--name|--ray-port|--master-port|--api-port|--layers|--npu-core-fractions|--startup-timeout|--max-model-len|--max-num-batched-tokens|--max-num-seqs|--gpu-memory-utilization|--cann-env|--python|--chat-template|--trace-root|--profile-timeout|--profile-compute-timing|--block-size|--num-gpu-blocks-override|--seed|--expected-checkpoint-sha256)
      (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || die "$1 缺少参数"
      case "$1" in
        --pp-size) pp_size="$2" ;;
        --middle) middle="$2" ;; --middle-soc) middle_soc="$2" ;;
        --head) head="$2" ;; --peer) peer="$2" ;; --model) model="$2" ;;
        --head-soc) head_soc="$2" ;; --peer-soc) peer_soc="$2" ;;
        --transport) transport="$2" ;; --master-port) master_port="$2" ;;
        --log-dir) log_dir="$2" ;;
        --devices) devices="$2" ;; --interface) interface="$2" ;;
        --image) image="$2" ;; --name) name="$2" ;;
        --ray-port) ray_port="$2" ;; --api-port) api_port="$2" ;;
        --layers) layers="$2" ;; --trace-root) trace_root="$2" ;;
        --npu-core-fractions) npu_core_fractions="$2" ;;
        *) forward+=("$1" "$2") ;;
      esac
      shift 2 ;;
    *) die "未知参数：$1；使用 --help 查看" ;;
  esac
done

normalize_soc() {
  case "$1" in
    910b|910B) echo 910b ;;
    310p|310P) echo 310p ;;
    *) die 'SoC 参数只能是 910b 或 310p' ;;
  esac
}
[[ "$pp_size" =~ ^[1234]$ ]] || die '--pp-size 只能是 1、2、3 或 4'
if [[ "$pp_size" == 1 ]] && { "$profile" || [[ -n "$peer" ]]; }; then
  die '单卡仅支持本机 910B 部署'
fi
if [[ -n "$gloo_links" ]]; then
  [[ "$pp_size" == 3 && "${transport:-gloo}" == gloo ]] || die '--gloo-links 仅用于三机 Gloo PP3'
  [[ "$gloo_links" =~ ^[^,]+,[^,]+,[^,]+,[^,]+$ ]] || die '--gloo-links 需要 A、B左、B右、C 四个 IPv4'
  forward+=(--gloo-links "$gloo_links")
fi
if "$two_plus_one"; then
  [[ "$pp_size" == 3 && "${transport:-gloo}" == gloo && -z "$middle$middle_soc$gloo_links" && "$profile" == false ]] ||
    die '--two-plus-one 仅用于双机 Gloo PP3 部署'
  peer_soc="${peer_soc:-910b}"
elif [[ "$pp_size" == 3 ]]; then
  [[ -n "$middle" ]] || die '三机 PP3 需要 --middle'
  [[ "${transport:-gloo}" == gloo ]] || die '三机 PP3 使用 Gloo'
  head_soc="${head_soc:-310p}" middle_soc="$(normalize_soc "${middle_soc:-910b}")"
  peer_soc="${peer_soc:-910b}"
elif [[ -n "$middle" || -n "$middle_soc" ]]; then
  die '--middle 和 --middle-soc 仅用于三机 PP3'
fi
head_soc="$(normalize_soc "${head_soc:-910b}")"
hybrid_pp4=false
if [[ "$pp_size" == 4 && "$vnpu_fractions" == 1,1,1/2,1 &&
      "$npu_core_fractions" == 1,1,1,1/4 && -n "$hbm_bandwidth" ]]; then
  hybrid_pp4=true
fi
if [[ -n "$vnpu_fractions" ]]; then
  if [[ "$pp_size" == 3 ]]; then
    [[ "$profile" == true && "$two_plus_one" == false && "$head_soc" == 910b &&
       "$middle_soc" == 910b && "$peer_soc" == 310p && "$vnpu_fractions" == 1,1/2,1 ]] ||
      die '三机 vNPU 仅支持 910B、半卡 910B、310P 的 Gloo profiling'
  else
    [[ "$pp_size" =~ ^(2|4)$ && "$head_soc" == 910b && "$peer_soc" != 310p ]] ||
      die '双卡和四卡 vNPU 仅支持 910B'
  fi
  [[ "${transport:-gloo}" == gloo && "$debug_shell" == false &&
     ( -z "$npu_core_fractions" || "$hybrid_pp4" == true ) && -n "$devices" ]] ||
    die '请使用 Gloo、显式 --devices 和独立的 vNPU、CANN stage，不能使用 --shell'
  [[ "$vnpu_fractions" =~ ^(1|1/2|1/4)(,(1|1/2|1/4))+$ && "$vnpu_fractions" == */* ]] ||
    die '--vnpu-fractions 只接受 1、1/2、1/4，至少一个 vNPU'
  IFS=, read -r -a ratios <<< "$vnpu_fractions"
  [[ "${#ratios[@]}" == "$pp_size" ]] || die '--vnpu-fractions 需要每个 stage 一个比例'
  if [[ "$hybrid_pp4" == false && ( "$pp_size" == 4 || -z "$peer" ) ]]; then
    for ((j=0; j<pp_size; j+=2)); do
      if [[ "${ratios[j]}" == 1 && "${ratios[j+1]}" != 1 ||
            "${ratios[j]}" != 1 && "${ratios[j+1]}" == 1 ]]; then
        die '同一台机器不能同时挂载整卡与 vNPU'
      fi
    done
  fi
  transport=gloo peer_soc="${peer_soc:-910b}"
  forward+=(--vnpu-fractions "$vnpu_fractions")
elif [[ -n "$vnpu_ids" || "$create_vnpus" == true ]]; then
  die '请先指定 --vnpu-fractions'
fi
if [[ -n "$hbm_bandwidth" ]]; then
  if [[ -z "$vnpu_fractions" ]]; then
    [[ "${transport:-gloo}" == gloo && "$head_soc" == 910b &&
       "$npu_core_fractions" =~ ^(1|1/2|1/4)(,(1|1/2|1/4))+$ &&
       "$npu_core_fractions" == */* ]] || die '整卡 HBM 补时需要 Gloo 和 910B 限核'
    IFS=, read -r -a ratios <<< "$npu_core_fractions"
    [[ "${#ratios[@]}" == "$pp_size" ]] || die '请按 stage 数设置限核比例'
    if [[ "$pp_size" == 3 ]]; then
      [[ "$two_plus_one" == false && "$middle_soc" == 910b && "$peer_soc" == 310p &&
         "$npu_core_fractions" == 1,1/2,1 ]] || die 'PP3 补时只支持中间 910B 半核'
    else
      peer_soc="${peer_soc:-910b}"
      [[ "$pp_size" =~ ^(2|4)$ && "$peer_soc" == 910b ]] || die '补时需两端 910B'
    fi
    transport=gloo
  fi
  if ! [[ "$other_planner" == false && "$hbm_bandwidth" =~ ^[0-9]+([.][0-9]+)?(,[0-9]+([.][0-9]+)?){2}$ ]] ||
    ! awk -F, '$1>0 && $2>0 && $3>0 {ok=1} END {exit !ok}' <<< "$hbm_bandwidth"; then
    die 'HBM 补时需要三个正数，仅支持服务或普通 --profile'
  fi
  forward+=(--simulate-hbm-bandwidth "$hbm_bandwidth")
fi
single_node=false
if [[ "$pp_size" == 1 || "$pp_size" == 2 ]]; then
  transport="${transport:-hccl}"
  [[ "$transport" == hccl || -n "$vnpu_fractions$hbm_bandwidth" ]] || die "PP$pp_size 使用原生 HCCL"
  if [[ -z "$peer" ]]; then single_node=true; fi
else
  transport="${transport:-gloo}"
fi
[[ "$transport" == gloo || "$transport" == hccl ]] || die '--transport 只能是 gloo 或 hccl'
if [[ -z "$peer_soc" ]]; then
  if [[ "$transport" == hccl ]]; then peer_soc=910b; else peer_soc=310p; fi
fi
peer_soc="$(normalize_soc "$peer_soc")"
[[ -z "$vnpu_fractions" || "$peer_soc" == 910b || "$pp_size" == 3 ]] || die 'vNPU 只支持 910B'
if [[ -n "$npu_core_fractions" ]]; then
  if "$debug_shell"; then
    die '--npu-core-fractions 需要服务或 profiling，不能和 --shell 一起用'
  fi
  forward+=(--npu-core-fractions "$npu_core_fractions")
fi
if "$verify_overlap"; then
  [[ "$pp_size" != 3 ]] || die '--verify-overlap 需要 stage0/1 位于同一台机器'
  if [[ "$transport" != gloo ]] || "$profile" || "$debug_shell"; then
    die '--verify-overlap 仅用于 Gloo 在线验证'
  fi
  forward+=(--verify-overlap)
fi
if [[ "$transport" == hccl ]]; then
  [[ "$head_soc" == 910b && "$peer_soc" == 910b ]] || die 'HCCL 只支持两边 910B；异构请用 gloo'
fi

if "$device_selection" && { ! "$profile" || "$other_planner"; }; then
  die '--device-selection 仅与普通 --profile 同用'
fi
if "$profile"; then
  "$debug_shell" && die '--profile 和 --shell 不能同时使用'
  if [[ -n "$trace_root" ]]; then
    [[ "$trace_root" == /* && -d "$trace_root" && -w "$trace_root" && -x "$trace_root" ]] ||
      die '--trace-root 需要已有、可写的本地目录绝对路径'
    trace_root="$(cd -- "$trace_root" && pwd -P)"
    [[ "$trace_root" != *,* ]] || die '本地结果目录路径不能含逗号'
  fi
elif [[ -n "$trace_root" ]]; then
  die '--trace-root 仅用于 --profile'
fi

expand_ip() {
  local value="$1" part result="" parts=()
  [[ "$value" != "" ]] || die "需要填写 --head 和 --peer 的 IP/末段"
  if [[ "$value" =~ ^[0-9]{1,3}$ ]]; then value="$IP_PREFIX.$value"; fi
  [[ "$value" =~ ^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$ ]] || die "无效 IPv4：$value"
  IFS=. read -r -a parts <<< "$value"
  for part in "${parts[@]}"; do
    ((10#$part <= 255)) || die "无效 IPv4：$value"
    result+="${result:+.}$((10#$part))"
  done
  [[ "${parts[0]}" != 127 && "$result" != 0.0.0.0 ]] || die "不能使用回环或未指定地址"
  echo "$result"
}
if "$single_node"; then
  if [[ -n "$head" ]]; then head="$(expand_ip "$head")"; fi
else
  head="$(expand_ip "$head")"
  peer="$(expand_ip "$peer")"
  [[ "$head" != "$peer" ]] || die "head 和 peer 不能相同"
  if [[ -n "$middle" ]]; then
    middle="$(expand_ip "$middle")"
    [[ "$middle" != "$head" && "$middle" != "$peer" ]] || die '三机 PP3 需要三个不同的 IP'
  fi
fi
coordination_port="$ray_port"
if [[ "$transport" == hccl ]]; then coordination_port="$master_port"; fi
for port in "$coordination_port" "$api_port"; do
  if ! [[ "$port" =~ ^[1-9][0-9]{3,4}$ ]] || ((port < 1024 || port > 65535)); then
    die "端口需在 1024..65535"
  fi
done
if ! "$single_node"; then
  [[ "$coordination_port" != "$api_port" ]] || die "主端通信和 API 不能使用同一端口"
fi
if [[ -n "$layers" ]]; then
  [[ "$layers" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || die "layers 需要逗号分隔的正整数"
  IFS=, read -r -a counts <<< "$layers"
  [[ "${#counts[@]}" == "$pp_size" ]] || die "layers 需要 $pp_size 个层数"
fi
if ! "$debug_shell"; then
  [[ -d "$model" ]] || die "模型目录不存在：$model"
  model="$(cd -- "$model" && pwd -P)"
fi
[[ "$repo" != *,* && "$model" != *,* ]] || die "Docker bind mount 路径不能含逗号"

command -v ip >/dev/null || die "需要 ip 命令识别本机 IPv4/路由；与 npu-smi 无关"
addresses="$(ip -o -4 addr show)" || die "无法查询本机 IPv4"
owns_head=false owns_peer=false owns_middle=false
while read -r _ nic family cidr _; do
  [[ "$family" == inet ]] || continue
  address="${cidr%/*}"
  nic="${nic%%@*}"
  if "$single_node" && [[ "$nic" != lo && "$address" != 127.* &&
        ( -z "$interface" || "$interface" == "$nic" ) &&
        ( -z "$head" || "$head" == "$address" ) ]]; then
    head="$address" interface="$nic"
    owns_head=true
    break
  fi
  if "$single_node"; then continue; fi
  if [[ "$address" == "$head" ]]; then owns_head=true; fi
  if [[ "$address" == "$peer" ]]; then owns_peer=true; fi
  if [[ "$address" == "$middle" ]]; then owns_middle=true; fi
done <<< "$addresses"
if "$owns_head" && ! "$owns_peer" && ! "$owns_middle"; then
  role=head local_ip="$head" target="${middle:-$peer}" local_soc="$head_soc"
elif "$owns_middle" && ! "$owns_head" && ! "$owns_peer"; then
  role=worker local_ip="$middle" target="$head" local_soc="$middle_soc"
elif "$owns_peer" && ! "$owns_head" && ! "$owns_middle"; then
  role=worker local_ip="$peer" target="$head" local_soc="$peer_soc"
else
  die "本机必须且只能拥有配置节点中的一个 IP（head/peer，PP3 另含 middle）"
fi
local_count=1
if [[ "$pp_size" == 4 ]] || { [[ "$pp_size" == 2 ]] && "$single_node"; } ||
   { "$two_plus_one" && "$owns_head"; }; then
  local_count=2
fi
if [[ "$local_count" == 1 ]]; then
  devices="${devices:-0}"
  [[ "$devices" =~ ^(0|[1-9][0-9]*)$ ]] || die "PP$pp_size 每端需要一个设备号"
else
  devices="${devices:-0,1}"
  [[ "$devices" =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ]] || die "devices 需为两个设备号，例如 0,1"
  [[ "${devices%,*}" != "${devices#*,}" ]] || die "两张卡设备号不能相同"
fi
IFS=, read -r -a local_devices <<< "$devices"
if [[ "$local_soc" == 910b ]]; then
  image="${image:-$image_910b}"
else
  image="${image:-$image_310p}"
fi
[[ -n "$image" && "$image" != -* ]] || die "无效镜像名"
if [[ -z "$interface" ]]; then
  route="$(ip -4 route get "$target" from "$local_ip")" || die "无法查找到对端的路由"
  read -r -a words <<< "$route"
  for ((i=0; i+1<${#words[@]}; i++)); do
    if [[ "${words[i]}" == dev ]]; then interface="${words[i+1]}"; break; fi
  done
fi
valid_interface=false
while read -r _ nic family cidr _; do
  if [[ "${nic%%@*}" == "$interface" && "$family" == inet && "${cidr%/*}" == "$local_ip" ]]; then
    valid_interface=true
  fi
done <<< "$addresses"
"$valid_interface" && [[ "$interface" != lo ]] || die "所选网卡不拥有本机 IP：$interface / $local_ip"

if "$debug_shell"; then
  name="${name:-hetero-pp-debug-${role}-$(date +%Y%m%d_%H%M%S)-$$}"
  command=(docker run --name "$name" --net=host --shm-size=1g
    --security-opt seccomp=unconfined -i)
  if [[ -t 0 && -t 1 ]]; then command+=(-t); fi
else
if [[ "$log_dir" != /* ]]; then log_dir="$(pwd -P)/$log_dir"; fi
[[ "$log_dir" != *,* ]] || die "日志 bind mount 路径不能含逗号"
if "$dry_run"; then
  run_dir="$log_dir/preview-$role"
else
  # The invoking host user owns these private parents, even when Docker is root.
  (umask 077; mkdir -p -- "$log_dir") || die "无法创建日志目录；用 --log-dir 指定你自己的可写路径"
  log_dir="$(cd -- "$log_dir" && pwd -P)"
  [[ -w "$log_dir" && -x "$log_dir" ]] || die "日志目录不可写/不可进入：$log_dir"
  run_dir="$(umask 077; mktemp -d "$log_dir/hetero_pp_${role}_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
fi
name="${name:-hetero-pp-$role}"
command=(docker run --rm --name "$name" --net=host --shm-size=1g)
if [[ "$local_soc" == 310p ]]; then command+=(--security-opt seccomp=unconfined); fi
if [[ -t 0 && -t 1 ]]; then command+=(-it); fi
fi
if [[ -n "$vnpu_fractions" ]]; then
  source "$script_dir/vnpu.sh"
  vnpu_devices
else
  for device in "${local_devices[@]}"; do
    command+=(--device "/dev/davinci$device")
  done
fi
command+=(--device /dev/davinci_manager --device /dev/hisi_hdc)
# Some 310P installations do not expose this node; never create a substitute.
if [[ -c /dev/devmm_svm ]]; then command+=(--device /dev/devmm_svm); fi
for path in /usr/local/dcmi /usr/local/Ascend/driver/lib64 \
  /usr/local/Ascend/driver/version.info /etc/ascend_install.info; do
  command+=(--mount "type=bind,src=$path,dst=$path,readonly")
done
command+=(--mount "type=bind,src=$repo,dst=/work/vllm" -w /work/vllm
  -e "GLOO_SOCKET_IFNAME=$interface" -e "VLLM_HOST_IP=$local_ip")
if [[ "$transport" == hccl ]]; then
  command+=(-e "HCCL_IF_IP=$local_ip" -e "TP_SOCKET_IFNAME=$interface")
fi
if "$debug_shell"; then
  command+=(--entrypoint /bin/bash "$image")
else
command+=(--mount "type=bind,src=$run_dir,dst=/work/hetero_logs"
  --mount "type=bind,src=$model,dst=/workspace/model,readonly"
  -e "HETERO_PP_ROLE=$role" -e "HETERO_PP_TRANSPORT=$transport")
if [[ -n "$profile_dataset" ]]; then
  "$profile" || die '--profile-dataset 需要 --profile 或 --profile-ttft'
  command+=(--mount "type=bind,src=$profile_dataset,dst=/work/pp_training.jsonl,readonly")
fi
if "$profile" && [[ -n "$trace_root" ]]; then
  command+=(--mount "type=bind,src=$trace_root,dst=/work/hetero_profiles"
    -e HETERO_PP_MODE=profile)
fi
# Retain the image's entrypoint so custom image initialization is not bypassed.
# Expanded only in the container. A joined worker must keep PID 1 alive for Ray.
# shellcheck disable=SC2016
command+=("$image" /bin/bash -c '
set -u
umask 022
if [[ "$HETERO_PP_ROLE" == head || "$HETERO_PP_TRANSPORT" == hccl ]]; then
  exec bash /work/vllm/examples/online_serving/hetero_pp/start_hetero_pp.sh "$@"
fi
bash /work/vllm/examples/online_serving/hetero_pp/start_hetero_pp.sh "$@"
status=$?
if ((status != 0)); then exit "$status"; fi
echo "peer Ray 已加入；保持此容器运行。head 完成本轮服务/采集后 Ctrl+C 停止本容器。"
trap "exit 0" INT TERM HUP
while true; do sleep 5 & wait $!; done
' hetero-pp --head "$head" --model /workspace/model
  --head-soc "$head_soc" --peer-soc "$peer_soc"
  --transport "$transport" --master-port "$master_port"
  --node-ip "$local_ip" --interface "$interface"
  --ray-port "$ray_port" --api-port "$api_port" --output /work/hetero_logs/start)
if ! "$single_node"; then command+=(--peer "$peer"); fi
if [[ "$pp_size" != 4 ]]; then command+=(--pp-size "$pp_size"); fi
if [[ -n "$middle" ]]; then command+=(--middle "$middle" --middle-soc "$middle_soc"); fi
if [[ -n "$layers" ]]; then command+=(--layers "$layers"); fi
if "$profile"; then
  profile_root=/work/hetero_logs/profiles
  if [[ -n "$trace_root" ]]; then profile_root=/work/hetero_profiles; fi
  command+=(--profile --trace-root "$profile_root")
fi
# Bash 3 treats an empty array as unset under nounset.
if [[ -n "${forward[*]-}" ]]; then command+=("${forward[@]}"); fi
fi
if "$dry_run"; then
  printf '%q ' "${command[@]}"
  echo
  exit 0
fi
command -v docker >/dev/null || die "找不到 docker 命令"
echo "本机角色=$role，型号=$local_soc，传输=$transport，IP=$local_ip，网卡=$interface，镜像=$image" >&2
if "$debug_shell"; then
  echo "只进 Bash：跳过镜像入口/自动环境初始化、NPU 预检、Ray 和模型启动；不挂载模型或实验日志。" >&2
  echo "调试容器禁用 seccomp 过滤；退出后保留，可用 docker start -ai $name 再次进入。" >&2
  echo "另开终端进入：docker exec -it $name /bin/bash" >&2
else
echo "选择镜像依据节点型号配置；容器内将校验 ${#local_devices[@]} 张 NPU 的型号及初始化。" >&2
if [[ "$transport" == hccl ]]; then
  echo "原生 HCCL/mp，主端端口=$master_port，API端口=$api_port；需跨机 HCCL 网络可用。" >&2
else
  echo "Ray端口=$ray_port，API端口=$api_port；不删除已有容器、不重新设置 NPU 可见性。" >&2
fi
echo "宿主机本轮日志：$run_dir/start；目录和日志文件将允许宿主机用户读取。" >&2
fi
if "$create_vnpus"; then
  # Keep the launcher alive so its EXIT trap can verify and release owned IDs.
  "${command[@]}"
else
  exec "${command[@]}"
fi
