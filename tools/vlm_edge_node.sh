#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Run only in a fresh, private run directory created by vlm_edgeshard.py.
set -euo pipefail
# Avoid locale-dependent parsing of shell variables next to Chinese punctuation.
export LC_ALL=C
action=$1 host=$2 mode=$3
run=$(basename "$PWD")
[[ $run =~ ^vlm-[a-f0-9]{12}$ ]] || exit 2
if [[ -f pp3.json ]]; then
  [[ $host =~ ^(53|55|63)$ && ($mode == triple || ($mode == local && $host == 55)) ]] || exit 2
else
  [[ $host =~ ^(53|55)$ && $mode =~ ^(local|pair)$ ]] || exit 2
fi
head=53
if [[ $mode == local ]]; then head=$host; fi
entry=examples/online_serving/hetero_pp
data="$PWD/$entry/data/mixed_v2"
name="$run-$mode-$host"
client="$run-eval"
image=quay.io/ascend/vllm-ascend:v0.23.0-openeuler
model=/ssd1/models/Qwen2-VL-7B-Instruct
if [[ $host == 55 ]]; then model=/home/models/Qwen2-VL-7B-Instruct; fi
pp=2 transport=hccl
head_ip="141.147.135.$head" peer_ip=141.147.135.55
if [[ -f pp3.json ]]; then
  pp=3 transport=gloo head=55 head_ip=141.147.135.55 peer_ip=141.147.135.63
  model=/home/models/Qwen2.5-7B-Instruct
  if [[ $host == 53 ]]; then model=/ssd1/models/Qwen2.5-7B-Instruct; fi
  if [[ $host == 63 ]]; then image=quay.io/ascend/vllm-ascend:v0.23.0-310p-openeuler; fi
elif [[ -f pp4.json ]]; then
  pp=4
  model="${model%/*}/CodeLlama-34b-Instruct-hf"
  if [[ ! -r "$model/config.json" ]]; then
    for candidate in /ssd1/models/[Cc]ode[Ll]lama*34*[Ii]nstruct* /home/models/[Cc]ode[Ll]lama*34*[Ii]nstruct*; do
      if [[ -r "$candidate/config.json" ]]; then model=$candidate; break; fi
    done
  fi
  if grep -q '"transport": "gloo"' pp4.json; then transport=gloo; fi
fi
cann_profile=false
if [[ -f cann_profile ]]; then
  [[ $(cat cann_profile) == "$mode" && ! -f vnpu_profile &&
     ( ($pp == 2 && ($mode == pair || ($mode == local && $host == 55))) ||
       ($pp == 3 && $mode == triple) ) ]] || exit 2
  model="${model%/*}/Qwen2-VL-7B-Instruct"
  cann_profile=true transport=gloo
fi
slo=false
if [[ -f slo_qwen ]]; then
  [[ -f bench.conf && ($mode == local || $(cat slo_qwen) == "$mode") ]] || exit 2
  slo=true transport=gloo
fi
virtual_profile=false
if [[ -f vnpu_profile ]]; then
  [[ ($slo == true && $mode == local && $host == "$head") ||
      ( $(cat vnpu_profile) == "$mode" && ( ($pp == 2 && $mode == pair) ||
        ($pp == 3 && $mode == triple) ) ) ]] || exit 2
  model="${model%/*}/Qwen2-VL-7B-Instruct"
  virtual_profile=true transport=gloo
fi
api=18087 master=29687
if [[ -f pair.ports ]]; then
  read -r api master <pair.ports
  case "$api $master" in
    '18087 29687'|'18187 29787'|'18287 29887'|'18387 29987') ;;
    *) exit 2 ;;
  esac
fi
context=4096 budget=8192 blocks=3072 extra=0
training="$data/train_600.jsonl"
sample="$PWD/eval_150.jsonl"
train_sha=ed0892a24dced589001e29201679dfd188c0f31468ed07d3f020d3a6dbcdc3da
eval_sha=a5144ae3562c1b0ff1351bb5c2c68002b392a69b49e375dbc5e77fd7b9e21bb8
if [[ -f bench.conf && $action =~ ^(serve|profile|ttft|prepare|rank|bench)$ ]]; then
  read -r budget extra train_sha eval_sha <bench.conf
  [[ $budget =~ ^(512|768|1024|1536|2048|2304|2560|3072|3584|4096|8192|16384)$ && $extra =~ ^(0|2048)$ ]] || exit 2
  [[ $train_sha =~ ^[0-9a-f]{64}$ && $eval_sha =~ ^[0-9a-f]{64}$ ]] || exit 2
  context=4608 blocks=3456
  if "$slo"; then context=8192; fi
  if [[ $pp == 4 ]] && grep -Eq '"max_output_tokens": 256[,}]' pp4.json; then
    context=8192
  fi
  training="$PWD/train_bench.jsonl"
  sample="$PWD/eval_bench.jsonl"
  printf '%s  %s\n' "$train_sha" "$training" "$eval_sha" "$sample" | sha256sum -c --status -
  if [[ $pp -ge 3 && $slo == false && $action =~ ^(prepare|bench)$ ]]; then
    sample="$PWD/llama_eval.jsonl"
    read -r eval_sha <llama.sha256
    echo "$eval_sha  $sample" | sha256sum -c --status -
  fi
fi
device_inventory() {
  if [[ $host == 53 && ($pp == 4 || $cann_profile == true) && $transport == gloo ]] &&
      ! command -v npu-smi >/dev/null && declare -F pp4_dsmi_inventory >/dev/null; then
    pp4_dsmi_inventory
    return
  fi
  if [[ $host != 63 ]]; then
    timeout 15s npu-smi info
    return
  fi
  # On 310P, device 7 can be chip 1 of board 32800. The process table
  # identifies the board and chip, never the /dev/davinci device number.
  timeout -k 3s 65s npu-smi info | awk -F '|' '
    {print}
    /NPU +Chip/ && /Process id/ {tab=1; next}
    NF >= 5 {
      for(i=2;i<=4;i++) {
        gsub(/^ +| +$/, "", $i)
        gsub(/ +/, " ", $i)
      }
      if (tab) {
        if ($2 ~ /^[0-9]+ [0-9]+$/ && $3 ~ /^[0-9]+$/) busy[$2]=1
        else if ($2 !~ /^No running processes found/) bad=1
      } else if ($2 ~ /^[0-9]+ 310P[0-9]*$/) {
        split($2, a, " "); board=a[1]; ok=($3=="OK")
      } else if (board!="" && $2 ~ /^[0-9]+ [0-7]$/ && $3 ~ /:/) {
        split($2, a, " "); key=board " " a[1]; id=a[2]
        if (++seen[id]>1) bad=1
        if (ok && $4 ~ /^0 [0-9]+ *\/ *[0-9]+$/) {
          sub(/^0 /, "", $4); split($4, mem, "/")
          if (mem[1]+0 < 2048 && mem[2]+0 >= 16000) candidate[id]=key
        }
        board=""
      }
    }
    END {
      if (bad || !tab) exit 4
      for (id in candidate)
        if (!(candidate[id] in busy)) print "PP3_IDLE_DEVICE " id
    }'
}

is_idle() {
  if [[ $host == 53 && ($pp == 4 || $cann_profile == true) && $transport == gloo ]] &&
      ! command -v npu-smi >/dev/null && declare -F pp4_dsmi_inventory >/dev/null; then
    grep -Fxq "PP4_DSMI_PROBE $1"
  elif [[ $host == 63 ]]; then
    grep -Fxq "PP3_IDLE_DEVICE $1"
  else
    grep -Eq "No running processes found in NPU $1([^0-9]|$)"
  fi
}

pp4_network() {
  local addr nic speed other control
  if [[ $transport == gloo ]]; then
    ip -o -4 address show | awk '{print $2, $4}' >&2
    read -r nic addr < <(ip -o -4 address show | awk '$4 ~ /^192\.168\.23\.(28|29)\// {split($4,x,"/"); print $2,x[1]}')
    nic=${nic%%@*}
    speed=$(cat "/sys/class/net/$nic/speed")
    echo "PP4 interface $nic speed=$speed address=$addr" >&2
    [[ $speed == 25000 ]] || exit 3
    [[ $nic == enp61s0f3 ]] || exit 3
    case "$host/$addr" in
      53/192.168.23.28) other=192.168.23.29 ;;
      55/192.168.23.29) other=192.168.23.28 ;;
      *) exit 3 ;;
    esac
    # Ray has connections in both directions, including local listeners.
    # Keep its node addresses on the existing management network.
    control=$(ip -o -4 address show | awk -v ip="141.147.135.$host" '
      {split($4,a,"/"); if(a[1]==ip) print $2}')
    [[ -n $control && $control != *$'\n'* ]] || exit 3
    ip -4 route get "$other" from "$addr" >&2
    ip -4 route get "$other" from "$addr" oif "$nic" >&2
    echo "PP4 control=$control data=$nic" >&2
    net_args=(--interface "${control%%@*}" --ray-port "$((api+2500))")
  fi
}

pp4_build_pin() {
  # Compile in the same image, in the private job directory. Only 55 uses
  # this library. No host routes, device permissions or image changes.
  mkdir -m 700 pp4-net
  # shellcheck disable=SC2016
  timeout 45s docker run --rm -i --network none --pull=never --cap-drop ALL \
    --security-opt no-new-privileges --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$PWD/pp4-net,dst=/out" --entrypoint /bin/bash \
    "$image" -ec 'cc=$(command -v gcc || command -v cc || command -v clang)
      "$cc" -O2 -fPIC -shared -Wall -Werror -x c - -ldl -o /out/pin.so' <<'PIN_C'
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <string.h>
#include <sys/socket.h>

// Gloo initiates from the higher IPv4 address (.29). Restrict the
// interface selection to that one peer. Leave local TCP and Ray alone.
static int data_peer(const struct sockaddr *a, socklen_t len) {
    const unsigned char peer[] = {192, 168, 23, 28};
    if (!a || len < sizeof(sa_family_t)) return 0;
    if (a->sa_family == AF_INET && len >= sizeof(struct sockaddr_in))
        return !memcmp(&((const struct sockaddr_in *)a)->sin_addr, peer, 4);
    if (a->sa_family == AF_INET6 && len >= sizeof(struct sockaddr_in6)) {
        const struct in6_addr *v = &((const struct sockaddr_in6 *)a)->sin6_addr;
        return IN6_IS_ADDR_V4MAPPED(v) && !memcmp(v->s6_addr + 12, peer, 4);
    }
    return 0;
}

int connect(int fd, const struct sockaddr *a, socklen_t len) {
    int (*next)(int, const struct sockaddr *, socklen_t) = dlsym(RTLD_NEXT, "connect");
    if (!next) { errno = ENOSYS; return -1; }
    if (data_peer(a, len)) {
        int type;
        socklen_t size = sizeof(type);
        if (getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &size)) return -1;
        if (type == SOCK_STREAM) {
            static const char nic[] = "enp61s0f3";
            char current[32] = {0};
            size = sizeof(current);
            if (getsockopt(fd, SOL_SOCKET, SO_BINDTODEVICE, current, &size)) return -1;
            if (!size || !current[0]) {
                if (setsockopt(fd, SOL_SOCKET, SO_BINDTODEVICE, nic, sizeof(nic)))
                    return -1;
            } else if (strcmp(current, nic)) {
                errno = EINVAL;
                return -1;
            }
        }
    }
    return next(fd, a, len);
}
PIN_C
  sha256sum pp4-net/pin.so
}

if [[ $action == pp4-network-only && $mode == pair ]]; then
  # Run from a fresh empty directory. No models, drivers, or NPU devices
  # are mounted in either of the containers used by this check.
  trap 'rm -f -- pp4-net/pin.so; rmdir pp4-net 2>/dev/null || :; cd ..; rmdir "$run" || :' EXIT
  pp=4 transport=gloo api=18187
  pp4_network
  if [[ $host == 53 ]]; then
    for p in /usr/local/bin/npu-smi /usr/local/Ascend/driver/version.info \
        /usr/local/dcmi /usr/local/Ascend/driver/lib64; do
      ls -ld "$p" || :
    done
    timeout 8s find /usr/local/Ascend/driver /usr/local/dcmi /usr/local/bin \
      /usr/local/sbin /usr/bin /usr/sbin -maxdepth 4 \
      \( -name 'npu-smi*' -o -name 'version.info*' -o -name 'libdcmi.so*' \) \
      -exec ls -ld {} + 2>/dev/null || :
    if ! command -v npu-smi >/dev/null; then
      # Look for an installed vendor tool. Never run a discovered binary
      # or expose accelerator devices during this network-only check.
      echo 'Device management files on 53'
      timeout 10s find /usr/local/Ascend /opt/Ascend /opt/huawei \
        /usr/local/dcmi /usr/lib64 /usr/lib/aarch64-linux-gnu /usr/local/lib \
        -maxdepth 6 \( -type f -o -type l \) \
        \( -name 'npu-smi*' -o -name 'libdcmi.so*' -o -name 'libascend_hal.so*' \
           -o -name 'libdrvdsmi_host.so*' -o -name 'ascend-dmi' \) \
        -exec ls -ld {} + 2>/dev/null | head -60 || :
      ldconfig -p 2>/dev/null | grep -E 'lib(dcmi|ascend_hal|drvdsmi_host)\.so' || :
      echo 'Device management files in the serving image'
      timeout 20s docker run --rm --pull=never --network none --read-only \
        --cap-drop ALL --security-opt no-new-privileges \
        --user "$(id -u):$(id -g)" --entrypoint /bin/bash "$image" -c '
          command -v npu-smi || :
          find /usr /opt -xdev \( -type f -o -type l \) \
            \( -name "npu-smi*" -o -name "libdcmi.so*" \) \
            -exec ls -ld {} + 2>/dev/null | head -30
          echo Image-check-finished' || :
    fi
  else
    pp4_build_pin
  fi
  action=pp4-gloo-probe
fi

case "$action" in
  pp3-retire-idle)
    [[ $pp == 3 && $mode == triple && $host == 63 && $# == 4 && $4 =~ ^[0-9a-f]{64}$ ]] || exit 2
    ip -o -4 addr show | grep -F ' 141.147.135.63/' >/dev/null
    info=$(device_inventory)
    is_idle 7 <<< "$info" || { echo "Device 7 is busy or unknown"; exit 4; }
    fmt='{{.Id}} {{.Name}} {{.State.Pid}} {{.State.Running}} {{.HostConfig.Privileged}}{{range .HostConfig.Devices}} {{.PathOnHost}}{{end}}'
    snapshot=$(timeout 6s docker inspect --format "$fmt" hetero-pp-worker)
    read -r cid cname pid running privileged nodes <<< "$snapshot"
    [[ $cid =~ ^[0-9a-f]{64}$ && $pid =~ ^[1-9][0-9]*$ && $cname == /hetero-pp-worker ]]
    [[ $running == true && $privileged == false && " $nodes " == *" /dev/davinci7 "* ]]
    pin=$(printf '%s' "${cid:0:12}:$pid" | sha256sum | cut -d ' ' -f1)
    [[ $pin == "$4" ]] || { echo "Previous worker identity changed"; exit 4; }
    processes=$(timeout 6s docker top "$cid" -eo pid,comm)
    echo "$snapshot"
    echo "$processes"
    awk -v root="$pid" '
        NR == 1 && $1 == "PID" { next }
        $1 == root && $2 == "bash" && NF == 2 { found=1; next }
        $1 ~ /^[0-9]+$/ && $2 == "sleep" && NF == 2 { next }
        { unknown=1 }
        END { exit !(found && !unknown) }
    ' <<< "$processes" || { echo "Worker is not idle"; exit 4; }
    [[ $(timeout 6s docker inspect --format "$fmt" "$cid") == "$snapshot" ]]
    timeout 32s docker stop --time 18 "$cid"
    active=$(timeout 6s docker ps -q --no-trunc --filter "id=$cid")
    [[ -z $active ]]
    echo PP3_PREVIOUS_PEER_STOPPED
    ;;
  pp3-info)
    [[ $pp == 3 && $mode == triple ]] || exit 2
    if "$virtual_profile" || "$cann_profile"; then
      grep -q Qwen2VLForConditionalGeneration "$model/config.json"
    else
      grep -q Qwen2ForCausalLM "$model/config.json"
    fi
    grep -Eq '"num_hidden_layers"[[:space:]]*:[[:space:]]*28[ ,}]' "$model/config.json"
    sha256sum "$model/config.json"
    docker image inspect --format '{{.Id}}' "$image"
    if [[ $host == 55 ]]; then pp4_build_pin; fi
    ;;
  pp4-info)
    [[ ($pp == 4 || $virtual_profile == true || $cann_profile == true) && $mode == pair ]] || exit 2
    echo "PP$pp model $model"
    [[ -r "$model/config.json" ]] || { echo "Missing config.json for PP$pp" >&2; exit 3; }
    pp4_network 2>&1
    if [[ $transport == gloo && $host == 55 ]]; then pp4_build_pin; fi
    if [[ $host == 53 ]]; then echo "$head_ip"; else echo "$peer_ip"; fi
    ;;
  pp3-link|pp4-gloo-probe)
    opts=(--network host --pull=never)
    rank=0 edge=0 nic=enp61s0f3 store=141.147.135.53
    if [[ $action == pp3-link ]]; then
      [[ $pp == 3 && $mode == triple ]] || exit 2
      edge=$4
      case "$edge/$host" in
        0/53|0/55) ;;
        1/53) nic=enp61s0f0 ;;
        1/63)
          # The 310P host runs a Docker CLI predating run --pull. Pin the
          # local image ID instead, so the check cannot fetch a new tag.
          nic=enp189s0f2 rank=1
          image=$(docker image inspect --format '{{.Id}}' "$image")
          [[ $image =~ ^sha256:[a-f0-9]{64}$ ]]
          # Match the existing 310P launcher for thread creation in Gloo.
          # This CPU-only probe still has no NPU, volumes or capabilities.
          opts=(--network host --security-opt seccomp=unconfined)
          ;;
        *) exit 2 ;;
      esac
      echo "$host NIC=$nic speed=$(cat "/sys/class/net/$nic/speed")"
      [[ $(cat "/sys/class/net/$nic/speed") == 25000 ]]
    else
      [[ ($pp == 4 || $virtual_profile == true || $cann_profile == true) && $mode == pair && $transport == gloo ]] || exit 2
    fi
    if [[ $host == 55 ]]; then
      rank=1
      opts+=(--mount "type=bind,src=$PWD/pp4-net,dst=/pin,readonly" -e LD_PRELOAD=/pin/pin.so)
    fi
    timeout -k 5s 80s docker run -i --rm \
      --cap-drop ALL --security-opt no-new-privileges --user "$(id -u):$(id -g)" \
      -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e GLOO_SOCKET_IFNAME="$nic" \
      -e OMP_NUM_THREADS=1 "${opts[@]}" --entrypoint python "$image" \
      -u - "$rank" "$store" "$((api+2501+edge))" "$edge" "$pp" <<'PROBE'
import os, socket, sys, torch
import torch.distributed as dist
from datetime import timedelta
rank = int(sys.argv[1])
dist.init_process_group("gloo", rank=rank, world_size=2,
    init_method=f"tcp://{sys.argv[2]}:{sys.argv[3]}", timeout=timedelta(seconds=45))
try:
    x = torch.tensor([rank + 1])
    dist.all_reduce(x)
    assert x.item() == 3
    ips = [["192.168.23.28", "192.168.23.29"],
           ["192.168.24.25", "192.168.24.35"]][int(sys.argv[4])]
    local, peer = ips[rank], ips[1-rank]
    paths = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            with socket.fromfd(int(fd), socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.getsockopt(socket.SOL_SOCKET, socket.SO_DOMAIN) != socket.AF_INET:
                    continue
                if s.getpeername()[0] != peer or s.getsockname()[0] != local:
                    continue
                device = s.getsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, 32)
                paths.append(device.rstrip(b"\0").decode())
        except OSError:
            pass
    print("Gloo all_reduce", local, peer, "devices", paths, "sum", x.item())
    if not paths or (rank and sys.argv[4] == "0" and set(paths) != {"enp61s0f3"}):
        raise RuntimeError("Unverified PP4 data interface")
    dist.barrier()
    print("PP3_GLOO_OK" if sys.argv[5] == "3" else "PP4_GLOO_OK")
finally:
    dist.destroy_process_group()
PROBE
    ;;
  pp4-input|pp3-input)
    [[ $pp == 4 && $host == 53 && $mode == pair || $pp == 3 && $host == 55 && ($mode == triple || $mode == local) ]] || exit 2
    timeout 300s docker run -i --rm --network none \
      -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e HF_HUB_OFFLINE=1 \
      --mount "type=bind,src=$model,dst=/model,readonly" \
      --mount "type=bind,src=$PWD,dst=/run_data,readonly" \
      --workdir /run_data --entrypoint python "$image" - "$entry" >llama_eval.jsonl <<'PY'
import hashlib
import json
import sys
from pathlib import Path
from jinja2 import Template
from tokenizers import Tokenizer

# Render the exact one-turn template. No model initialization or network access.
tok = Tokenizer.from_file("/model/tokenizer.json")
triple = Path("pp3.json").exists()
if triple:
    template = Template(Path("pp3_chat.jinja").read_text())
else:
    template = Template((Path(sys.argv[1]) / "codellama_instruct.jinja").read_text())
config = json.loads(Path("pp3.json" if triple else "pp4.json").read_bytes())
targets = config["lengths"]
uniform = not triple and config.get("max_output_tokens") == 80
hybrid = not triple and config.get("max_output_tokens") == 256
if hybrid:
    frozen = json.dumps(targets, separators=(",", ":")).encode()
    if hashlib.sha256(frozen).hexdigest() not in {
        "18da0197df630af432291530a41665469915567ee94a10202f3e136f2d95c1f7",
        "d2b0b07c9a4d2a1127a8a5259bd8d45746257eafaea87e2db1cd24b8eddaa0f3",
        "0a4cc264ea4c9b54c0205033971bce86cc01afe3bbc286684a8085353624290c",
        "2b7407219691f670d6d5a33c2ea69588f9ea018e3f710f78aced141467cfd1fc",
        "6e2cde0292c38c96df6fab1a35284590cdccf6cb35318e39b5d89c665e6aa187",
        "391685b9ae9f0e26c99a82aca13ea4b57c330b69de49066fba20843bcbcf3bc0",
    }:
        raise ValueError("Unexpected hybrid input lengths")
elif uniform:
    frozen = json.dumps(targets, separators=(",", ":")).encode()
    if hashlib.sha256(frozen).hexdigest() != "9d95fdab04edb89385fa4617181427bb947fdf16e91ec606b30f38c81112c8b4":
        raise ValueError("Unexpected shared PP4 lengths")
elif len(targets) != 150 or targets.count(4096) != 22 or sum(targets) != 99011:
    raise ValueError("Unexpected PP4 schedule")

def size(text):
    rendered = template.render(messages=[{"role":"user", "content":text}],
                               add_generation_prompt=triple, bos_token="<s>", eos_token="</s>")
    return len(tok.encode(rendered, add_special_tokens=False).ids)

def fit(text, target, pos):
    # Preserve complete characters when a new tokenizer expands a question.
    text = text.strip()
    original = size(text)
    if original > target:
        if uniform or hybrid:
            raise ValueError(f"Would truncate original question at {pos}")
        left, right = 1, len(text)
        while left < right:
            mid = (left + right + 1) // 2
            if size(text[:mid].rstrip()) > target:
                right = mid - 1
            else:
                left = mid
        text = text[:left].rstrip()
    # Include sample-specific padding to avoid identical prefixes.
    gap = target - size(text)
    for delta in (0, -1, 1, -2, 2):
        n = gap + delta
        if n < 0:
            continue
        suffix = "".join(" " + chr(97+(pos+7*j)%26) for j in range(n))
        if size(text + suffix) == target:
            return text + suffix, original
    raise ValueError(f"Cannot match input length at {pos}")

rows = Path("eval_bench.jsonl" if triple else "eval_150.jsonl").read_bytes().splitlines()
for pos, (line, target) in enumerate(zip(rows,targets,strict=True)):
    row = json.loads(line)
    if triple:
        q = row["question"]
        original = size(q)
        if original != target:
            raise ValueError(f"PP3 row {pos} has {original} tokens, expected {target}")
    else:
        q, original = fit(row["question"], target, pos)
    digest = hashlib.sha256(q.encode()).hexdigest()
    print(json.dumps(dict(id=row["id"],question=q,original=original,target=target)))
    print("INPUT",pos,row["id"],original,target,digest,file=sys.stderr)
PY
    sha256sum llama_eval.jsonl | cut -d ' ' -f1 >llama.sha256
    read -r sha <llama.sha256
    expected=99011
    if [[ $pp == 4 ]] && grep -Eq '"max_output_tokens": 80[,}]' pp4.json; then
      expected=75812
    elif [[ $pp == 4 ]] && grep -Eq '"max_output_tokens": 256[,}]' pp4.json; then
      expected=0  # The worker checks the pinned total and file hash.
    fi
    awk -F '"original": |, "target": ' '{if(NF!=3) exit 3; total+=$3; short+=($2+0>$3+0); pad+=($2+0<$3+0)}
      END{if(NR!=150 || (expected && total!=expected)) exit 4; printf "{\"total\":%d,\"trimmed\":%d,\"padded\":%d,\"sha256\":\"%s\"}\n",total,short,pad,sha}' sha="$sha" expected="$expected" llama_eval.jsonl
    ;;
  wait-ports)
    # The launcher probes with bind() without SO_REUSEADDR. A listener-only
    # check misses TIME_WAIT left behind by the previous service.
    [[ $host == "$head" ]] || exit 2
    filter="sport = :$api"
    if [[ $mode != local ]]; then
      filter+=" or sport = :$master"
      # The Gloo launcher also binds a separate Ray GCS port. It can
      # outlive the API socket when a second cut reuses the same lane.
      if [[ $transport == gloo ]]; then filter+=" or sport = :$((api+2500))"; fi
    elif "$slo"; then
      # The local vNPU launcher passes --ray-port "$master".
      filter+=" or sport = :$master"
    fi
    for ((i=0; i<=40; i++)); do
      sockets=$(ss -H -tan "$filter")
      [[ -n "$sockets" ]] || exit 0
      if ((i == 0 || i == 40)); then
        echo "Waiting for head TCP ports ($filter), attempt $i/40" >&2
        awk '{print $1, $4}' <<<"$sockets" | sort | uniq -c >&2
      fi
      if ((i < 40)); then sleep 3; fi
    done
    echo "Experiment port still in use after 120s. Nothing started." >&2
    exit 5
    ;;
  check)
    ip -o -4 addr show | grep -F " 141.147.135.$host/" >/dev/null
    if [[ $pp == 4 ]]; then
      echo "CodeLlama path $model"
      grep -q LlamaForCausalLM "$model/config.json" &&
        grep -Eq '"num_hidden_layers"[[:space:]]*:[[:space:]]*48[ ,}]' "$model/config.json" || exit 3
    elif [[ $pp == 3 && $virtual_profile == false && $cann_profile == false ]]; then
      grep -q Qwen2ForCausalLM "$model/config.json" || exit 3
    else
      [[ -r "$model/config.json" ]] && grep -q Qwen2VLForConditionalGeneration "$model/config.json" || exit 3
    fi
    docker image inspect --format '{{.Id}}' "$image"
    device_inventory
    ;;
  links)
    # Read-only. Reject a missing process table, unknown status, or residual HBM.
    [[ $mode == pair && $4 =~ ^[0-7](,[0-7])*$ ]] || exit 2
    info=$(timeout 15s npu-smi info)
    tool=$(command -v hccn_tool || true)
    if [[ -z $tool ]]; then tool=/usr/local/Ascend/driver/tools/hccn_tool; fi
    if [[ ! -x $tool ]]; then echo "No link query tool"; exit 0; fi
    for card in ${4//,/ }; do
      grep -Eq "No running processes found in NPU $card([^0-9]|$)" <<< "$info" || continue
      awk -F'|' -v card="$card" '
        $2 ~ "^[[:space:]]*" card "[[:space:]]+910B" && $3 ~ /OK/ {
          if (getline > 0 && match($0, /[0-9]+ *\/ *[0-9]+ *[|] *$/)) {
            split(substr($0,RSTART), hbm, "/")
            if (hbm[1]+0 < 8192 && hbm[2]+0 >= 60000) found = 1
          }
        }
        END { exit !found }
      ' <<< "$info" || continue
      if line=$(timeout 6s "$tool" -i "$card" -link -g 2>&1); then
        if grep -Eiq '^[[:space:]]*link[[:space:]_]*status[[:space:]]*[:=][[:space:]]*up[[:space:]]*$' <<< "$line"; then
          echo "AVAILABLE $card"
          continue
        fi
      fi
      echo "No confirmed link on $card"
    done
    ;;
  probe)
    card=$4
    [[ $card =~ ^[0-7]$ ]]
    info=$(device_inventory)
    if ! is_idle "$card" <<< "$info"; then
      echo "NPU $card no longer idle"; exit 4
    fi
    if [[ $host == 55 && $pp == 4 && $transport == gloo ]] || "$virtual_profile" || "$cann_profile" || "$slo"; then
      for ((vid=100+16*card; vid<=115+16*card; vid++)); do
        [[ ! -e /dev/vdavinci$vid ]] || { echo "Existing vNPU on $card"; exit 4; }
      done
    fi
    probe_name="$name-probe-$card"
    opts=(--rm --name "$probe_name" --net=host --shm-size=1g
          --device "/dev/davinci$card" --device /dev/davinci_manager --device /dev/hisi_hdc)
    if [[ -c /dev/devmm_svm ]]; then opts+=(--device /dev/devmm_svm); fi
    if [[ $host == 53 && ($pp == 4 || $cann_profile == true) && $transport == gloo ]] &&
        grep -Fxq "PP4_DSMI_PROBE $card" <<< "$info"; then
      opts+=(-e PP4_REQUIRE_FREE_HBM=1)
    fi
    chip=ascend910b
    if [[ $host == 63 ]]; then chip=ascend310p; opts+=(--security-opt seccomp=unconfined); fi
    for path in /usr/local/dcmi /usr/local/Ascend/driver/lib64 \
        /usr/local/Ascend/driver/version.info /etc/ascend_install.info; do
      opts+=(--mount "type=bind,src=$path,dst=$path,readonly")
    done
    # Test only a single idle physical device with the serving image.
    # This process exits before the model container can start.
    if timeout -k 8s 90s docker run "${opts[@]}" "$image" python -c '
import sys, torch, torch_npu
count = torch.npu.device_count()
if count != 1:
    if sys.argv[1] == "ascend310p":
        import ctypes as ct, os, glob
        print("310P device nodes", sorted(glob.glob("/dev/davinci*")), flush=True)
        for key in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
            print(key, os.getenv(key), flush=True)
        try:
            n = ct.c_uint()
            ret = ct.CDLL("libascend_hal.so").drvGetDevNum(ct.byref(n))
            print("drvGetDevNum", ret, n.value, flush=True)
        except Exception as err:
            print("HAL error", err, flush=True)
        try:
            node = "/dev/davinci" + sys.argv[2]
            os.close(os.open(node, os.O_RDWR | os.O_CLOEXEC))
            print(node, "open OK", flush=True)
        except OSError as err:
            print("open error", err, flush=True)
        try:
            import acl
            ret = acl.init()
            print("acl.init", ret, flush=True)
            if ret == 0:
                print("acl devices", acl.rt.get_device_count(), flush=True)
            print("acl diagnostic", acl.get_recent_err_msg()[-1200:], flush=True)
        except Exception as err:
            print("ACL error", err, flush=True)
    raise RuntimeError(f"Unexpected NPU visibility: {count}")
torch.npu.set_device(0)
import os
if os.getenv("PP4_REQUIRE_FREE_HBM") == "1":
    free, total = torch.npu.mem_get_info(0)
    print("PP4 HBM free/total", free, total, flush=True)
    if free < 56 * 1024**3 or total < 60 * 1024**3:
        raise RuntimeError("Expected an unused full device")
if not torch.npu.get_device_name(0).lower().startswith(sys.argv[1]):
    raise RuntimeError("Unexpected chip type")
value = torch.tensor([2], dtype=torch.float16, device="npu") + 3
torch.npu.synchronize()
if value.item() != 5:
    raise RuntimeError("NPU compute mismatch")
print("NPU_OPEN_OK")' "$chip" "$card" 2>&1; then
      exit 0
    else
      rc=$?
      if [[ $rc == 124 || $rc == 137 ]]; then
        timeout 30s docker stop --time 15 "$probe_name" || true
        exit 8
      fi
      if ((rc >= 125 && rc <= 127)); then exit 9; fi
      exit 4
    fi
    ;;
  profile|ttft|serve)
    cards=$4 layers=$5
    fractions=${NPU_CORE_FRACTIONS:-1/7,1/14}
    net_args=()
    active_pp=$pp
    if "$cann_profile"; then
      [[ $action == profile && ! -f bench.conf && -z ${VNPU55:-} ]] || exit 2
      if [[ $mode == local ]]; then
        [[ $layers == 14,14 && $cards =~ ^[0-7],[0-7]$ &&
           ${cards:0:1} != "${cards:2:1}" && $fractions == 1/2,1/4 ]] || exit 2
        net_args=(--head-soc 910b --peer-soc 910b --ray-port "$((api+2500))")
      elif [[ $mode == pair ]]; then
        [[ $layers == 14,14 && $cards =~ ^[0-7]$ && $fractions == 1/2,1/4 ]] || exit 2
        pp4_network
        net_args+=(--peer "$peer_ip" --head-soc 910b --peer-soc 910b)
      else
        [[ $layers == 10,9,9 && $cards =~ ^[0-7]$ && $fractions == 1,1/2,1 ]] || exit 2
        net_args=(--head-soc 910b --middle 141.147.135.53 --middle-soc 910b
                  --peer "$peer_ip" --peer-soc 310p --ray-port "$((api+2500))"
                  --gloo-links "192.168.23.29,192.168.23.28,192.168.24.25,192.168.24.35")
      fi
    elif "$virtual_profile"; then
      [[ $cards =~ ^[0-7]$ && -z ${NPU_CORE_FRACTIONS:-}${VNPU55:-} &&
         ( ($action == profile && ! -f bench.conf) ||
           ($slo == true && $action == serve && $context == 8192) ) ]] || exit 2
      if [[ $pp == 2 ]]; then
        [[ $layers == 14,14 || ($slo == true && ($layers == 19,9 || $layers == 27,1)) ]] || exit 2
        ratios=1/2,1/4
        pp4_network
        net_args+=(--peer "$peer_ip" --head-soc 910b --peer-soc 910b)
      else
        [[ $layers == 10,9,9 || ($slo == true && ($layers == 16,9,3 || $layers == 26,1,1)) ]] || exit 2
        ratios=1,1/2,1
        net_args=(--head-soc 910b --middle 141.147.135.53 --middle-soc 910b
                  --peer "$peer_ip" --peer-soc 310p --ray-port "$((api+2500))"
                  --gloo-links "192.168.23.29,192.168.23.28,192.168.24.25,192.168.24.35")
      fi
    elif [[ $action == serve && $mode == local && $layers == 28 ]]; then
      [[ $cards =~ ^[0-7]$ && ( ($pp == 2 && $fractions == 1/7) ||
         ($pp == 3 && $host == 55 && $fractions == 1) ) ]] || exit 2
      active_pp=1 transport=hccl
    elif [[ $pp == 4 && $layers == 17,17,14 && $action == serve ]]; then
      [[ $mode == pair && $transport == gloo && $fractions == 1,1,1/3 &&
         ( ($host == 53 && $cards =~ ^[0-7],[0-7]$) ||
           ($host == 55 && $cards =~ ^[0-7]$) ) ]] || exit 2
      active_pp=3
      pp4_network
      net_args+=(--two-plus-one)
    elif [[ $pp == 3 ]]; then
      [[ $mode == triple && $cards =~ ^[0-7]$ && $layers =~ ^[0-9]+,[0-9]+,[0-9]+$ ]]
      [[ $fractions == 1,1/6,1 && $action != ttft ]]
      net_args=(--head-soc 910b --middle 141.147.135.53 --middle-soc 910b
                --peer "$peer_ip" --peer-soc 310p --ray-port "$((api+2500))"
                --gloo-links "192.168.23.29,192.168.23.28,192.168.24.25,192.168.24.35")
    elif [[ $pp == 4 ]]; then
      [[ $mode == pair && $cards =~ ^[0-7],[0-7]$ && $layers =~ ^[0-9]+(,[0-9]+){3}$ ]]
      if [[ $fractions == 1,1,1,1/4 && $action == serve ]]; then
        [[ $transport == gloo && -z ${VNPU55:-} && $budget =~ ^(1024|2048|4096|8192)$ && $context == 8192 &&
           ($layers == 12,12,12,12 || $layers == 18,16,9,5 || $layers == 20,26,1,1) ]] || exit 2
      elif [[ $fractions == 1,1,1/2,1/4 || $fractions == 1,1,1,1/4 ]]; then
        [[ $transport == gloo && -z ${VNPU55:-} && $action == profile &&
           $layers == 12,12,12,12 && $budget == 4096 && $context == 4608 ]] || exit 2
      elif [[ -n ${VNPU55:-} ]]; then
        [[ $transport == gloo && $context == 4608 &&
           ($budget == 16384 || $budget == 4096 || ($budget == 8192 && $action == serve)) ]] || exit 2
        case "$action:$layers" in
          profile:16,16,11,5|profile:17,16,11,4|profile:17,17,10,4) ;;
          serve:17,16,11,4|serve:18,17,9,4|serve:21,25,1,1) ;;
          *) exit 2 ;;
        esac
      else
        [[ "$transport:$fractions" == hccl:1,1,1/4,1/8 || "$transport:$fractions" == gloo:1,1,1/3,1/6 ]]
      fi
      pp4_network
    else
      case "$fractions" in
        1/7,1/14|1/4,1/14|1/6,1/14) ;;
        *) exit 2 ;;
      esac
      [[ $cards =~ ^[0-7](,[0-7])?$ && $layers =~ ^[0-9]+,[0-9]+$ ]]
    fi
    if [[ $host == "$head" ]]; then
      listeners=$(ss -H -ltn "sport = :$api or sport = :$master")
      [[ -z "$listeners" ]] || { echo "Experiment port in use" >&2; exit 5; }
    fi
    info=$(device_inventory)
    for i in ${cards//,/ }; do
      if ! is_idle "$i" <<< "$info"; then
        echo "NPU $i is busy or its state is unknown" >&2; exit 4
      fi
    done
    dir="$PWD/results/$mode/$action-${layers//,/-}"
    mkdir -p "$dir"
    args=(--pp-size "$active_pp" --transport "$transport" --model "$model" --devices "$cards"
          --name "$name" --layers "$layers" --log-dir "$dir" --head "$head_ip"
          --npu-core-fractions "$fractions" --gpu-memory-utilization 0.9
          --max-model-len "$context" --max-num-batched-tokens "$budget" --max-num-seqs 96
          --block-size 128 --num-gpu-blocks-override "$blocks"
          --api-port "$api" --master-port "$master" --startup-timeout 900)
    if [[ $mode == pair ]]; then args+=(--peer "$peer_ip"); fi
    if [[ $pp == 3 ]]; then args+=("${net_args[@]}"); fi
    if [[ $pp == 3 && $action == serve ]]; then args+=(--chat-template /work/vllm/pp3_chat.jinja); fi
    if "$cann_profile"; then
      args=(--pp-size "$pp" --transport gloo --model "$model" --devices "$cards"
            --name "$name" --layers "$layers" --log-dir "$dir" --head "$head_ip"
            "${net_args[@]}" --npu-core-fractions "$fractions"
            --simulate-hbm-bandwidth 1233.8,1233.8,1233.8 --gpu-memory-utilization 0.9
            --block-size 128 --api-port "$api" --master-port "$master" --startup-timeout 900
            --max-model-len 4608 --max-num-batched-tokens 4096
            --max-num-seqs 14 --num-gpu-blocks-override 512
            --profile-mixed --profile-mixed-chunk 0)
    elif "$virtual_profile"; then
      args=(--pp-size "$pp" --transport gloo --model "$model" --devices "$cards"
            --name "$name" --layers "$layers" --log-dir "$dir" --head "$head_ip"
            "${net_args[@]}" --vnpu-fractions "$ratios" --create-vnpus
            --simulate-hbm-bandwidth 1233.8,1118.1,801.8 --gpu-memory-utilization 0.9
            --block-size 128 --api-port "$api" --master-port "$master" --startup-timeout 900
            )
      if "$slo"; then
        args+=(--max-model-len "$context" --max-num-batched-tokens "$budget" --max-num-seqs 96)
      elif [[ ${PP2_MIXED:-0} == 1 ]]; then
        args+=(--num-gpu-blocks-override 512)
        args+=(--max-model-len 4608 --max-num-batched-tokens 4096 --max-num-seqs 14
               --profile-mixed --profile-mixed-chunk 0)
      else
        args+=(--max-model-len 4096 --max-num-batched-tokens 8192 --max-num-seqs 16 --num-gpu-blocks-override 512)
      fi
    elif [[ $pp == 4 && $fractions == 1,1,1,1/4 ]]; then
      [[ ($action == serve || $action == profile) && $transport == gloo &&
         ${cards:0:1} != "${cards:2:1}" ]] || exit 2
      # The 32 GiB template reports 30 GiB. Reserve the same KV cache and
      # keep the profiler's safety reserve when moving from 11 to 12 layers.
      args=(--pp-size 4 --transport gloo --model "$model" --devices "$cards"
            --name "$name" --layers "$layers" --log-dir "$dir" --head "$head_ip" --peer "$peer_ip"
            --vnpu-fractions 1,1,1/2,1 --create-vnpus --npu-core-fractions "$fractions"
            --simulate-hbm-bandwidth 1233.8,1118.1,1233.8 --gpu-memory-utilization 0.95
            --block-size 128 --api-port "$api" --master-port "$master" --startup-timeout 900
            --max-model-len "$context" --max-num-batched-tokens "$budget"
            )
      if [[ $action == profile ]]; then
        args+=(--max-num-seqs 42 --num-gpu-blocks-override 1536 --profile-mixed)
      else
        args+=(--max-num-seqs 96)
        # The 9-layer vNPU auto-reserves 3,630 blocks, leaving too little
        # workspace for prefill. Match the measured 12-layer KV pool instead.
        if [[ $layers == 18,16,9,5 ]]; then
          args+=(--num-gpu-blocks-override 2062)
        fi
      fi
    elif [[ $pp == 4 && $fractions == 1,1,1/2,1/4 ]]; then
      args=(--pp-size 4 --transport gloo --model "$model" --devices "$cards"
            --name "$name" --layers "$layers" --log-dir "$dir" --head "$head_ip" --peer "$peer_ip"
            --npu-core-fractions "$fractions" --simulate-hbm-bandwidth 1233.8,1233.8,1233.8
            --gpu-memory-utilization 0.9 --block-size 128 --api-port "$api"
            --master-port "$master" --startup-timeout 900
            --max-model-len "$context" --max-num-batched-tokens "$budget"
            --max-num-seqs 42 --num-gpu-blocks-override 1536 --profile-mixed)
    elif [[ -n ${VNPU55:-} ]]; then
      if [[ $pp == 4 ]]; then
        [[ ($action == profile || $action == serve) && $mode == pair && $transport == gloo &&
           $VNPU55 != native && $active_pp == 4 && ${cards:0:1} != "${cards:2:1}" ]] || exit 2
        # 42 sequences of up to 36 KV blocks fit in the reserved 1536 blocks.
        args=(--pp-size 4 --transport gloo --model "$model" --devices "$cards"
              --name "$name" --layers "$layers" --log-dir "$dir" --head "$head_ip" --peer "$peer_ip"
              --vnpu-fractions 1,1,1/2,1/4 --create-vnpus --gpu-memory-utilization 0.9
              --block-size 128 --api-port "$api" --master-port "$master" --startup-timeout 900
              --max-model-len "$context" --max-num-batched-tokens "$budget")
        if [[ $action == profile ]]; then
          args+=(--max-num-seqs 42 --num-gpu-blocks-override 1536)
          if [[ $budget == 4096 ]]; then args+=(--profile-mixed); fi
        else
          # Size the serving cache against actual stage memory, like PP2.
          args+=(--max-num-seqs 96)
        fi
      else
        [[ $host == 55 && $mode == local && $pp == 2 &&
           $cards =~ ^[0-7],[0-7]$ && ${cards:0:1} != "${cards:2:1}" ]] || exit 2
        transport=gloo
        args=(--pp-size 2 --transport gloo --model "$model" --devices "$cards"
              --name "$name" --layers "$layers" --log-dir "$dir" --head "$head_ip"
              --vnpu-fractions 1/2,1/4 --create-vnpus --gpu-memory-utilization 0.9
              --block-size 128 --api-port "$api" --ray-port "$master" --startup-timeout 900)
        if [[ $action == profile && $layers == 14,14 && ! -f bench.conf && ${PP2_MIXED:-0} == 1 ]]; then
          args+=(--max-model-len 4608 --max-num-batched-tokens 4096
                 --max-num-seqs 14 --num-gpu-blocks-override 512
                 --profile-mixed --profile-mixed-chunk 0)
        elif [[ $action == profile && $layers == 14,14 && ! -f bench.conf ]]; then
          args+=(--max-model-len 4096 --max-num-batched-tokens 8192
                 --max-num-seqs 16 --num-gpu-blocks-override 512)
        elif [[ $action == serve && $slo == true && $context == 8192 &&
                ($layers == 14,14 || $layers == 19,9 || $layers == 27,1) ]]; then
          args+=(--max-model-len "$context" --max-num-batched-tokens "$budget" --max-num-seqs 96)
        elif [[ $action == serve && -f bench.conf && $context == 4608 &&
                ($budget == 4096 || $budget == 8192 || $budget == 16384) &&
                ($layers == 14,14 || $layers == 27,1) ]]; then
          # The full-card 3456-block cache cannot fit into the 16 GiB slice.
          # Size each deployment from actual free memory during engine startup.
          args+=(--max-model-len "$context" --max-num-batched-tokens "$budget" --max-num-seqs 96)
        else
          exit 2
        fi
      fi
      if [[ $VNPU55 != native ]]; then
        [[ $VNPU55 =~ ^[0-9]+([.][0-9]+)?(,[0-9]+([.][0-9]+)?){2}$ ]] || exit 2
        args+=(--simulate-hbm-bandwidth "$VNPU55")
      fi
    fi
    if [[ $transport == hccl ]]; then args+=(--seed 7); fi
    if [[ $pp == 4 ]]; then
      args+=(--head-soc 910b --peer-soc 910b)
      if [[ $transport == gloo ]]; then args+=("${net_args[@]}"); fi
      if [[ $action == serve ]]; then args+=(--chat-template codellama-instruct); fi
    fi
    if [[ $action == ttft ]]; then
      [[ $layers == 14,14 && ($6 == 16 || $6 == 32 || $6 == 1024) ]]
      width=24
      if [[ $mode == pair ]]; then width=96; fi
      args+=(--profile-ttft "$width" --ttft-metric p90 --profile-requests 150
             --output-tokens "$6" --profile-dataset "$training")
    elif [[ -n "${6:-}" ]]; then
      [[ $action == serve && $6 =~ ^[a-f0-9]{64}$ ]] || exit 2
      args+=(--expected-checkpoint-sha256 "$6")
    fi
    if [[ $action == profile ]]; then
      args+=(--profile)
      if [[ ${PP2_MIXED:-0} != 1 && $cann_profile == false ]] &&
         { [[ $pp == 2 ]] || "$virtual_profile"; }; then
        args+=(--profile-dataset "$training")
      fi
    fi
    timeout -k 90s 6h bash "$entry/start_hetero_pp_docker.sh" "${args[@]}" 2>&1 | tee "$dir/launch.log"
    ;;
  rank)
    [[ $host == "$head" && ($4 == 16 || $4 == 32 || $4 == 1024) ]]
    dest="$PWD/results/$mode/ttft-14-14"
    [[ -d "$dest" && ! -L "$dest" ]]
    # Read the trace without remounting any NPU or starting another model.
    timeout 600s docker run -i --rm --network none \
      -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e HF_HUB_OFFLINE=1 -e PP_TOPOLOGY="$mode" \
      --mount "type=bind,src=$dest,dst=/logs,readonly" \
      --mount "type=bind,src=$model,dst=/model,readonly" \
      --mount "type=bind,src=$PWD/vllm,dst=/work/vllm,readonly" \
      --mount "type=bind,src=$PWD/examples,dst=/work/examples,readonly" \
      -e TRAIN_SHA="$train_sha" -e EVAL_SHA="$eval_sha" -e BUDGET="$budget" \
      --mount "type=bind,src=$sample,dst=/eval.jsonl,readonly" \
      --workdir /work --entrypoint python "$image" - "$host" "$4" <<'PY'
import contextlib
import hashlib
import json
import os
import sys
import types
from pathlib import Path

host, cap = sys.argv[1], int(sys.argv[2])
pair = os.environ["PP_TOPOLOGY"] == "pair"
nodes = [host, "55"] if pair else [host, host]
root = Path("/logs")
manifest, = root.glob("*/profiles/*/profile_manifest.json")
trace = manifest.parent
meta = json.loads(manifest.read_bytes())
stages = meta["hetero_plan"]["stages"]
work = meta["workload"]
exit_file, = root.glob("*/start/profile_exit.json")
receipt = json.loads(exit_file.read_bytes())
digests = {s["checkpoint_sha256"] for s in meta["startup_reports"]}
if (not meta["complete"] or not work["ttft_calibration"]
        or not receipt["profile_and_planning_completed"] or receipt["returncode"]
        or meta["transport"] != "native_hccl" or work["max_tokens"] != cap
        or work["dataset_sha256"] != os.environ["TRAIN_SHA"]
        or [s["layers"] for s in stages] != [14, 14]
        or [s["node_ip"] for s in stages] != ["141.147.135." + n for n in nodes]
        or len(meta["startup_reports"]) != 2 or len(digests) != 1):
    raise ValueError("Wrong TTFT capture or incomplete run")

out = dict(checkpoint=digests.pop(), cap=cap, rankings={},
           token_budget=int(os.environ["BUDGET"]),
           fractions=[s["npu_core_fraction"] for s in stages],
           manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
with contextlib.redirect_stdout(sys.stderr):
    if cap in (16, 32):
        from transformers import AutoTokenizer
    for name in ("vllm", "vllm.distributed"):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(Path.cwd() / name.replace(".", "/"))]
        sys.modules[name] = pkg
    from examples.online_serving.hetero_pp.profile_ttft import plan, RequestSize

    sizes = None
    if cap in (16, 32):
        # Only input lengths are used. Never read latencies or generated answers.
        tokenizer = AutoTokenizer.from_pretrained("/model", local_files_only=True)
        if not tokenizer.chat_template:
            from transformers import AutoProcessor
            tokenizer.chat_template = AutoProcessor.from_pretrained(
                "/model", local_files_only=True
            ).chat_template
        raw = Path("/eval.jsonl").read_bytes()
        out["sample_sha256"] = hashlib.sha256(raw).hexdigest()
        if out["sample_sha256"] != os.environ["EVAL_SHA"]:
            raise ValueError("Wrong frozen question list")
        sizes = []
        for line in raw.splitlines():
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": json.loads(line)["question"]}],
                add_generation_prompt=True, tokenize=True, return_dict=False)
            sizes.append(RequestSize(len(ids), cap))
    lo, hi = (64, 96) if pair else (16, 24)
    for width, metric in ((8, "p99"), (12, "p99"), (lo, "p90"), (hi, "p90")):
        path = Path(f"/tmp/ttft-{width}.json")
        plan(trace, path, width, 150, metric, request_sizes=sizes)
        result = json.loads(path.read_bytes())
        if result["limits"]["token_budget"] != out["token_budget"]:
            raise ValueError("Wrong replay token budget")
        rows = result["ranking_ms"]
        if (not result["model_optimality_certified"]
                or result["evaluated_count"] != len(rows)
                or result["feasible_count"] != len(rows)
                or rows[0]["partition"] != result["optimum"]["partition"]):
            raise ValueError("Incomplete cut search")
        out["rankings"][f"{metric}-{width}"] = rows
        out["prompt_lengths"] = result["target_prompt_lengths"]
        out["output_lengths"] = result["target_output_lengths"]
print(json.dumps(out, allow_nan=False))
PY
    ;;
  plan|policies|export)
    # mktemp inside Docker can create 0700 paths. Use the original image
    # user with only this run's result tree mounted read-only.
    dest="$PWD/results/$mode"
    [[ -d "$dest" && ! -L "$dest" ]]
    reader=(docker run --rm --network none --mount "type=bind,src=$dest,dst=/logs,readonly"
            --workdir /logs --entrypoint /bin/bash "$image")
    if [[ $action == policies ]]; then
      [[ $host == "$head" ]] || exit 2
      timeout 120s docker run -i --rm --network none \
        --mount "type=bind,src=$dest,dst=/logs,readonly" \
        --mount "type=bind,src=$PWD/vllm,dst=/work/vllm,readonly" \
        --workdir /work --entrypoint python "$image" - <<'PY'
import json
import sys
import types
from pathlib import Path

# Only load the pinned CPU planners. No NPU, driver or vLLM initialization.
for name in ("vllm", "vllm.distributed"):
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(Path.cwd() / name.replace(".", "/"))]
    sys.modules[name] = pkg

from vllm.distributed.pp_partition import plan_from_trace_dir

trace, = Path("/logs").glob("profile-14-14/*/profiles/*/latency_plan.json")
result = {}
for goal in ("latency", "throughput"):
    plan = plan_from_trace_dir(
        trace.parent, expected_pp_size=2, objective=goal, workload="prefill",
        warmup_steps=0, num_layers=28, min_pp_size=2, max_pp_size=2,
        compute_model="layer-measured", layer_aggregation="microbatch",
    )
    result[goal] = plan.to_dict()
if result["latency"]["partitions"] != json.loads(trace.read_bytes())["partitions"]:
    raise ValueError("Replayed latency split differs from profiler")
print(json.dumps(result))
PY
    elif [[ $action == plan ]]; then
      # shellcheck disable=SC2016
      timeout 60s "${reader[@]}" -ec '
        shopt -s nullglob
        plans=(profile-*/*/profiles/*/recommended_hetero_plan.json)
        [[ ${#plans[@]} == 1 ]]
        cat "${plans[0]}"'
    else
      [[ $4 =~ ^(ttft-14-14|profile-14-14|profile-10-9-9|profile-10-10-8|profile-12-12-12-12|profile-16-16-11-5|profile-17-16-11-4|profile-17-17-10-4|serve-28|serve-[0-9]+(-[0-9]+){1,3}|\.)$ ]]
      # shellcheck disable=SC2016
      timeout 480s "${reader[@]}" -ec 'tar czf - "$1"' bash "$4"
    fi
    ;;
  ready)
    for ((i=0; i<180; i++)); do
      if docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null | grep -x true >/dev/null &&
        curl -fsS --max-time 3 "http://127.0.0.1:$api/v1/models" 2>/dev/null | grep '"hetero-model"' >/dev/null; then
        curl -fsS --max-time 120 -H 'Content-Type: application/json' \
          -d '{"model":"hetero-model","messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":8}' \
          "http://127.0.0.1:$api/v1/chat/completions" | grep '"choices"' >/dev/null
        exit 0
      fi
      if ((i>8)) && ! docker inspect "$name" >/dev/null 2>&1; then exit 5; fi
      sleep 5
    done
    exit 6
    ;;
  client)
    # Use the same isolated EvalScope container across all measurements.
    echo 'exec sleep 43200' | timeout -k 60s 13h bash "$entry/start_evalscope_docker.sh" \
      --output-dir "$PWD/client" --name "$client" --image "$image" \
      --index-url http://mirrors.tools.huawei.com/pypi/simple --trusted-host mirrors.tools.huawei.com
    ;;
  prepare)
    for ((i=0; i<180; i++)); do
      if docker exec "$client" test -f /tmp/evalscope-client/.evalscope-ready 2>/dev/null; then
        cp "$data/eval_400.jsonl" client/eval.jsonl
        if [[ -f "$sample" ]]; then cp "$sample" client/eval_150.jsonl; fi
        tail -n 100 "$training" >client/warmup.jsonl
        exit 0
      fi
      if ((i>6)) && ! docker inspect --format '{{.State.Running}}' "$client" 2>/dev/null | grep -x true >/dev/null; then exit 7; fi
      sleep 5
    done
    exit 8
    ;;
  bench)
    [[ $host == "$head" && $4 =~ ^(equal|edge|split-28|split-[1-9][0-9]?(-[1-9][0-9]?){1,3})$ ]] || exit 2
    [[ $5 =~ ^([1-9][0-9]?|100)$ ]] || exit 2
    if [[ $4 == split-* && $6 == eval && ${7:-} != 150 ]]; then exit 2; fi
    target="$mode-$4-$5"
    part=$6
    [[ $part == warmup || $part == eval || $part =~ ^fill-(0[0-9]|10)$ ]] || exit 2
    fixed=${8:-}
    if [[ -n "$fixed" ]]; then
      [[ $4 == split-* && $fixed =~ ^[1-9][0-9]{0,3}$ && $fixed -le 1024 ]] || exit 2
      [[ $part == eval && $7 == 150 || $part == warmup && $7 == 100 ]] || exit 2
    elif [[ $part == warmup && -n ${7:-} ]]; then
      exit 2
    fi
    count=400
    dataset="$part.jsonl"
    if [[ $part == eval && -n ${7:-} ]]; then
      [[ $part == eval && $7 == 150 ]] || exit 2
      count=150
      dataset=eval_150.jsonl
      echo "$eval_sha  client/$dataset" | sha256sum -c -
    fi
    if [[ $part == warmup ]]; then count=100; fi
    dest="/results/$target-$part"
    policy=fixed
    if [[ $part == fill-* ]]; then
      [[ $# == 6 && $pp == 4 && $transport == gloo && $budget == 4096 &&
         $mode == pair && $4 == split-12-12-12-12 && $5 =~ ^(32|48)$ ]] || exit 2
      fixed=1
      if [[ $part == fill-00 ]]; then
        dataset=warmup.jsonl
        count=100
      else
        echo "$eval_sha  client/eval_150.jsonl" | sha256sum -c -
        count=$5
        dataset="fill-$count.jsonl"
        head -n "$count" client/eval_150.jsonl > "client/$dataset"
        [[ $(awk 'END{print NR}' "client/$dataset") == "$count" ]] || exit 2
      fi
    elif [[ $pp == 4 ]] && grep -q '"max_output_tokens"' pp4.json; then
      [[ -z "$fixed" && $4 == split-* && $mode == pair ]] || exit 2
      policy=eos
      fixed=512
      if [[ $transport == gloo ]] && grep -Eq '"max_output_tokens": 256[,}]' pp4.json; then
        fixed=256
      elif [[ $budget == 8192 && $transport == gloo ]]; then
        fixed=80
      elif [[ $budget == 4096 && $transport == gloo ]]; then
        fixed=180
        for cap in 256 376 377; do
          if grep -Eq '"max_output_tokens": '"$cap"'[,}]' pp4.json; then fixed=$cap; fi
        done
      fi
      grep -Eq '"max_output_tokens": '"$fixed"'[,}]' pp4.json || exit 2
    fi
    if [[ -n "$fixed" ]]; then
      timeout 7200s docker exec -i "$client" bash -s -- "$dest" "$count" "$fixed" \
        "$api" "$dataset" "$5" "$policy" <<'FIXED'
set -euo pipefail
dest=$1 count=$2 length=$3
umask 077
mkdir "$dest"
cmd=(evalscope perf --url "http://127.0.0.1:$4/v1/chat/completions"
     --model hetero-model --api openai --dataset openqa --dataset-path "/results/$5"
     --parallel "$6" --number "$count" --warmup-num 0 --rate -1 --stream
     --temperature 0 --seed 42 --max-tokens "$length"
     --connect-timeout 10 --read-timeout 600 --total-timeout 1800
     --outputs-dir "$dest/results")
if [[ $7 == eos ]]; then
  cmd+=(--extra-args '{"ignore_eos":false}')
else
  cmd+=(--min-tokens "$length" --extra-args '{"ignore_eos":true}')
fi
{ echo '#!/usr/bin/env bash'; printf '%q ' "${cmd[@]}"; echo; } > "$dest/command.sh"
evalscope --version > "$dest/evalscope_version.txt" 2>&1
"${cmd[@]}" </dev/null 2>&1 | tee "$dest/run.log"
"$HOME/.venv/bin/python" - "$dest" "$count" "$length" "$7" <<'CHECK'
import json
import sqlite3
import sys
from pathlib import Path

root, count, length = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
db_path, = (root / "results").rglob("benchmark_data.db")
with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as db:
    rows = db.execute("SELECT request, success, completion_tokens FROM result").fetchall()
if len(rows) != count:
    raise ValueError(f"Expected {count} records, got {len(rows)}")
for i, (raw, ok, tokens) in enumerate(rows):
    request = json.loads(raw)
    if sys.argv[4] == "eos":
        if (not ok or length not in (80, 180, 256, 376, 377, 512) or not 1 <= tokens <= length
                or request.get("ignore_eos", False) is not False
                or request.get("min_tokens") not in (None, 0)
                or request.get("max_tokens") != length):
            raise ValueError(f"EOS output mismatch in row {i}, completion_tokens={tokens}")
        continue
    if (not ok or tokens != length or request.get("ignore_eos") is not True
            or request.get("min_tokens") != length or request.get("max_tokens") != length):
        raise ValueError(f"Fixed output mismatch in row {i}, completion_tokens={tokens}")
if sys.argv[4] == "eos":
    print(f"Verified {count} requests, max_tokens={length}, no minimum, ignore_eos=false")
else:
    print(f"Verified fixed output on {count} requests, {length} tokens each, ignore_eos=true")
CHECK
FIXED
      exit 0
    fi
    timeout 7200s docker exec "$client" bash /tmp/benchmark_gsm8k.sh \
      --url "http://127.0.0.1:$api" --parallel "$5" --number "$count" --warmup-num 0 \
      --dataset-path "/results/$dataset" --max-tokens 1024 --output-dir "$dest"
    ;;
  recover-peer|check-slo|recover-slo)
    [[ $virtual_profile == true && $mode == pair &&
       $4 =~ ^vlm-[a-f0-9]{12}$ && $5 =~ ^[0-7]$ ]] || exit 2
    previous=$4 card=$5 vid=$((100 + 16*$5))
    prev_dir="${PWD%/*}/$previous"
    [[ $previous != "$run" && ! -L "$prev_dir" && -O "$prev_dir" &&
       $(cat "$prev_dir/vnpu_profile") == pair ]] || exit 2
    template=vir05_1c_16g
    if [[ $action == recover-peer ]]; then
      [[ $host == 55 ]] || exit 2
    else
      [[ $slo == true && ${6:-} =~ ^[0-9a-f]{12}$ &&
         $(cat "$prev_dir/slo_qwen") == pair ]] || exit 2
      if [[ $host == 53 ]]; then template=vir10_3c_16g; fi
    fi
    node=/dev/vdavinci$vid
    if [[ ! -e $node && $action == recover-peer ]]; then exit 0; fi
    [[ -c $node ]] || exit 3
    prev_name="$previous-pair-$host"
    cid=$(docker inspect -f '{{.Id}}' "$prev_name")
    [[ $cid =~ ^[a-f0-9]{64}$ ]] || exit 3
    [[ $action == recover-peer || ${cid:0:12} == "${6:-}" ]] || exit 3
    [[ $(docker inspect -f '{{.Name}} {{.State.Running}}' "$cid") == "/$prev_name true" ]]
    [[ $(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/work/vllm"}}{{.Source}}{{end}}{{end}}' "$cid") == "$prev_dir" ]]
    docker inspect -f '{{range .HostConfig.Devices}}{{println .PathOnHost}}{{end}}' "$cid" |
      grep -Fx "$node"
    vnpu_tool=/usr/local/sbin/npu-smi
    source "$entry/vnpu.sh"
    finger=$(stat -Lc '%d:%i:%t:%T:%z' "$node")
    vnpu_smi info -t info-vnpu -i "$card" -c 0 |
      awk -F'|' -v id="$vid" -v c="${cid:0:12}" -v t="$template" '
        {gsub(/[[:space:]]/, "")}
        $2==id && $4==c && $5=="1" && $6==t {ok=1}
        END {exit !ok}'
    if [[ $host == 53 ]]; then
      # Only the client with this exact run's results bind mount.
      client_id=$(docker inspect -f '{{.Id}}' "$previous-eval")
      [[ $client_id =~ ^[a-f0-9]{64}$ ]]
      [[ $(docker inspect -f '{{.Name}}' "$client_id") == "/$previous-eval" ]]
      [[ $(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/results"}}{{.Source}}{{end}}{{end}}' "$client_id") == "$prev_dir/client" ]]
    fi
    echo "Verified $prev_name ${cid:0:12} on card $card vNPU $vid"
    if [[ $action == check-slo ]]; then exit 0; fi
    if [[ $host == 53 ]]; then
      timeout 55s docker stop --time 40 "$client_id"
      docker rm "$client_id"
    fi
    timeout 60s docker stop --time 40 "$cid"
    for ((n=0;n<20;n++)); do
      [[ -e "$node" ]] || exit 0
      sleep 1
    done
    # The original SSH launcher may have ended before its EXIT trap.
    # Reuse its cleanup checks only for the exact node captured while bound.
    vnpu_owned=1 owned_cards=("$card") owned_ids=("$vid")
    owned_nodes=("$finger") owned_templates=("$template")
    vnpu_cleanup
    ;;
  stop|stopclient)
    if [[ $action == stopclient ]]; then name=$client; fi
    if docker inspect "$name" >/dev/null 2>&1; then
      timeout 65s docker stop --time 45 "$name"
      if [[ $action == stopclient ]]; then docker rm "$name"; fi
    fi
    ;;
  *) exit 2 ;;
esac
