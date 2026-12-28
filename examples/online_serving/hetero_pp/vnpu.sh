#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Sourced only by the host launcher. Local physical IDs and global PP ranks
# are distinct from the logical /dev/davinciN names in the container.
# shellcheck disable=SC2154
vnpu_smi() {
  if ((EUID == 0)); then
    "$vnpu_tool" "$@"
  else
    sudo -n -- "$vnpu_tool" "$@" </dev/null
  fi
}

vnpu_idle() {
  local card=$1 line
  line=$(vnpu_smi info -t info-vnpu -i "$card" -c 0) || return 1
  grep -Eiq 'Total number of vnpu:[[:space:]]*0[[:space:]]*\|' <<< "$line" || return 1
  line=$(vnpu_smi info) || return 1
  grep -Eq "No running processes found in NPU ${card}[[:space:]]" <<< "$line" &&
    awk -v n="$card" '
    $1=="|" && $2==n && $3=="910B4-1" && $5=="OK" {
      getline
      if ($1=="|" && $2==0 && $6=="0" &&
          $(NF-3) ~ /^[0-9]+$/ && $(NF-3)+0<4096 && $(NF-2)=="/" && $(NF-1)==65536) ok=1
    }
    END {exit !ok}' <<< "$line"
}

vnpu_matches() {
  # New drivers append Memory-Avail(MB) after the template. Match the ID,
  # unused status and template in one record in either format.
  awk -F'|' -v id="$1" -v t="$2" '
    {gsub(/[[:space:]]/, "")}
    (NF==7 || NF==8) && $2==id && $5=="0" && $6==t {ok=1}
    END {exit !ok}'
}

vnpu_cleanup() {
  local rc=$? i card vid template path fingerprint info
  trap - EXIT
  trap '' INT TERM HUP
  set +e
  for ((i=vnpu_owned-1; i>=0; i--)); do
    card=${owned_cards[i]} vid=${owned_ids[i]} template=${owned_templates[i]}
    path=/dev/vdavinci$vid
    fingerprint=$(stat -Lc '%d:%i:%t:%T:%z' "$path" 2>/dev/null)
    if [[ "$fingerprint" == "${owned_nodes[i]}" ]] &&
       info=$(vnpu_smi info -t info-vnpu -i "$card" -c 0) &&
       vnpu_matches "$vid" "$template" <<< "$info" &&
       vnpu_smi set -t destroy-vnpu -i "$card" -c 0 -v "$vid" &&
       info=$(vnpu_smi info -t info-vnpu -i "$card" -c 0) &&
       grep -Eiq 'Total number of vnpu:[[:space:]]*[0-9]+' <<< "$info" &&
       ! grep -Eq "^\|[[:space:]]*${vid}[[:space:]]*\|" <<< "$info"; then
      echo "已回收本轮 vNPU $vid" >&2
    else
      echo "未确认回收本轮 vNPU $vid，检查卡 $card 的模板和占用状态" >&2
      rc=1
    fi
  done
  exit "$rc"
}

vnpu_create_one() {
  local card=$1 vid=$2 template=$3 reply i node="/dev/vdavinci$2"
  if [[ -e "$node" ]] || ! vnpu_idle "$card"; then
    die "卡 $card 非空闲或无法核验"
  fi
  # Defer interrupts through ownership registration. Never adopt an existing ID.
  vnpu_interrupt=0
  trap 'vnpu_interrupt=1' INT TERM HUP
  reply=$(vnpu_smi set -t create-vnpu -i "$card" -c 0 -f "$template" -v "$vid") ||
    die "创建 vNPU $vid 失败：$reply"
  grep -Eiq 'Status[[:space:]]*:[[:space:]]*OK' <<< "$reply" ||
    die "未确认创建 vNPU $vid：$reply"
  owned_cards[vnpu_owned]=$card
  owned_ids[vnpu_owned]=$vid
  owned_templates[vnpu_owned]=$template
  owned_nodes[vnpu_owned]=""
  vnpu_owned=$((vnpu_owned + 1))
  for ((i=0; i<50; i++)); do [[ -c $node ]] && break; sleep 0.1; done
  owned_nodes[vnpu_owned-1]=$(stat -Lc '%d:%i:%t:%T:%z' "$node") || die "$node 未生成"
  trap 'exit 130' INT TERM HUP
  ((vnpu_interrupt == 0)) || exit 130
  reply=$(vnpu_smi info -t info-vnpu -i "$card" -c 0) || die "无法读回 $vid"
  if ! vnpu_matches "$vid" "$template" <<< "$reply"; then
    printf '%s\n' "$reply" >&2
    die "$vid 模板或占用状态不匹配"
  fi
  echo "已创建并核对本轮 vNPU $vid ($template)" >&2
}

vnpu_devices() {
  local start=0 i card ratio vid template available
  local -a ratios ids templates
  local slices=$local_count
  IFS=, read -r -a ratios <<< "$vnpu_fractions"
  if "$owns_middle"; then
    start=1
  elif ! "$owns_head"; then
    start=$((pp_size - local_count))
  fi
  if [[ "${ratios[start]}" == 1 ]]; then
    [[ -z "$vnpu_ids" ]] || die '整卡节点不能指定 --vnpu-ids'
    for card in "${local_devices[@]}"; do command+=(--device "/dev/davinci$card"); done
    return
  fi
  # Hybrid peer: only its first physical device is partitioned. Never pass
  # the second device to any vNPU create/destroy command.
  if [[ ${hybrid_pp4:-false} == true ]]; then
    [[ $start == 2 && $local_count == 2 && ${ratios[2]} == 1/2 &&
       ${ratios[3]} == 1 && ${local_devices[0]} != "${local_devices[1]}" ]] ||
      die '半卡 vNPU 和 CANN 必须使用不同物理卡'
    slices=1
  fi
  if "$create_vnpus"; then
    [[ -z "$vnpu_ids" ]] || die '不能同时指定 --create-vnpus 和 --vnpu-ids'
  else
    [[ "$vnpu_ids" =~ ^[1-9][0-9]{2}(,[1-9][0-9]{2})?$ ]] ||
      die '需要已分配的本机 --vnpu-ids 或显式 --create-vnpus'
    IFS=, read -r -a ids <<< "$vnpu_ids"
    [[ "${#ids[@]}" == "$slices" ]] || die '--vnpu-ids 数量与本机卡数不一致'
  fi
  for ((i=0; i<slices; i++)); do
    card=${local_devices[i]}
    [[ $card =~ ^[0-7]$ ]] || die '仅支持 910B4-1 物理卡 0..7'
    ratio=${ratios[start+i]}
    if [[ $ratio == 1/2 ]]; then template=vir10_3c_32g; else template=vir05_1c_16g; fi
    templates[i]=$template
    if "$create_vnpus"; then ids[i]=$((100 + 16*card)); fi
    vid=${ids[i]}
    ((100+16*card <= vid && vid <= 115+16*card)) || die "虚拟 ID $vid 不属于卡 $card"
    command+=(--device "/dev/vdavinci$vid:/dev/davinci$i")
    if "$dry_run" || ! "$create_vnpus"; then
      echo "卡 $card → vNPU $vid → 容器 davinci$i" >&2
    fi
    if ! "$dry_run" && ! "$create_vnpus"; then
      [[ -c /dev/vdavinci$vid ]] || die "缺少 /dev/vdavinci$vid"
    fi
  done
  if ((slices < local_count)); then
    command+=(--device "/dev/davinci${local_devices[1]}:/dev/davinci1")
  fi
  if "$dry_run" || ! "$create_vnpus"; then return; fi
  command -v docker >/dev/null || die '找不到 docker 命令'
  available=""
  for vnpu_tool in /usr/local/sbin/npu-smi /usr/local/bin/npu-smi; do
    if [[ -x $vnpu_tool ]] && available=$(vnpu_smi info -t template-info) &&
       [[ "$available" == *vir* ]]; then break; fi
    available=""
  done
  [[ -n $available ]] || die '无法读取 vNPU 模板，请核对 npu-smi 权限'
  for ((i=0; i<slices; i++)); do
    card=${local_devices[i]}
    if [[ ${hybrid_pp4:-false} != true && "${templates[i]}" == vir10_3c_32g ]] &&
       ! grep -qw vir10_3c_32g <<< "$available" &&
       grep -Eq '[|[:space:]]vir10_3c_16g[[:space:]]+10[[:space:]]+16[[:space:]]' <<< "$available"; then
      templates[i]=vir10_3c_16g
    fi
    grep -qw "${templates[i]}" <<< "$available" || die "驱动没有模板 ${templates[i]}"
    echo "卡 $card → vNPU ${ids[i]} (${templates[i]}) → 容器 davinci$i" >&2
    if ((EUID != 0)); then
      sudo -n -l -- "$vnpu_tool" set -t create-vnpu -i "$card" -c 0 -f "${templates[i]}" -v "${ids[i]}" </dev/null >/dev/null ||
        die "无权在卡 $card 上创建临时实例"
      sudo -n -l -- "$vnpu_tool" set -t destroy-vnpu -i "$card" -c 0 -v "${ids[i]}" </dev/null >/dev/null ||
        die "无权回收卡 $card 的临时实例"
    fi
    vnpu_idle "$card" || die "卡 $card 已占用或无法核验，停止创建"
  done
  vnpu_owned=0
  trap vnpu_cleanup EXIT
  for ((i=0; i<slices; i++)); do
    vnpu_create_one "${local_devices[i]}" "${ids[i]}" "${templates[i]}"
  done
}
