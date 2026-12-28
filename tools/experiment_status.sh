#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Installed read-only probes and a separate, explicit link-up command.
set -euo pipefail
export LC_ALL=C
# BEGIN PP4 DSMI
# The 53 host can have the Ascend host driver but no npu-smi installation.
# Use only read-only, unprivileged DSMI calls. Never emulate npu-smi output.
pp4_dsmi_inventory() (
  set -eu -o pipefail
  local lib=/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so
  [[ -f $lib && -r $lib ]] || { echo 'DSMI driver unavailable'; exit 3; }
  local tmp fmt mapped card vid busy
  tmp=$(mktemp -d)
  trap 'rm -f -- "$tmp/query"; rmdir "$tmp"' EXIT
  timeout 8s cc -std=c99 -O2 -Wall -Werror -x c - -o "$tmp/query" -ldl <<'DSMI_C'
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
/* dsmi_common_interface.h, Ascend 910 */
struct hbm {
    uint64_t size;
    uint32_t freq;
    uint64_t used;
    int temp;
    unsigned bandwidth;
    char reserved[256];
};
int main(int argc, char **argv) {
    if (argc != 2) return 3;
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr,"%s\n",dlerror()); return 3; }
    int (*logic)(unsigned, unsigned *) = dlsym(h,"dsmi_get_logicid_from_phyid");
    int (*phys)(unsigned, unsigned *) = dlsym(h,"dsmi_get_phyid_from_logicid");
    int (*health)(int, unsigned *) = dlsym(h,"dsmi_get_device_health");
    int (*hbm)(int, struct hbm *) = dlsym(h,"dsmi_get_hbm_info");
    int (*util)(int, int, unsigned *) = dlsym(h,"dsmi_get_device_utilization_rate");
    if (!logic || !phys || !health || !hbm || !util) {
        fprintf(stderr,"DSMI missing queries: map=%d reverse=%d health=%d hbm=%d util=%d\n",
                !logic,!phys,!health,!hbm,!util);
        return 3;
    }
    for (unsigned p=0; p<8; ++p) {
        unsigned i=~0u, back=~0u, state=~0u, usage=~0u;
        struct hbm b={0};
        int rc=logic(p,&i);
        if (rc || i>7 || phys(i,&back) || back!=p) {
            printf("DSMI physical=%u mapping rc=%d logical=%u back=%u\n",p,rc,i,back);
            continue;
        }
        int a=health(i,&state), m=hbm(i,&b), u=util(i,2,&usage);
        printf("DSMI physical=%u logical=%u rc=%d,%d,%d health=%u util=%u hbm=%llu/%llu\n",
               p,i,a,m,u,state,usage,(unsigned long long)b.used,(unsigned long long)b.size);
        /* Accept only the expected full-card capacity, in MiB or KiB. */
        unsigned scale = b.size >= 60000u*1024 ? 1024 : 1;
        if (!a && !m && !u && !state && !usage && b.size>=60000u*scale &&
            b.size<=66000u*scale && b.used>0 && b.used<4096u*scale)
            printf("DSMI_CANDIDATE %u\n",p);
    }
    return 0;
}
DSMI_C
  local sample first
  first=$(timeout 13s "$tmp/query" "$lib")
  sleep 1
  sample=$(timeout 13s "$tmp/query" "$lib")
  printf '%s\n' "$sample"
  fmt='{{range .HostConfig.Devices}}{{println .PathOnHost}}{{end}}'
  mapped=$(timeout 6s docker ps -q | xargs -r timeout 8s docker inspect --format "$fmt")
  command -v fuser >/dev/null || { echo 'Missing process check'; exit 3; }
  for card in {0..7}; do
    [[ -c /dev/davinci$card ]] || continue
    grep -Fxq "DSMI_CANDIDATE $card" <<< "$sample" || continue
    grep -Fxq "DSMI_CANDIDATE $card" <<< "$first" || continue
    # Docker mapping alone need not open the NPU. Require low HBM and
    # zero utilization twice, a free device node, and a real compute probe.
    if grep -Fxq "/dev/davinci$card" <<< "$mapped"; then
      echo "PP4 mapped $card"
    fi
    busy=0
    for ((vid=100+16*card; vid<=115+16*card; vid++)); do
      if [[ -e /dev/vdavinci$vid ]]; then busy=1; fi
    done
    (( busy == 0 )) || continue
    if timeout 3s fuser -s "/dev/davinci$card"; then continue
    else [[ $? == 1 ]] || exit 3; fi
    echo "PP4_DSMI_PROBE $card"
  done
)
# END PP4 DSMI
vnpu53_policy() {
    # Check the specific card 5 command with sudo's list mode. No set is run.
    local tool=/usr/local/sbin/npu-smi kind rc template listed
    if [[ -d $tool ]]; then kind=directory
    elif [[ -f $tool && -x $tool ]]; then kind=executable
    elif [[ -e $tool ]]; then kind=not_executable
    else kind=missing_or_inaccessible
    fi
    printf 'VNPU53 uid=%s path=%s kind=%s\n' "$EUID" "$tool" "$kind"
    if ! command -v sudo >/dev/null; then echo 'VNPU53 sudo=missing'; return; fi
    # A missing binary can prevent command-specific lookup. In that case
    # still check for the exact standalone grant. Never log other rules.
    if listed=$(timeout 4s sudo -n -l </dev/null 2>/dev/null | awk -v tool="$tool" '
        NF == 3 && $1 == "(root)" && $2 == "NOPASSWD:" && $3 == tool { grant=1 }
        END { print grant ? "present" : "not_matched" }
    '); then
        echo "VNPU53 direct_nopasswd=$listed"
    else
        echo 'VNPU53 direct_nopasswd=unknown'
    fi
    for template in vir10_3c_16g vir10_3c_32g; do
        rc=0
        timeout 4s sudo -n -l -- "$tool" set -t create-vnpu -i 5 -c 0 -f "$template" \
            </dev/null >/dev/null 2>&1 || rc=$?
        echo "VNPU53 card=5 template=$template sudo_list_rc=$rc"
    done
}

run=$1 node=$2
# Compare a pair of independently running vLLM replicas. The fingerprint
# covers both engines, both container starts and the operator's chosen card.
if [[ $run == service_pair || $run == release_replica ]]; then
    [[ $node == 55 ]] || exit 2
    if [[ $run == service_pair ]]; then
        [[ $# == 2 ]] || exit 2
    else
        [[ $# == 5 && $3 =~ ^[01]$ && $4 =~ ^[a-f0-9]{64}$ && $5 =~ ^[0-9]{10}$ ]] || exit 2
        card=$3 expected=$4 deadline=$5
    fi
    scan_pair() {
        local info rows idx pid cid all top meta parent mounts live service matches
        local leader standalone runtime
        info=$(timeout 10s npu-smi info </dev/null)
        rows=$(awk -F'|' '
            $2 ~ /^ *[0-9]+ +[0-9]+ *$/ && $3 ~ /^ *[0-9]+ *$/ {
                gsub(/ /,"",$4); print $2+0,$3+0,$4
            }' <<< "$info")
        all=$(timeout 6s docker ps -q --no-trunc </dev/null)
        eligible=yes
        for idx in 0 1; do
            echo "card=$idx"
            awk -v i="$idx" '$1==i {print "process",$2,$3}' <<< "$rows"
            pid=$(awk -v i="$idx" '$1==i {n++; if ($3 ~ /^VLLMEngineCor(e)?$/) p=$2}
                END {if (n==1 && p) print p}' <<< "$rows")
            [[ $pid =~ ^[1-9][0-9]*$ ]] || { eligible=no; continue; }
            ps -p "$pid" -o pid=,ppid=,lstart=,comm= || { eligible=no; continue; }
            matches=0
            for cid in $all; do
                [[ $cid =~ ^[a-f0-9]{64}$ ]] || exit 3
                top=$(timeout 5s docker top "$cid" -eo pid,ppid,comm </dev/null) || exit 3
                parent=$(awk -v p="$pid" '$1==p {print $2}' <<< "$top")
                [[ -n $parent ]] || continue
                matches=$((matches+1))
                meta=$(timeout 5s docker inspect -f '{{.Id}} {{.Name}} {{.State.Pid}} {{.State.StartedAt}} {{.State.Running}} {{.HostConfig.AutoRemove}} {{.HostConfig.RestartPolicy.Name}}{{range .HostConfig.Devices}} {{.PathOnHost}}{{end}}{{range .Mounts}}{{if or (eq (printf "%.12s" .Source) "/dev/davinci") (eq (printf "%.13s" .Source) "/dev/vdavinci")}} {{.Source}}{{end}}{{end}}' "$cid" </dev/null)
                echo "container $meta"
                echo "process tree (PID PPID name)"
                head -30 <<< "$top"
                live=$(awk 'NR==FNR {p[$1]=1;next} $2 in p {print $1,$2}' \
                    <(printf '%s\n' "$top") - <<< "$rows")
                echo "NPU processes in container: $live"
                mounts=$(awk '{for(i=8;i<=NF;i++)if ($i~/^\/dev\/v?davinci[0-9]+$/)print $i}' <<< "$meta")
                service=$(awk -v p="$parent" '$1==p {print $3}' <<< "$top")
                leader=$(awk '{print $3}' <<< "$meta")
                # Ascend runtimes may inject devices without Docker --device.
                # Only accept a dedicated top-level vLLM server whose engine
                # owns exactly one NPU, and never a shell, sidecar or TP pair.
                standalone=$(awk -v l="$leader" -v e="$pid" '
                    NR==1 {next}
                    $1==l {main++; next}
                    $2!=l {extra++; next}
                    $1==e && $3~/^VLLM(::)?EngineCor(e)?$/ {eng++; next}
                    $3~/^python[0-9.]*$/ {helpers++; next}
                    {extra++}
                    END {print (main==1 && eng==1 && !extra && helpers<=1)?"yes":"no"}' <<< "$top")
                runtime=$(timeout 5s docker inspect -f '{{range .Config.Env}}{{if eq (printf "%.23s" .) "ASCEND_VISIBLE_DEVICES="}}{{println .}}{{end}}{{end}}' "$cid" </dev/null)
                echo "direct_parent=$parent leader=$leader standalone=$standalone"
                if [[ $live != "$idx $pid" || $standalone != yes || $parent != "$leader" ||
                      ( -n $mounts && $mounts != "/dev/davinci$idx" ) ||
                      ( -n $runtime && $runtime != "ASCEND_VISIBLE_DEVICES=$idx" ) ||
                      $meta != "$cid "* || $(awk '{print $5,$6,$7}' <<< "$meta") != "true false no" ||
                      ! $service =~ ^(vllm|python[0-9.]*)$ ]]; then
                    eligible=no
                fi
                ids[$idx]=$cid
                stamps[$idx]=$(printf '%s\n' "$meta" "$runtime" "$idx $pid $parent" "$top" | sha256sum | cut -d' ' -f1)
            done
            if [[ $matches != 1 ]]; then eligible=no; fi
        done
        echo "independent_pair=$eligible"
        [[ $eligible == yes ]] || exit 4
        test "${ids[0]}" != "${ids[1]}" || exit 4
        for idx in 0 1; do
            pins[$idx]=$(printf '%s\n' "$idx" "${stamps[0]}" "${stamps[1]}" | sha256sum | cut -d' ' -f1)
            echo "candidate $idx ${pins[$idx]}"
        done
    }
    scan_pair
    if [[ $run == service_pair ]]; then exit 0; fi
    [[ $expected == "${pins[$card]}" ]] || exit 5
    scan_pair
    now=$(date +%s)
    [[ $expected == "${pins[$card]}" && $deadline -gt $now && $deadline -le $((now+600)) ]] || exit 5
    echo "Gracefully stopping confirmed replica on card $card"
    # No forced kill, device reset, vNPU deletion, or fallback to another card.
    timeout 65s docker stop --time -1 "${ids[$card]}" </dev/null
    timeout 10s npu-smi info </dev/null
    exit 0
fi
if [[ $run == pp3_inventory ]]; then
    [[ $# == 2 && $node =~ ^(53|55|63)$ ]] || exit 2
    echo "PP3 node=$node"
    if [[ $node == 53 ]]; then vnpu53_policy; fi
    ip -o -4 addr show | awk '$4 ~ /^(141\.147\.135\.|192\.168\.(23|24)\.)/ {print $2, $4}'
    for nic in enp61s0f0 enp61s0f3 enp189s0f2; do
        if [[ -r /sys/class/net/$nic/speed ]]; then
            echo "$nic speed=$(cat /sys/class/net/$nic/speed || :)"
        fi
    done
    case $node in
        53) peers="192.168.23.29 192.168.24.35" ;;
        55) peers=192.168.23.28 ;;
        63) peers=192.168.24.25 ;;
    esac
    for peer in $peers; do ip -4 route get "$peer" || :; done
    grep -Ei '^(version|package_version)=' /usr/local/Ascend/driver/version.info || :
    for f in /dev/davinci[0-9]*; do [[ ! -c "$f" ]] || echo "$f"; done
    timeout 6s docker images --format '{{.Repository}}:{{.Tag}}' |
        grep -Ei 'vllm-ascend:v?0\.23' || :
    for dir in /home/models /ssd1/models; do
        f=$dir/Qwen2-VL-7B-Instruct/config.json
        if [[ -r "$f" ]]; then sha256sum "$f"; fi
        f=$dir/Qwen2.5-7B-Instruct/config.json
        if [[ -r "$f" ]]; then sha256sum "$f"; fi
    done
    if [[ $node == 55 || $node == 53 ]] && smi=$(command -v npu-smi); then
        # This inventory is read-only. sudo -l checks a named command without
        # executing it. Never request credentials or dump the sudoers list.
        echo "vNPU inventory v3"
        privileged_smi=""
        for tool in /usr/local/sbin/npu-smi /usr/local/bin/npu-smi; do
            if [[ ! -x $tool ]]; then echo "$tool unavailable"; continue; fi
            echo "$tool target=$(readlink -f "$tool")"
            # List permission and execute permission can differ. Only run
            # read-only info commands with the fixed absolute tool paths.
            if ((EUID != 0)); then
                if out=$(timeout 5s sudo -n -- "$tool" info -t template-info </dev/null 2>&1); then
                    echo "$tool template query rc=0"
                    if [[ "$out" == *vir* ]]; then privileged_smi=$tool; fi
                else
                    echo "$tool template query rc=$?"
                fi
                printf '%s\n' "$out" | head -25 || :
            fi
        done
        if [[ -n $privileged_smi ]]; then smi=$privileged_smi; fi
        vnpu_query() {
            if [[ -n $privileged_smi ]]; then
                timeout 6s sudo -n -- "$privileged_smi" info -t "$@" </dev/null || :
            else
                timeout 6s "$smi" info -t "$@" || :
            fi
        }
        echo "uid=$(id -u) smi=$smi"
        vnpu_query template-info
        timeout 8s "$smi" info -m || :
        for card in {0..7}; do
            echo "vNPU card=$card"
            vnpu_query info-vnpu -i "$card" -c 0
            for template in vir10_3c_32g vir05_1c_16g; do
                if [[ $EUID == 0 ]] || timeout 2s sudo -n -l -- "$smi" set -t create-vnpu -i "$card" -c 0 -f "$template" -v "$((100 + 16*card))" </dev/null >/dev/null 2>&1; then
                    echo "create_policy=$template allowed"
                else
                    echo "create_policy=$template unconfirmed"
                fi
            done
        done
        for f in /dev/vdavinci[0-9]*; do
            [[ -c $f ]] || continue
            ls -ln "$f"
            # Do not include user container names or any environment variables.
            docker ps -q | xargs -r docker inspect --format '{{range .HostConfig.Devices}}{{println .PathOnHost}}{{end}}' |
                awk -v dev="$f" '$1==dev {n++} END {print dev, "running mappings", n+0}' || echo "cannot verify mappings"
        done
    fi
    limit=15
    if [[ $node == 63 ]]; then
        limit=65
        # A card with no compute processes can still be busy when opened
        # in another container. Mapping alone is not proof of ownership.
        echo "PP3 /dev/davinci7 container mappings"
        fmt='{{.Id}} {{.Name}} {{.State.Pid}} {{.HostConfig.Privileged}}{{range .HostConfig.Devices}} {{.PathOnHost}}{{end}}'
        timeout 4s docker ps -q | grep -E '^[0-9a-f]{12}$' |
            xargs -r timeout 6s docker inspect --format "$fmt" |
            awk '$4=="true" || / \/dev\/davinci7( |$)/ {
                print "mapping",substr($1,1,12),$2,"pid=" $3,"privileged=" $4
            }' || :
        if command -v fuser >/dev/null; then
            timeout 4s fuser /dev/davinci7 2>&1 || :
            echo
        fi
        echo "PP3 recent device 7 conflicts"
        timeout 4s dmesg | grep -i 'conflict open udevid' |
            grep -E '(^|[^0-9])7([^0-9]|$)' | tail -5 || :
        echo "PP3 driver namespace table"
        ns=/proc/uda/namespace_node
        if [[ -r $ns ]]; then
            timeout 4s head -c 8192 "$ns" || :
        else
            # Read the driver's public diagnostic file from a fresh container.
            # No host mounts, mapped devices, host namespaces or network.
            img=quay.io/ascend/vllm-ascend:v0.23.0-310p-openeuler
            local_id=$(timeout 3s docker image inspect --format '{{.Id}}' "$img" || :)
            if [[ $local_id =~ ^sha256:[a-f0-9]{64}$ ]]; then
                timeout 9s docker run --rm --network none --read-only \
                    --entrypoint /usr/bin/head "$local_id" -c 8192 "$ns" || :
            fi
        fi
        echo "PP3 existing worker process names"
        timeout 4s docker top hetero-pp-worker -eo pid,ppid,etime,comm | head -35 || :
        echo "PP3 chip 1 virtual device state"
        timeout -k 1s 7s npu-smi info -t info-vnpu -i 32800 -c 1 | head -15 || :
        # Device files can outlive a board disappearing from the summary.
        # Use the reported board and chip IDs for per-chip queries.
        echo "PP3 board list"
        timeout -k 2s 36s npu-smi info -l || echo "board list rc=$?"
        echo "PP3 chip map"
        if chip_map=$(timeout -k 2s 36s npu-smi info -m); then
            printf '%s\n' "$chip_map"
            while read -r board chip device; do
                echo "PP3 board $board chip $chip device $device"
                timeout -k 1s 7s npu-smi info -t health -i "$board" -c "$chip" ||
                    echo "health rc=$?"
                timeout -k 1s 7s npu-smi info -t usages -i "$board" -c "$chip" ||
                    echo "usages rc=$?"
            done < <(awk '$1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ &&
                          $3 ~ /^(1|5)$/ && !seen[$3]++ {print $1,$2,$3}' <<< "$chip_map")
        else
            echo "chip map rc=$?"
        fi
    fi
    if [[ $node == 53 ]] && ! command -v npu-smi >/dev/null; then
        pp4_dsmi_inventory
        exit 0
    fi
    command -v npu-smi || exit 3
    timeout -k 3s "${limit}s" npu-smi info && exit 0
    rc=$?
    echo "npu-smi info rc=$rc after limit=${limit}s"
    exit "$rc"
fi
if [[ $run == pp4_network ]]; then
    [[ $# == 3 && $node =~ ^(53|55)$ && $3 =~ ^(listen|pinned|connect)$ ]] || exit 2
    local_ip=192.168.23.28 peer=192.168.23.29
    if [[ $node == 55 ]]; then local_ip=192.168.23.29 peer=192.168.23.28; fi
    nic=enp61s0f3
    ip -o -4 addr show dev "$nic" | awk -v ip="$local_ip" '
        {split($4,a,"/"); if(a[1]==ip) found=1} END {exit !found}' || exit 3
    if [[ $3 == listen ]]; then
        echo "node=$node local=$local_ip peer=$peer"
        ip -4 route show match "$peer" | grep -F '192.168.23.' || :
        ip -4 route get "$peer" || :
        ip -4 route get "$peer" from "$local_ip" || :
        ip -4 route get "$peer" from "$local_ip" oif "$nic" || :
        for name in all "$nic"; do
            echo "rp_filter $name=$(cat "/proc/sys/net/ipv4/conf/$name/rp_filter")"
        done
        echo "speed=$(cat "/sys/class/net/$nic/speed")"
        for how in "$local_ip" "$nic"; do
            echo "ICMP $node bind=$how"
            timeout 3s ping -n -I "$how" -c 1 -W 1 "$peer" || :
        done
        ip -4 neigh show to "$peer" | cut -d ' ' -f1-3,6- || :
    fi
    # Use the existing image's Python only. No devices, volumes or admin rights.
    image=quay.io/ascend/vllm-ascend:v0.23.0-openeuler
    timeout 28s docker run -i --rm --pull=never --network host --read-only \
        --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
        --memory 128m --cpus 1 --workdir / --entrypoint python "$image" \
        -I -B -S -u - "$local_ip" "$peer" "$nic" "$3" <<'PP4_CHECK'
import socket
import sys
import time

local, peer, nic, role = sys.argv[1:]
port = 20687


def pin(sock):
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, nic.encode() + b"\0")


if role == "connect":
    for mode in ("default", "source", "device"):
        with socket.socket() as sock:
            sock.settimeout(2.5)
            try:
                if mode == "device":
                    pin(sock)
                if mode != "default":
                    sock.bind((local, 0))
                sock.connect((peer, port))
                sock.sendall(b"Q")
                ok = sock.recv(1) == b"R"
                print("TCP", mode, sock.getsockname()[0], peer, "OK" if ok else "BAD")
            except OSError as exc:
                print("TCP", mode, sock.getsockname()[0], peer, "FAILED", repr(exc))
else:
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if role == "pinned":
            pin(listener)
        listener.bind((local, port))
        listener.listen(4)
        print("PP4_READY")
        deadline = time.monotonic() + 18
        while time.monotonic() < deadline:
            listener.settimeout(max(0.01, deadline - time.monotonic()))
            try:
                conn, addr = listener.accept()
            except socket.timeout:
                break
            with conn:
                if addr[0] != peer:
                    print("Unexpected source IP, ignored")
                    continue
                conn.settimeout(1)
                try:
                    if conn.recv(1) == b"Q":
                        conn.sendall(b"R")
                        print("REPLY", local, peer)
                except OSError as exc:
                    print("REPLY FAILED", repr(exc))
PP4_CHECK
    exit 0
fi
if [[ $run == link_up ]]; then
    [[ $# == 3 && $node == 53 && $3 =~ ^[237](,[237]){0,2}$ ]] || exit 2
    [[ $(hostname -s) == *-53 ]] || { echo "Unexpected host"; exit 2; }
    IFS=, read -r -a cards <<< "$3"
    seen=,
    for card in "${cards[@]}"; do
        [[ $seen != *",$card,"* ]] || exit 2
        seen+="$card,"
    done
    # Never pass a PATH-resolved executable to sudo.
    tool=/usr/bin/hccn_tool
    if [[ ! -x $tool ]]; then tool=/usr/local/Ascend/driver/tools/hccn_tool; fi
    [[ -x $tool ]] || { echo "Missing hccn_tool"; exit 2; }
    port_state() {
        local value
        value=$(timeout 4s "$tool" -i "$1" -link -g </dev/null 2>&1) || return 1
        if [[ $value =~ ^[[:space:]]*link[[:space:]_]+status[[:space:]]*:[[:space:]]*(UP|DOWN)[[:space:]]*$ ]]; then
            echo "${BASH_REMATCH[1]}"
        else
            return 1
        fi
    }
    idle_npu() {
        # Require a healthy physical card, zero AI Core use, low HBM and no process.
        timeout 8s npu-smi info </dev/null | awk -v n="$1" '
            $1=="|" && $2==n && $3=="910B4-1" && $5=="OK" { line=NR+1 }
            NR==line && $6~/^0$/ && $10~/^[0-9]+$/ && $10+0<4000 && $12=="65536" { ok=1 }
            $0 ~ ("No running processes found in NPU " n "[[:space:]]*[|]$") { idle=1 }
            END { exit !(ok && idle) }'
    }
    failed=0
    for card in "${cards[@]}"; do
        before=$(port_state "$card") || before=UNKNOWN
        printf 'card=%s before=%s\n' "$card" "$before"
        if [[ $before == UP ]]; then continue; fi
        if [[ $before != DOWN ]] || ! idle_npu "$card"; then
            echo "card=$card skipped=busy-or-unknown"
            failed=1
            continue
        fi
        # Only use pre-existing authorization for this exact command. Never prompt.
        cmd=("$tool" -i "$card" -link -s up)
        if ((EUID != 0)) && command -v sudo >/dev/null &&
            timeout 3s sudo -n -l -- "${cmd[@]}" </dev/null >/dev/null 2>&1; then
            cmd=(sudo -n -- "${cmd[@]}")
        fi
        rc=0
        timeout 6s "${cmd[@]}" </dev/null 2>&1 || rc=$?
        for delay in 1 2 3; do
            sleep "$delay"
            after=$(port_state "$card") || after=UNKNOWN
            if [[ $after == UP ]]; then break; fi
        done
        printf 'card=%s set_rc=%s after=%s\n' "$card" "$rc" "$after"
        if [[ $after == UP ]]; then
            timeout 3s "$tool" -i "$card" -speed -g </dev/null || :
        fi
        if [[ $after != UP || $rc != 0 ]]; then failed=1; fi
    done
    exit "$failed"
fi
if [[ $run == pp4_archive ]]; then
    [[ $# == 2 && $node == 53 ]] || exit 2
    # Follow the project log export path for image-owned mktemp directories.
    # Only this user's PP results, with no network, NPU, source or writable mounts.
    dir=$HOME/vllm_hetero_pp_logs
    [[ -d $dir && ! -L $dir && $dir != *,* ]] || exit 2
    image=quay.io/ascend/vllm-ascend:v0.23.0-openeuler
    timeout 95s docker run --pull=never --rm -i --read-only --network none \
        --security-opt no-new-privileges --memory 512m --cpus 1 \
        --mount "type=bind,src=$dir,dst=/logs,readonly" --workdir /logs \
        --entrypoint python "$image" -I -B -S - <<'ARCHIVE'
import base64
import collections
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

root = Path.cwd()
errors = collections.Counter()
profiles = []
starts = []
def safe(p):
    return not any(a.is_symlink() for a in (p, *p.parents)) and p.is_file()

def read(p):
    try:
        if safe(p) and p.stat().st_size < 8000000:
            result = json.loads(p.read_bytes())
            if isinstance(result, dict):
                return result
    except (ValueError, OSError) as exc:
        errors[type(exc).__name__] += 1
    return {}

def num(v):
    if type(v) in (int, float) and math.isfinite(v):
        return v

def label(v):
    return v if isinstance(v, str) and re.fullmatch(r"[a-zA-Z0-9_./-]{1,45}",v) else None

def fields(d, names):
    return [num(d.get(k)) for k in names.split()]

def token(v):
    return hashlib.sha256(str(v).encode()).hexdigest()[:20] if v else None

def receipt(ack):
    if not ack:
        return None
    identity = ack.get("identity") or {}
    return [
        token(identity.get("session")),token(identity.get("batch_id")),
        *fields(identity, "step src_rank dst_rank payload_bytes"),
        *fields(ack, "protocol ready_start_ns ready_end_ns data_ready_ns done_start_ns done_end_ns"),
    ]

def sample(row):
    shape = row.get("batch_shape") or []
    layers = row.get("layer_compute_ms") or {}
    ack = row.get("send_ack") or {}
    receive = row.get("recv_ack") or {}
    return [
        *fields(row, "step num_tokens num_reqs num_ctx_tokens num_generation_tokens compute_ms non_layer_compute_ms send_ms recv_ms send_bytes recv_bytes start_layer end_layer"),
        token(row.get("batch_id")),
        [fields(z,"query_tokens context_tokens prompt_tokens") for z in shape],
        [num(v) for v in layers.values()],
        *fields(ack, "start_ns end_ns"),
        ack.get("done_received") is True and ack.get("ready_received") is True,
        receive.get("done_sent") is True and receive.get("ready_sent") is True,
        *fields(row,"send_start_ns send_end_ns recv_start_ns recv_end_ns"),
        token(row.get("clock_domain")),token(row.get("trace_session")),
        label(row.get("comm_timing")),num(row.get("comm_scale",1)),num(row.get("tp_size",1)),
        receipt(ack),receipt(receive),num(row.get("comm_delay_ms")),
        num(row.get("execute_compute_ms")),num(row.get("sample_compute_ms")),
        *fields(row,"embedding_ms final_norm_ms lm_head_ms"),
        *fields(row,"num_ctx_requests num_generation_requests"),
    ]

def stage(p, rank):
    f = p / ("pp_stage_pp%d_tp0.jsonl" % rank)
    if not safe(f):
        return
    manifest = read(p / ("pp_manifest_pp%d_tp0.json" % rank))
    out = dict(rank=rank, complete=manifest.get("complete") is True, rows=[],
               device=label(manifest.get("identity",{}).get("device_name")),
               transport=label(manifest.get("transport")), warm=0, n=0, skipped=0, decode=0, mixed=0, max_tokens=0)
    with f.open("rb") as stream:
        for i, line in enumerate(stream):
            if i >= 16000:
                out["capped"] = True
                break
            try:
                row = json.loads(line)
                if row.get("is_warmup"):
                    out["warm"] += 1
                    continue
                if row.get("pp_size",4)!=4 or row.get("pp_rank",rank)!=rank:
                    out["skipped"] += 1
                    continue
                out["n"] += 1
                out["max_tokens"] = max(out["max_tokens"], num(row.get("num_tokens")) or 0)
                if row.get("num_generation_tokens") and row.get("num_ctx_tokens") == 0:
                    out["decode"] += 1
                    if out["decode"] > 12:
                        continue
                elif row.get("num_generation_tokens") and row.get("num_ctx_tokens"):
                    out["mixed"] += 1
                if len(out["rows"]) < 192:
                    out["rows"].append(sample(row))
            except (ValueError, AttributeError, TypeError) as exc:
                errors[type(exc).__name__] += 1
                out["skipped"] += 1
    return out

# Path.glob alone can silently hide permission failures.
roots = sorted(p for p in root.iterdir() if p.name.startswith("hetero_pp_head_"))
print("ROOTS",len(roots))
for run in roots:
    if not re.fullmatch(r"hetero_pp_head_\d{8}_\d{6}_[a-zA-Z0-9]+", run.name) or run.is_symlink():
        continue
    try:
        start = run / "start"
        plan = read(start / "plan.json")
        launch = read(start / "launch.json")
        stages = plan.get("stages") or launch.get("plan",{}).get("stages") or []
        if not stages:
            errors["missing_plan"] += 1
        if len(stages) != 4:
            continue
        exit_info = read(start / "profile_exit.json")
        entry = dict(run=run.name, hosts=len({z.get("node_ip") for z in stages}),
                     cross=[i for i in range(3) if stages[i].get("node_ip")!=stages[i+1].get("node_ip")],
                     layers=[num(z.get("layers")) for z in stages],
                     soc=[label(z.get("soc")) for z in stages],
                     fractions=[label(z.get("npu_core_fraction")) for z in stages],
                     transport=label(launch.get("transport")), ready=safe(start/"api_ready.json"),
                     exit=num(exit_info.get("returncode")), failure=safe(start/"failure.json"))
        starts.append(entry)
        parent = run / "profiles"
        if parent.is_symlink() or not parent.is_dir():
            continue
        for p in sorted(parent.iterdir()):
            if p.is_symlink() or not p.is_dir() or not re.fullmatch(r"[a-zA-Z0-9_-]+",p.name):
                continue
            m = read(p/"profile_manifest.json")
            config = read(p/"model_config.json")
            engine = m.get("engine_config") or read(p/"engine_args.json")
            prof = dict(run=run.name, name=p.name, complete=m.get("complete") is True,
                        model=label(config.get("model_type")), nl=num(config.get("num_hidden_layers")),
                        budget=num(engine.get("max_num_batched_tokens")), ack=label(m.get("comm_timing")),
                        clients=safe(p/"ttft_calibration_clients.json"), stages=[],
                        files=[f.name for f in p.iterdir() if re.fullmatch(r"(pp_|profile_|latency_|recommended_|ttft_)[a-zA-Z0-9_]+\.jsonl?",f.name)][:28])
            profiles.append(prof)
            if not safe(p/"pp_stage_pp0_tp0.jsonl"):
                sub = [v for v in p.iterdir() if not v.is_symlink() and safe(v/"pp_stage_pp0_tp0.jsonl")]
                if len(sub) == 1:
                    p = sub[0]
            for rank in range(4):
                item = stage(p,rank)
                if item is not None:
                    prof["stages"].append(item)
    except (ValueError, AttributeError, OSError, TypeError) as exc:
        errors[type(exc).__name__] += 1

if not starts:
    raise RuntimeError("No PP4 launches found in project log mount: " + str(errors))
payload = json.dumps(dict(starts=starts,profiles=profiles,errors=errors),separators=(",",":"),allow_nan=False).encode()
data = gzip.compress(payload)
print("PP4",len(starts),len(profiles),len(data),hashlib.sha256(data).hexdigest())
for i in range(0,len(data),1800):
    print("NUM",i,base64.b64encode(data[i:i+1800]).decode())
ARCHIVE
    exit 0
fi
if [[ $run == links ]]; then
    [[ $node =~ ^(53|55)$ && $# == 3 && $3 =~ ^[0-7](,[0-7]){0,7}$ ]] || exit 2
    tool=$(command -v hccn_tool || true)
    if [[ -z $tool ]]; then tool=/usr/local/Ascend/driver/tools/hccn_tool; fi
    printf 'node=%s host=%s time=%s\n' "$node" "$(hostname)" "$(date -u +%FT%TZ)"
    # The driver can still be installed when npu-smi is absent from SSH's PATH.
    driver=/usr/local/Ascend/driver/version.info
    if [[ -f $driver && -r $driver ]]; then
        awk -F= 'tolower($1) ~ /^(version|package_version|ascendhal_version)$/ {
            print "driver." $0
        }' "$driver" || echo 'driver.version.info=read_failed'
    else
        if [[ -d $driver ]]; then
            echo 'driver.version.info=directory'
        else
            echo 'driver.version.info=missing_or_unreadable'
        fi
        # Only use these read-only fallbacks when the regular manifest is gone.
        ls -ld /usr/local/bin/npu-smi /etc/ascend_install.info "$driver" "$tool" || :
        install=/etc/ascend_install.info
        prefix=/usr/local/Ascend
        if [[ -f $install && -r $install ]]; then
            awk -F= 'tolower($1) ~ /^driver_(install_path_param|version|package_version)$/ {
                print "install." $0
            }' "$install" || :
            path=$(awk -F= 'tolower($1)=="driver_install_path_param" {print $2; exit}' "$install" || :)
            if [[ $path =~ ^/[a-zA-Z0-9_/-]+$ ]]; then prefix=$path; fi
        fi
        for file in "$prefix"/driver/version.info "$prefix"/version.info \
            /usr/local/Ascend/*/driver/version.info /usr/local/Ascend/driver*/version.info \
            /usr/local/Ascend/driver/version.info/version.info /opt/Ascend/driver/version.info; do
            if [[ -f $file && -r $file ]]; then
                awk -F= 'tolower($1) ~ /^(version|package_version)$/ {print FILENAME, $0}' "$file" || :
            fi
        done
        if command -v rpm >/dev/null; then
            timeout 5s rpm -qa '*scend*river*' '*npu*driver*' 2>/dev/null || :
        elif command -v dpkg-query >/dev/null; then
            timeout 5s dpkg-query -W '*ascend*driver*' '*npu*driver*' 2>/dev/null || :
        fi
        for file in /var/lib/dkms/*[Aa]scend*/*/source /usr/src/*[Aa]scend*; do
            if [[ -d $file ]]; then printf 'dkms=%s\n' "$file"; fi
        done
        for file in /sys/module/{ascend*,drv_*,devdrv*,davinci*,hisi_hdc*,devmm*,tsdrv*,dms_*,hdcdrv*}; do
            [[ -d $file ]] || continue
            printf 'loaded=%s' "$(basename "$file")"
            if [[ -r $file/version ]]; then printf ' version=%s' "$(cat "$file/version")"; fi
            printf '\n'
        done
    fi
    smi=$(command -v npu-smi || true)
    printf 'npu-smi=%s\n' "$smi"
    for file in /usr/local/bin/npu-smi /usr/local/Ascend/driver/tools/npu-smi; do
        if [[ -f $file && -x $file ]]; then printf 'executable=%s\n' "$file"; fi
    done
    failed=0
    IFS=, read -r -a cards <<< "$3"
    for card in "${cards[@]}"; do
        printf '>>> hccn_tool -i %s -link -g\n' "$card"
        rc=0
        link=$(timeout -k 2s 6s "$tool" -i "$card" -link -g </dev/null 2>&1) || rc=$?
        printf '%s\n<<< card=%s rc=%s\n' "$link" "$card" "$rc"
        if ((rc)); then
            failed=1
            continue
        fi
        # Preserve the link result even if this driver cannot report speed.
        if grep -Eiq '^[[:space:]]*link[ _]*status[[:space:]]*:[[:space:]]*up[[:space:]]*$' <<< "$link"; then
            printf '>>> hccn_tool -i %s -speed -g\n' "$card"
            timeout -k 1s 2s "$tool" -i "$card" -speed -g </dev/null 2>&1 || rc=$?
            printf '\n<<< speed_card=%s rc=%s\n' "$card" "$rc"
        fi
    done
    exit "$failed"
fi
[[ $run =~ ^vlm-[0-9a-f]{12}$ && $node =~ ^(53|55)$ ]] || exit 2
printf 'node=%s run=%s time=%s\n' "$node" "$run" "$(date -u +%FT%TZ)"
names=("$run-pair-$node")
names+=("$run-local-$node")
running=$(timeout 5s docker ps --format '{{.Names}}')
if [[ $node == 53 ]] || grep -Fxq "$run-local-$node" <<< "$running"; then
    names+=("$run-eval")
fi
found=0
for name in "${names[@]}"; do
    if ! grep -Fxq "$name" <<< "$running"; then continue; fi
    found=1
    printf 'container=%s running\n' "$name"
    # Omit environment, full command lines and unrelated containers.
    timeout 4s docker top "$name" -eo pid,etimes,comm | head -c 4096 || true
    timeout 4s docker logs --tail 12 "$name" 2>&1 | tail -c 2048 |
        grep -Eiv 'Authorization|password|api[_-]?key|bearer |https?://[^/ ]+@' || true
    printf '\n'
done
if (( !found )); then printf 'No running container for this run on %s\n' "$node"; fi
timeout 15s npu-smi info
