#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Installed read-only probes for a selected PP host.
set -euo pipefail
export LC_ALL=C
run=$1 node=$2
if [[ $run == links ]]; then
    [[ $node =~ ^(53|55)$ && $# == 3 && $3 =~ ^[0-7](,[0-7]){0,7}$ ]] || exit 2
    tool=$(command -v hccn_tool || true)
    if [[ -z $tool ]]; then tool=/usr/local/Ascend/driver/tools/hccn_tool; fi
    printf 'node=%s host=%s time=%s\n' "$node" "$(hostname)" "$(date -u +%FT%TZ)"
    # The driver can still be installed when npu-smi is absent from SSH's PATH.
    driver=/usr/local/Ascend/driver/version.info
    if [[ -r $driver ]]; then
        awk -F= 'tolower($1) ~ /^(version|package_version|ascendhal_version)$/ {
            print "driver." $0
        }' "$driver" || echo 'driver.version.info=read_failed'
    else
        echo 'driver.version.info=missing_or_unreadable'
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
