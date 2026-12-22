#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# This installed probe accepts only the active run ID and one known host.
set -euo pipefail
export LC_ALL=C
run=$1 node=$2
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
