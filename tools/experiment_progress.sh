#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Both topologies run the EvalScope client on 53. Read its existing bind mount.
set -euo pipefail
export LC_ALL=C
run=$1
[[ $run =~ ^vlm-[0-9a-f]{12}$ ]] || exit 2
[[ -d $run/client && ! -L $run && ! -L $run/client ]] || exit 3
cd "$run/client"
latest=
for dir in *-warmup *-eval; do
    [[ $dir =~ ^(local|pair)-(edge|equal)-(8|12|16|24|64|96)-(warmup|eval)$ ]] || continue
    [[ -d $dir && ! -L $dir ]] || continue
    if [[ -z $latest || $dir -nt $latest ]]; then latest=$dir; fi
done
if [[ -z $latest ]]; then echo 'no-client-directory'; exit 0; fi
group=${latest%-*}
printf 'group=%s\n' "$group"
for part in warmup eval; do
    dir="$group-$part"
    file="$dir/run.log"
    [[ -d $dir && ! -L $dir ]] || continue
    printf 'phase=%s\n' "$part"
    if [[ -f $file && ! -L $file ]]; then
        stat -c 'bytes=%s mtime=%Y' -- "$file"
        # Never return prompts, generated text, command lines or credentials.
        tail -c 32768 -- "$file" | tr '\r' '\n' |
            grep -E '([0-9]+%.*[0-9]+/(100|400)([^0-9]|$)|(100|400) */ *[0-9]+ */ *[0-9]+)' |
            tail -n 4 | cut -c 1-512 || true
    else
        echo 'no-readable-log'
    fi
done
# Container logs are secondary evidence only. Never send an inference request.
printf 'service\n'
timeout 5s docker logs --tail 150 "$run-${group%%-*}-53" 2>&1 |
    grep -Eo '(Avg prompt throughput|Avg generation throughput|Running|Waiting): [0-9.]+' |
    tail -n 4 || true
