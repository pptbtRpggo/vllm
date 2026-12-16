#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Run on the experiment host. History is input data only. Emit a fixed vocabulary
# and validated numeric settings, never command lines, paths or environment values.
set -eu
export LC_ALL=C

summarize() {
    awk -v mode="$1" '
    function describe(line,    n,fields,i,key,v,s) {
        line=tolower(line)
        if (line ~ /start_hetero_pp(_docker)?[.](sh|py)/) s="start_hetero_pp"
        else if (line ~ /sweep_qwen_pp2[.]py/) s="sweep_qwen_pp2"
        else if (line ~ /profile_edgeshard[.]sh/) s="profile_edgeshard"
        else if (line ~ /replan_ttft[.]py/) s="replan_ttft"
        else if (line ~ /profile_ttft[.]py/) s="profile_ttft"
        else if (line ~ /benchmark_gsm8k[.]sh/) s="benchmark_gsm8k"
        else if (line ~ /start_evalscope_docker[.]sh/) s="start_evalscope_docker"
        else if (line ~ /evalscope[[:space:]]+perf/) s="evalscope_perf"
        else if (line ~ /vllm[[:space:]]+serve|vllm.entrypoints.openai.api_server/) s="vllm_serve"
        else if (line ~ /vllm::enginecore|vllmenginecor/) s="vllm_engine"
        else if (line ~ /check_tcp_bandwidth[.]py|iperf3/) s="bandwidth_test"
        else if (line ~ /check_cpu_gloo/) s="cpu_gloo_check"
        else if (line ~ /monitor_npu|npu-smi[[:space:]]+info/) s="npu_monitor"
        else if (line ~ /hccn_tool/) s="hccn_tool"
        else if (line ~ /docker[[:space:]]+logs/) s="docker_logs"
        else if (line ~ /docker[[:space:]]+ps/) s="docker_ps"
        else if (line ~ /docker[[:space:]]+exec/) s="docker_exec"
        else if (line ~ /docker[[:space:]]+(stop|rm|kill)/) s="docker_cleanup"
        else if (line ~ /docker[[:space:]]+run/) s="docker_run"
        else return ""
        if (line ~ /qwen2[.]5[-_.]?7b/) s=s " Qwen2.5-7B"
        else if (line ~ /codellama[-_.]?34b/) s=s " CodeLlama-34B"
        gsub(/["\047=]/," ",line)
        n=split(line,fields,/[[:space:]]+/)
        for (i=1;i<=n;i++) {
            key=fields[i]
            v=fields[i+1]
            if (key ~ /^--(profile|replan-ttft|verify-overlap|fixed-output|dry-run|shell|no-async-scheduling|async-scheduling)$/)
                s=s " " key
            else if (key=="--transport" && v ~ /^(gloo|hccl)$/ ||
                     key=="--ttft-metric" && v ~ /^(p90|p99|mean)$/)
                s=s " " key "=" v
            else if (key ~ /^--(pp-size|layers|devices|npu-core-fractions|profile-ttft|profile-closed-loop|profile-requests|output-tokens|max-model-len|max-num-batched-tokens|max-num-seqs|gpu-memory-utilization|number|warmup-num|max-tokens|min-tokens|pipeline-parallel-size|tensor-parallel-size)$/ &&
                     length(v)<=40 && v ~ /^[0-9]+([,.:\/][0-9]+)*$/)
                s=s " " key "=" v
            else if (key=="--parallel")
                while (i<n && fields[i+1] ~ /^[0-9]+$/ && length(fields[i+1])<=6)
                    s=s " --parallel=" fields[++i]
        }
        return s
    }
    mode=="history" {
        if ($0 ~ /^#[0-9]+$/ && length($0)==11) { stamp=substr($0,2); next }
        if ($0 ~ /^: [0-9]+:[0-9]+;/) { split($0,t,":"); stamp=t[2]+0 }
        if ($0 ~ /\\$/) { sub(/\\$/,""); prev=prev $0 " "; next }
        desc=describe(prev $0)
        if (desc!="") print NR, (stamp ? stamp : "-"), desc
        prev=stamp=""
        next
    }
    mode=="live" && $1 ~ /^[0-9]+$/ && $2 !~ /^(awk|mawk|gawk|grep|rg|sed)$/ {
        desc=describe($0)
        if (desc!="") print "elapsed_s=" $1, desc
    }'
}

date -u '+checked_utc=%Y-%m-%dT%H:%M:%SZ'
for file in .bash_history .zsh_history; do
    path="$HOME/$file"
    if [ -f "$path" ] && [ -r "$path" ] && [ ! -L "$path" ]; then
        echo "$file: recent matches (line, Unix time if saved, activity)"
        tail -n 150 "$path" | summarize history | tail -n 25
    else
        echo "$file: unavailable"
    fi
done
echo "Current SSH account: active experiment commands"
ps -u "$(id -u)" -o etimes=,comm=,args= -ww | summarize live | head -n 30
