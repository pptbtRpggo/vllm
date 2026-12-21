#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# History is data only. The private worker also requests literal model paths.
set -eu
export LC_ALL=C
models=0
if [ "${1:-}" = --models ]; then models=1; fi

summarize() {
    awk -v mode="$1" -v models="$models" '
    # Never evaluate shell expressions, source history or expand arbitrary vars.
    function literal(t,    q,end) {
        sub(/^[[:space:]]+/, "", t)
        q=substr(t,1,1)
        if (q=="\"" || q=="\047") {
            t=substr(t,2)
            end=index(t,q)
            if (!end) return ""
            t=substr(t,1,end-1)
        } else sub(/[[:space:];|&].*/, "", t)
        if (t ~ /^\$\{?(HOST_MODEL_DIR|MODEL_DIR|MODEL_PATH|MODEL)\}?$/) {
            gsub(/[{}$]/,"",t)
            return paths[t]
        }
        if (t ~ /^~\//) t=ENVIRON["HOME"] substr(t,2)
        if (t ~ /^\$HOME\//) t=ENVIRON["HOME"] substr(t,6)
        sub(/\/+$/, "", t)
        if (t !~ /^\// || t ~ /[[:cntrl:]$`<>|;&*?\\@]/ ||
            t ~ /\/\.\.?($|\/)/ || t ~ /\/\//) return ""
        return t
    }
    function describe(line,    n,fields,i,key,v,s,raw,path,var) {
        raw=line
        if (models && match(raw,/(^|[[:space:];])(HOST_MODEL_DIR|MODEL_DIR|MODEL_PATH|MODEL)=/)) {
            var=substr(raw,RSTART,RLENGTH-1)
            sub(/^[[:space:];]/,"",var)
            paths[var]=literal(substr(raw,RSTART+RLENGTH))
        }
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
            else if (models && key ~ /^--(head|middle|peer)$/ && v ~ /^[0-9.]+$/ ||
                     models && key ~ /^--(head|middle|peer)-soc$/ && v ~ /^(910b|310p)$/ ||
                     key=="--transport" && v ~ /^(gloo|hccl)$/ ||
                     key=="--ttft-metric" && v ~ /^(p90|p99|mean)$/)
                s=s " " key "=" v
            else if (key ~ /^--(pp-size|layers|devices|npu-core-fractions|profile-ttft|profile-closed-loop|profile-requests|output-tokens|max-model-len|max-num-batched-tokens|max-num-seqs|gpu-memory-utilization|number|warmup-num|max-tokens|min-tokens|pipeline-parallel-size|tensor-parallel-size)$/ &&
                     length(v)<=40 && v ~ /^[0-9]+([,.:\/][0-9]+)*$/)
                s=s " " key "=" v
            else if (key=="--parallel")
                while (i<n && fields[i+1] ~ /^[0-9]+$/ && length(fields[i+1])<=6)
                    s=s " --parallel=" fields[++i]
        }
        if (models && s ~ /^(start_hetero_pp|sweep_qwen_pp2|profile_edgeshard|vllm_serve)/) {
            if (match(raw,/[[:space:]]--model(=|[[:space:]]+)/))
                path=literal(substr(raw,RSTART+RLENGTH))
            else if (match(raw,/vllm[[:space:]]+serve[[:space:]]+/))
                path=literal(substr(raw,RSTART+RLENGTH))
            else if (s ~ /^start_hetero_pp/) path=paths["HOST_MODEL_DIR"]
            if (path!="") s=s "\t--model=" path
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

recent() {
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
}

if [ "$models" -eq 0 ]; then recent; exit 0; fi
summary=$(recent)
printf '%s\n' "$summary"

# Read just the model metadata, even on hosts without jq or a Python runtime.
# Track JSON objects so vision and decoder depths are never interchanged.
describe_model() {
    awk -v dir="$1" '
    {
        text=$0
        while (match(text, /"([^"\\]|\\.)*"|[{}:,]|[0-9]+/)) {
            tok=substr(text,RSTART,RLENGTH)
            text=substr(text,RSTART+RLENGTH)
            if (tok=="{") {
                depth++
                if (depth==2) section=key
                if (depth==2 && key=="vision_config") vision=1
                key=""
            } else if (tok=="}") {depth--; key=""}
            else if (tok==",") key=""
            else if (tok==":") continue
            else if (key=="") key=tok
            else if (key=="architectures" && depth==1 && tok ~ /^"[A-Za-z0-9_]+"$/ && !arch)
                arch=tok
            else if (key=="model_type" && depth==1 && tok ~ /^"[A-Za-z0-9_.-]+"$/)
                model=tok
            else if (key=="num_hidden_layers" && tok ~ /^[0-9]+$/) {
                if (depth==1) layers=tok
                if (depth==2 && section=="text_config") decoder=tok
            }
            if (key ~ /^"/) key=substr(key,2,length(key)-2)
        }
    }
    END {
        if (arch || model) printf "model_dir=%s architecture=%s model_type=%s text_layers=%s vision_config=%s\n",
            dir, (arch ? arch : "?"), (model ? model : "?"),
            (decoder ? decoder : (layers ? layers : "?")), (vision ? "yes" : "no")
    }' "$1/config.json"
}

echo "Model directories and adjacent checkpoints"
printf '%s\n' "$summary" | awk -F '\t--model=' 'NF==2 {print $2}' |
while IFS= read -r dir; do
    if [ -f "$dir/config.json" ] && [ ! -L "$dir/config.json" ]; then
        parent=${dir%/*}
        if [ -n "$parent" ]; then printf '%s\n' "$parent"; fi
    fi
done | {
    # The configured model roots are also useful with a short/unsaved history.
    cat
    printf '%s\n' /ssd1/models /home/models
} | sort -u | while IFS= read -r parent; do
    [ -d "$parent" ] || continue
    for dir in "$parent"/*; do
        [ -d "$dir" ] && [ ! -L "$dir" ] || continue
        [ -f "$dir/config.json" ] && [ -r "$dir/config.json" ] && [ ! -L "$dir/config.json" ] || continue
        case "$dir" in *[[:cntrl:]]*) continue ;; esac
        describe_model "$dir" || echo "Unable to read model metadata"
    done
done
