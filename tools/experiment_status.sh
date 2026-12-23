#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Installed read-only probes for a selected PP host.
set -euo pipefail
export LC_ALL=C
run=$1 node=$2
if [[ $run == pp4_archive ]]; then
    [[ $# == 2 && $node == 53 ]] || exit 2
    # Read only known experiment artifacts. No command lines, prompts or model paths.
    cd -- "$HOME"
    shopt -s nullglob
    roots=()
    for dir in vllm_hetero_pp_logs vlm-*/results vllm*/output; do
        [[ -d $dir && ! -L $dir && ! -L ${dir%%/*} ]] || continue
        [[ $dir =~ ^[a-zA-Z0-9_./-]+$ ]] && roots+=("$dir")
    done
    printf 'archive roots=%d default=%s\n' "${#roots[@]}" "$(test -d vllm_hetero_pp_logs && echo yes || echo no)"
    ((${#roots[@]})) || exit 0
    # Only numeric timing fields and short schema labels leave the host.
    find "${roots[@]}" -maxdepth 10 -type f \( -name 'pp_stage_pp?_tp0.jsonl' \
        -o -name 'pp_manifest_pp?_tp0.json' -o -name 'pp_profile_failure_pp?_tp0.json' \
        -o -name 'profile_manifest.json' -o -name 'model_config.json' -o -name 'plan.json' \
        -o -name 'launch.json' -o -name 'recommended_hetero_plan.json' \
        -o -name 'benchmark*.json' -o -name '*.db' -o -name 'api_ready.json' \
        -o -name 'profile_exit.json' -o -name 'run.log' -o -name 'server.log' \) \
        -print0 | (
        files=0 traces=0 denied=0
        while IFS= read -r -d '' file; do
            [[ $file =~ ^[A-Za-z0-9_./:+-]+$ ]] || continue
            ((files+=1))
            leaf=${file##*/}
            if [[ ! -r $file ]]; then
                ((denied+=1))
                continue
            fi
            case $leaf in
                pp_stage_pp?_tp0.jsonl)
                    ((traces+=1))
                    # Reject two-stage runs on the first row. Keep the sample count
                    # even if the optional bounded per-batch preview fills up.
                    awk -v path="$file" '
                    function field(k, t) {
                        if (!match($0, "\"" k "\"[ \t]*:[ \t]*\"?[0-9a-zA-Z._/-]+"))
                            return "-"
                        t=substr($0,RSTART,RLENGTH)
                        sub(/^[^:]+:[ \t]*"?/,"",t)
                        return t
                    }
                    NR==1 {
                        if(field("pp_size")=="2") exit
                        print "TRACE",path,field("pp_size"),field("transport"),
                            field("start_layer"),field("end_layer"),substr(field("trace_session"),1,12)
                        keep=1
                    }
                    keep {
                        if(field("is_warmup")=="true"){warm++;next}
                        t=field("num_tokens")+0
                        p=field("num_ctx_tokens")
                        d=field("num_generation_tokens")
                        kind=(p=="-"||d=="-")?"unknown":(p+0>0?(d+0>0?"mixed":"prefill"):"decode")
                        n[kind]++
                        if(t>big[kind]) big[kind]=t
                        if ($0 ~ /"batch_shape" *: *\[\{/) shape++
                        if ($0 ~ /"layer_compute_ms" *: *\{"[0-9]/) layers++
                        if (field("compute_ms")+0>0) calc++
                        if (field("send_ms")+0>0) send++
                        if (n[kind]<=96 && (kind!="decode" || n[kind]<=3))
                            print "B",field("step"),substr(field("batch_id"),1,14),kind,t,p,d,
                                field("num_reqs"),field("compute_ms"),field("send_ms"),
                                field("send_bytes"),field("recv_ms")
                    }
                    END {if(keep) {
                        print "TOTAL",NR,warm+0,shape+0,layers+0,calc+0,send+0
                        for(k in n) print "PHASE",k,n[k],big[k]+0
                    }}' "$file" || echo 'unreadable trace'
                    ;;
                profile_manifest.json|model_config.json|plan.json|launch.json|recommended_hetero_plan.json|pp_manifest_pp?_tp0.json)
                    awk -v path="$file" '
                    /"(pp_size|pipeline_parallel_size|transport|num_hidden_layers|model_type|device_name|npu_core_fraction|max_num_batched_tokens|complete|num_layers|layers|num_layers_per_stage|record_count|measured_records|returncode|profile_and_planning_completed)"/ {
                        while(match($0,/"(pp_size|pipeline_parallel_size|transport|num_hidden_layers|model_type|device_name|npu_core_fraction|max_num_batched_tokens|complete|num_layers|layers|num_layers_per_stage|record_count|measured_records|returncode|profile_and_planning_completed)" *: *"?[0-9A-Za-z._\/-]+/)) {
                            s=substr($0,RSTART,RLENGTH)
                            $0=substr($0,RSTART+RLENGTH)
                            gsub(/[ "]/,"",s)
                            if(s~/^(pp_size|pipeline_parallel_size):2$/) {v="";exit}
                            if(length(s)<60 && (!seen[s]++ || s~/^(npu_core_fraction|layers|num_layers):/))
                                v=v " " s
                        }
                    }
                    END {if(v!="" && v!~/(pp_size|pipeline_parallel_size):2( |$)/) print "META",path,substr(v,1,450)}' "$file" || :
                    ;;
                *) printf 'FILE %s\n' "$file" ;;
            esac
        done
        printf 'FOUND files=%d traces=%d unreadable=%d\n' "$files" "$traces" "$denied"
    ) | awk '
        /^FILE / {n=split($2,a,"/");tot[a[n]]++;if(tot[a[n]]>3)next}
        /^B / {if(++b>1800)next}
        /^META / && /\/model_config.json/ && !/num_hidden_layers:48/ {next}
        /^META / && /^META vlm-/ && !/(pp_size:4|pipeline_parallel_size:4|num_hidden_layers:48)/ {next}
        {print}
        END {for(k in tot) print "FILES",k,tot[k];print "preview_rows",b+0}'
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
