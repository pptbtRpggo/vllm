#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Only the old benchmark client. Its original driver handles service cleanup.
set -euo pipefail
run=$1
[[ $run =~ ^vlm-[0-9a-f]{12}$ && ! -L $run && ! -L $run/client ]] || exit 2
cd "$run"
[[ -d client/local-equal-8-eval && -f client/local-equal-8-eval/run.log ]] || exit 3
echo 'c9655361b8192b82f76ea667d01bab3e1142643d2dd7115d57f417caa4ec571b  node.sh' | sha256sum -c -
id=$(docker inspect --format '{{.Id}}' "$run-eval")
[[ $id =~ ^[0-9a-f]{64}$ ]] || exit 4
mount=$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/results"}}{{.Source}}{{end}}{{end}}' "$id")
[[ $mount == "$(pwd -P)/client" ]] || exit 5
timeout 55s docker stop --time 40 "$id"
