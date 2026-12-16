# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$Request,
    [Parameter(Mandatory = $true)][string]$ResultDir
)

$ErrorActionPreference = "Stop"
$Job = Get-Content -LiteralPath $Request -Raw -Encoding UTF8 | ConvertFrom-Json
switch ($Job.parameters.action) {
    "smoke" {
        $Commit = (& git -C $Source rev-parse HEAD).Trim()
        if ($LASTEXITCODE -ne 0 -or $Commit -ne $Job.commit) {
            throw "Checked-out code differs from the requested commit."
        }
        $Scripts = Join-Path $Source "examples/online_serving/hetero_pp"
        foreach ($Script in @("start_hetero_pp_docker.sh", "benchmark_gsm8k.sh")) {
            if (!(Test-Path -LiteralPath (Join-Path $Scripts $Script) -PathType Leaf)) {
                throw "Missing script $Script in $Commit"
            }
        }
        Write-Output "Experiment scripts available at $Commit"
        exit 0
    }
    "inventory" {
        $Ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
        $Probe = 'hostname; lscpu | awk -F: ''/^CPU\(s\):|^Model name:/ {print}''; free -h; if command -v npu-smi >/dev/null 2>&1; then timeout 15s npu-smi info; else ls -l /dev/davinci[0-9]*; exit 2; fi'
        $Failed = $false
        $Targets = @("experiment-head", "experiment-peer")
        if ($Job.parameters.include_55 -eq $true) {
            $Targets += "experiment-55"
        }
        foreach ($Target in $Targets) {
            Write-Output "=== $Target ==="
            & $Ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 $Target $Probe
            if ($LASTEXITCODE -ne 0) {
                Write-Output "Inventory for $Target returned exit code $LASTEXITCODE"
                $Failed = $true
            }
        }
        if ($Failed) { exit 1 }
        exit 0
    }
    default {
        throw "This worker accepts smoke and inventory jobs."
    }
}
