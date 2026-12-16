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
    default {
        throw "This worker is configured for smoke jobs. Supply the local experiment handler for NPU jobs."
    }
}
