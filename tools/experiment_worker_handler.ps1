# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$Request,
    [Parameter(Mandatory = $true)][string]$ResultDir
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$Job = Get-Content -LiteralPath $Request -Raw -Encoding UTF8 | ConvertFrom-Json

function Find-ExperimentSshTarget($Ssh, $Alias, $Address) {
    $AliasHost = & $Ssh -G $Alias 2>$null | Where-Object { $_ -eq "hostname $Address" }
    if ($AliasHost) { return $Alias }

    $SshConfig = & $Ssh -G $Address 2>$null
    $DefaultUser = $SshConfig | Where-Object { $_ -like "user *" } | Select-Object -First 1
    # Windows OpenSSH may include the domain in its implicit default user.
    if ($DefaultUser -and $DefaultUser.Substring(5).Split("\")[-1] -ne $env:USERNAME) {
        return $Address
    }
    $HistoryDir = Join-Path $env:APPDATA "Microsoft\Windows\PowerShell\PSReadLine"
    $HistoryFiles = Get-ChildItem -LiteralPath $HistoryDir -Filter "*_history.txt" -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending
    $AddressPattern = [regex]::Escape($Address)
    $Pattern = '(?i)(?:^|\s)ssh(?:\.exe)?\s+.*?(?<![\w.@-])([\w.-]+)@' + $AddressPattern + '(?=\s|$|[''"])'
    foreach ($HistoryFile in $HistoryFiles) {
        $Lines = @(Get-Content -LiteralPath $HistoryFile.FullName -Tail 2000 -ErrorAction SilentlyContinue)
        [array]::Reverse($Lines)
        foreach ($Line in $Lines) {
            if ($Line -match $Pattern) { return "$($Matches[1])@$Address" }
        }
    }
    return $null
}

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
        $Targets = @(
            @{ alias = "experiment-head"; address = "141.147.135.53" },
            @{ alias = "experiment-peer"; address = "141.147.135.63" }
        )
        if ($Job.parameters.include_55 -eq $true) {
            $Targets += @{ alias = "experiment-55"; address = "141.147.135.55" }
        }
        foreach ($Target in $Targets) {
            Write-Output "=== $($Target.address) ==="
            $Login = Find-ExperimentSshTarget $Ssh $Target.alias $Target.address
            if (!$Login) {
                Write-Output "No matching SSH login in local config or PowerShell history."
                $Failed = $true
                continue
            }
            & $Ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 $Login $Probe
            if ($LASTEXITCODE -ne 0) {
                Write-Output "SSH inventory exited with code $LASTEXITCODE"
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
