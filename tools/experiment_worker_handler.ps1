# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Installed api-7 workers supply three positional paths. Other modes are named.
[CmdletBinding(DefaultParameterSetName = "Job", PositionalBinding = $false)]
param(
    [Parameter(Mandatory = $true, ParameterSetName = "Job", Position = 0)][string]$Source,
    [Parameter(Mandatory = $true, ParameterSetName = "Job", Position = 1)][string]$Request,
    [Parameter(Mandatory = $true, ParameterSetName = "Job", Position = 2)][string]$ResultDir,
    [Parameter(ParameterSetName = "Job")][switch]$ModelPaths,
    [Parameter(Mandatory = $true, ParameterSetName = "Progress")][string]$ProgressRun,
    [Parameter(Mandatory = $true, ParameterSetName = "Retire")][string]$RetireClient,
    [Parameter(Mandatory = $true, ParameterSetName = "Edge")][switch]$EdgeShard,
    [Parameter(ParameterSetName = "Edge")][string]$QueuedRequest
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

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

if ($RetireClient) {
    if ($RetireClient -cnotmatch '\Avlm-[a-f0-9]{12}\z') { throw "Invalid run ID" }
    $Ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
    $Login = Find-ExperimentSshTarget $Ssh "experiment-head" "141.147.135.53"
    if (!$Login) { throw "Missing SSH login for 53" }
    $Stop = Get-Content -LiteralPath (Join-Path $PSScriptRoot "retire_eval.sh") -Encoding ASCII
    $Stop | & $Ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=12 $Login "tr -d '\015' | timeout 75s bash -s -- $RetireClient"
    exit $LASTEXITCODE
}

if ($ProgressRun) {
    if ($ProgressRun -cnotmatch '\Avlm-[a-f0-9]{12}\z') { throw "Invalid run ID" }
    $Ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
    $Login = Find-ExperimentSshTarget $Ssh "experiment-head" "141.147.135.53"
    if (!$Login) { throw "Missing SSH login for 53" }
    $Options = @("-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2")
    $Probe = Get-Content -LiteralPath (Join-Path $PSScriptRoot "experiment_progress.sh") -Encoding ASCII
    $Probe | & $Ssh @Options $Login "tr -d '\015' | timeout 15s bash -s -- $ProgressRun"
    exit $LASTEXITCODE
}

# Resolve SSH targets locally for both manual and installed EdgeShard runs.
if ($EdgeShard) {
    $Ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
    $Plan = $null
    if ($QueuedRequest) {
        $Plan = (Get-Content -LiteralPath $QueuedRequest -Raw -Encoding UTF8 | ConvertFrom-Json).parameters
    }
    $HeadLogin = "unused"
    $PeerLogin = "unused"
    # A local full-card profile can only target 55, even on older queued plans.
    $Local55 = $Plan -and $Plan.topology -eq "local" -and (
        $Plan.local_host -eq "55" -or $null -ne $Plan.cann_nodes
    )
    if (!$Local55) {
        $HeadLogin = Find-ExperimentSshTarget $Ssh "experiment-head" "141.147.135.53"
    }
    if (!$Plan -or $Plan.topology -ne "local" -or $Local55) {
        $PeerLogin = Find-ExperimentSshTarget $Ssh "experiment-55" "141.147.135.55"
    }
    if (!$HeadLogin -or !$PeerLogin) { throw "Missing SSH login for 53 or 55" }
    $RunArgs = @($HeadLogin, $PeerLogin)
    if ($Plan -and $Plan.topology -eq "triple") {
        $Third = Find-ExperimentSshTarget $Ssh "experiment-peer" "141.147.135.63"
        if (!$Third) { throw "Missing SSH login for 63" }
        $RunArgs += @("--third", $Third)
    }
    if ($QueuedRequest) { $RunArgs += @("--queued", $QueuedRequest) }
    & py -3 -u (Join-Path $PSScriptRoot "vlm_edgeshard.py") @RunArgs
    exit $LASTEXITCODE
}

$Job = Get-Content -LiteralPath $Request -Raw -Encoding UTF8 | ConvertFrom-Json
switch ($Job.parameters.action) {
    { $_ -in @("service_pair", "release_replica") } {
        if ($Job.parameters.host -cne "55") { throw "Invalid replica host" }
        $Op = "service_pair 55"
        if ($Job.parameters.action -ceq "release_replica") {
            $Card = [string]$Job.parameters.card
            $Pin = [string]$Job.parameters.pin
            $Until = [string]$Job.parameters.expires
            if ($Card -cnotmatch '\A[01]\z' -or $Pin -cnotmatch '\A[a-f0-9]{64}\z' -or $Until -cnotmatch '\A[0-9]{10}\z') {
                throw "Invalid replica request"
            }
            $Op = "release_replica 55 $Card $Pin $Until"
        }
        $Ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
        $Login = Find-ExperimentSshTarget $Ssh "experiment-55" "141.147.135.55"
        if (!$Login) { throw "Missing SSH login for 55" }
        $Probe = Get-Content -LiteralPath (Join-Path $PSScriptRoot "experiment_status.sh") -Encoding ASCII
        $Probe | & $Ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 $Login "tr -d '\015' | timeout 150s bash -s -- $Op"
        exit $LASTEXITCODE
    }
    "pp4_network" {
        $Ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
        $HeadLogin = Find-ExperimentSshTarget $Ssh "experiment-head" "141.147.135.53"
        $PeerLogin = Find-ExperimentSshTarget $Ssh "experiment-55" "141.147.135.55"
        if (!$HeadLogin -or !$PeerLogin) { throw "Missing SSH login for 53 or 55" }
        & py -3 -u (Join-Path $PSScriptRoot "vlm_edgeshard.py") $HeadLogin $PeerLogin --check-pp4-network
        exit $LASTEXITCODE
    }
    "hccn_up" {
        $Cards = $Job.parameters.cards -join ","
        if ($Job.parameters.host -cne "53" -or $Cards -cnotmatch '\A[237](,[237]){0,2}\z') {
            throw "Invalid maintenance host or NPU IDs"
        }
        $Ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
        $Login = Find-ExperimentSshTarget $Ssh "experiment-head" "141.147.135.53"
        if (!$Login) { throw "Missing SSH login for 53" }
        $Script = Get-Content -LiteralPath (Join-Path $PSScriptRoot "experiment_status.sh") -Encoding ASCII
        $Script | & $Ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 $Login "tr -d '\015' | timeout 150s bash -s -- link_up 53 $Cards"
        exit $LASTEXITCODE
    }
    "pp4_archive" {
        if ($Job.parameters.host -cne "53") { throw "Invalid archive host" }
        $Ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
        $Login = Find-ExperimentSshTarget $Ssh "experiment-head" "141.147.135.53"
        if (!$Login) { throw "Missing SSH login for 53" }
        $Probe = Get-Content -LiteralPath (Join-Path $PSScriptRoot "experiment_status.sh") -Encoding ASCII
        $Probe | & $Ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 $Login "tr -d '\015' | timeout 110s bash -s -- pp4_archive 53"
        exit $LASTEXITCODE
    }
    "hccn_links" {
        $Node = $Job.parameters.host
        if ($Node -ceq "53") { $TargetAlias = "experiment-head" }
        elseif ($Node -ceq "55") { $TargetAlias = "experiment-55" }
        else { throw "Unknown link host" }
        $Cards = $Job.parameters.cards -join ","
        if ($Cards -cnotmatch '\A[0-7](,[0-7]){0,7}\z') { throw "Invalid NPU IDs" }
        $Ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
        $Login = Find-ExperimentSshTarget $Ssh $TargetAlias "141.147.135.$Node"
        if (!$Login) { throw "Missing SSH login for $Node" }
        $Probe = Get-Content -LiteralPath (Join-Path $PSScriptRoot "experiment_status.sh") -Encoding ASCII
        $Probe | & $Ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 $Login "tr -d '\015' | timeout 75s bash -s -- links $Node $Cards"
        exit $LASTEXITCODE
    }
    "live_status" {
        $Node = $Job.parameters.host
        $RunId = (Get-Content -LiteralPath (Join-Path $ResultDir "live.json") -Raw -Encoding UTF8 | ConvertFrom-Json).run
        if ($RunId -cnotmatch '\Avlm-[a-f0-9]{12}\z') { throw "Invalid run ID" }
        if ($Node -ceq "53") { $TargetAlias = "experiment-head" }
        elseif ($Node -ceq "55") { $TargetAlias = "experiment-55" }
        else { throw "Unknown status host" }
        $Ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
        $Login = Find-ExperimentSshTarget $Ssh $TargetAlias "141.147.135.$Node"
        if (!$Login) { throw "Missing SSH login for $Node" }
        $Options = @("-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2")
        $Probe = Get-Content -LiteralPath (Join-Path $PSScriptRoot "experiment_status.sh") -Encoding ASCII
        $Probe | & $Ssh @Options $Login "tr -d '\015' | timeout 50s bash -s -- $RunId $Node"
        exit $LASTEXITCODE
    }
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
    { $_ -in @("inventory", "recent_experiments") } {
        $Ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
        $Recent = $Job.parameters.action -eq "recent_experiments"
        $Options = @("-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2")
        if ($Recent) {
            # The installed probe runs on the host. Never fetch or execute a queued script.
            $Activity = Get-Content -LiteralPath (Join-Path $PSScriptRoot "recent_experiments.sh") -Encoding ASCII
            $RemoteProbe = "tr -d '\015' | timeout 20s sh -s"
            if ($ModelPaths) { $RemoteProbe += " -- --models" }
        }
        else {
            $Probe = 'hostname; lscpu | awk -F: ''/^CPU\(s\):|^Model name:/ {print}''; free -h; if command -v npu-smi >/dev/null 2>&1; then timeout 15s npu-smi info; else ls -l /dev/davinci[0-9]*; exit 2; fi'
        }
        $Failed = $false
        $Targets = @(@{ alias = "experiment-head"; address = "141.147.135.53" })
        if (!$Recent -or $ModelPaths) {
            $Targets += @{ alias = "experiment-peer"; address = "141.147.135.63" }
        }
        if ($Recent -or $Job.parameters.include_55 -eq $true -or $Job.parameters.host -eq "55") {
            $Targets += @{ alias = "experiment-55"; address = "141.147.135.55" }
        }
        if (!$Recent -and $Job.parameters.host) {
            $Address = "141.147.135." + $Job.parameters.host
            $Targets = @($Targets | Where-Object { $_.address -eq $Address })
            if ($Targets.Count -ne 1) { throw "Unknown inventory host" }
        }
        foreach ($Target in $Targets) {
            Write-Output "=== $($Target.address) ==="
            $Login = Find-ExperimentSshTarget $Ssh $Target.alias $Target.address
            if (!$Login) {
                Write-Output "No matching SSH login in local config or PowerShell history."
                $Failed = $true
                continue
            }
            if ($Recent) {
                $Activity | & $Ssh @Options $Login $RemoteProbe
            }
            elseif ($Job.parameters.host -cin @("53", "55", "63")) {
                $Node = $Job.parameters.host
                $Inventory = Get-Content -LiteralPath (Join-Path $PSScriptRoot "experiment_status.sh") -Encoding ASCII
                $Limit = if ($Node -eq '63') { '210s' } else { '110s' }
                $Inventory | & $Ssh @Options $Login "tr -d '\015' | timeout -k 3s $Limit bash -s -- pp3_inventory $Node"
            }
            else {
                & $Ssh -n @Options $Login $Probe
            }
            if ($LASTEXITCODE -ne 0) {
                Write-Output "SSH check exited with code $LASTEXITCODE"
                $Failed = $true
            }
        }
        if ($Failed) { exit 1 }
        exit 0
    }
    default {
        throw "Unsupported experiment worker action."
    }
}
