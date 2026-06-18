param(
  [Parameter(Mandatory=$true)][int]$Seed,
  [Parameter(Mandatory=$true)][string]$Method,
  [string]$Config = "configs\pacs_pretrained_unfrozen_active_sparse30_pami_baselines.yaml",
  [string]$Python = "C:\Users\zhang\anaconda3\envs\pytorch\python.exe",
  [int]$StartBelowC = 55,
  [int]$StartWaitSeconds = 30,
  [int]$MaxStartWaitMinutes = 20,
  [switch]$WaitForNoComputeProcesses,
  [int]$GpuBusyWaitSeconds = 30,
  [int]$MaxGpuBusyWaitMinutes = 0,
  [int]$ThresholdC = 65,
  [int]$MaxPowerW = 105,
  [int]$PollSeconds = 10,
  [int]$Consecutive = 3
)

$ErrorActionPreference = "Stop"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:64"
$logDir = "results\gpu_guard_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$guardLog = Join-Path $logDir "seed${Seed}_${Method}_${stamp}.guard.log"

if ($WaitForNoComputeProcesses) {
  $busyWaitSeconds = [Math]::Max(1, $GpuBusyWaitSeconds)
  $maxBusyChecks = [int]::MaxValue
  if ($MaxGpuBusyWaitMinutes -gt 0) {
    $maxBusyChecks = [Math]::Max(1, [int](($MaxGpuBusyWaitMinutes * 60) / $busyWaitSeconds))
  }
  for ($check = 1; $check -le $maxBusyChecks; $check++) {
    $apps = @(& nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>$null)
    $apps = @($apps | Where-Object { ($_ -as [string]).Trim().Length -gt 0 })
    if ($apps.Count -eq 0) {
      "[$(Get-Date -Format o)] GPU compute process preflight clear check=$check" |
        Tee-Object -FilePath $guardLog -Append
      break
    }
    "[$(Get-Date -Format o)] waiting for existing GPU compute processes check=$check/$maxBusyChecks apps=$($apps -join ' | ')" |
      Tee-Object -FilePath $guardLog -Append
    if ($check -eq $maxBusyChecks) {
      "[$(Get-Date -Format o)] refusing to start: GPU compute processes remained active" |
        Tee-Object -FilePath $guardLog -Append
      exit 97
    }
    Start-Sleep -Seconds $busyWaitSeconds
  }
}

$maxStartChecks = [Math]::Max(1, [int](($MaxStartWaitMinutes * 60) / [Math]::Max(1, $StartWaitSeconds)))
for ($check = 1; $check -le $maxStartChecks; $check++) {
  $preTempText = (& nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
  $preTemp = 0
  [void][int]::TryParse(($preTempText -as [string]).Trim(), [ref]$preTemp)
  "[$(Get-Date -Format o)] preflight temp=${preTemp}C target_below=${StartBelowC}C check=$check/$maxStartChecks" |
    Tee-Object -FilePath $guardLog -Append
  if ($preTemp -lt $StartBelowC) {
    break
  }
  if ($check -eq $maxStartChecks) {
    "[$(Get-Date -Format o)] refusing to start: GPU did not cool below ${StartBelowC}C" |
      Tee-Object -FilePath $guardLog -Append
    exit 98
  }
  Start-Sleep -Seconds $StartWaitSeconds
}

$args = @(
  "-m", "fedgeo.train",
  "--config", $Config,
  "--seeds", "$Seed",
  "--methods", $Method
)

"[$(Get-Date -Format o)] starting seed=$Seed method=$Method threshold=${ThresholdC}C max_power=${MaxPowerW}W consecutive=$Consecutive poll=${PollSeconds}s" |
  Tee-Object -FilePath $guardLog
$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $Python
$psi.Arguments = ($args -join " ")
$psi.WorkingDirectory = (Get-Location).Path
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true

$proc = New-Object System.Diagnostics.Process
$proc.StartInfo = $psi
[void]$proc.Start()

$hotCount = 0
$powerCount = 0
while (-not $proc.HasExited) {
  Start-Sleep -Seconds $PollSeconds
  $gpuText = (& nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
  $parts = @()
  if ($gpuText) {
    $parts = ($gpuText -as [string]).Split(",") | ForEach-Object { $_.Trim() }
  }
  $temp = 0
  $power = 0.0
  if ($parts.Count -ge 1) {
    [void][int]::TryParse($parts[0], [ref]$temp)
  }
  if ($parts.Count -ge 2) {
    [void][double]::TryParse(($parts[1] -replace "[^0-9.]", ""), [ref]$power)
  }
  if ($temp -ge $ThresholdC) {
    $hotCount += 1
  } else {
    $hotCount = 0
  }
  if ($MaxPowerW -gt 0 -and $power -ge $MaxPowerW) {
    $powerCount += 1
  } else {
    $powerCount = 0
  }
  "[$(Get-Date -Format o)] pid=$($proc.Id) temp=${temp}C power=${power}W hot_count=$hotCount power_count=$powerCount gpu=$gpuText" |
    Tee-Object -FilePath $guardLog -Append
  if ($hotCount -ge $Consecutive) {
    "[$(Get-Date -Format o)] stopping launched process pid=$($proc.Id): sustained temp >= ${ThresholdC}C" |
      Tee-Object -FilePath $guardLog -Append
    Stop-Process -Id $proc.Id -Force
    exit 99
  }
  if ($MaxPowerW -gt 0 -and $powerCount -ge $Consecutive) {
    "[$(Get-Date -Format o)] stopping launched process pid=$($proc.Id): sustained power >= ${MaxPowerW}W" |
      Tee-Object -FilePath $guardLog -Append
    Stop-Process -Id $proc.Id -Force
    exit 96
  }
  $proc.Refresh()
}

$proc.Refresh()
"[$(Get-Date -Format o)] finished pid=$($proc.Id) exit_code=$($proc.ExitCode)" |
  Tee-Object -FilePath $guardLog -Append
exit $proc.ExitCode
