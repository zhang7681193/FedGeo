param(
  [int[]]$Seeds = @(0),
  [string[]]$Methods = @("fedavg", "qffl", "topk", "utility_only", "fedgeo_full"),
  [string]$Config = "configs\pacs_pretrained_unfrozen_active_sparse30_pami_adaptive.yaml",
  [string]$Python = "C:\Users\zhang\anaconda3\envs\pytorch\python.exe",
  [int]$StartBelowC = 55,
  [int]$ThresholdC = 70,
  [int]$PollSeconds = 20,
  [switch]$WaitForNoComputeProcesses
)

$ErrorActionPreference = "Stop"
$guard = Join-Path $PSScriptRoot "run_fedgeo_with_gpu_temp_guard.ps1"
$logDir = Join-Path (Get-Location).Path "results\gpu_guard_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$screenLog = Join-Path $logDir "pacs_adaptive_screen_${stamp}.log"

"[$(Get-Date -Format o)] starting PACS adaptive screen seeds=$($Seeds -join ',') methods=$($Methods -join ',')" |
  Tee-Object -FilePath $screenLog

foreach ($seed in $Seeds) {
  foreach ($method in $Methods) {
    "[$(Get-Date -Format o)] launching seed=$seed method=$method" |
      Tee-Object -FilePath $screenLog -Append
    $guardArgs = @{
      Seed = $seed
      Method = $method
      Config = $Config
      Python = $Python
      StartBelowC = $StartBelowC
      ThresholdC = $ThresholdC
      PollSeconds = $PollSeconds
    }
    if ($WaitForNoComputeProcesses) {
      $guardArgs.WaitForNoComputeProcesses = $true
      $guardArgs.GpuBusyWaitSeconds = 30
      $guardArgs.MaxGpuBusyWaitMinutes = 0
    }
    & $guard @guardArgs
    $exitCode = $LASTEXITCODE
    "[$(Get-Date -Format o)] finished seed=$seed method=$method exit_code=$exitCode" |
      Tee-Object -FilePath $screenLog -Append
    if ($exitCode -ne 0) {
      "[$(Get-Date -Format o)] stopping PACS adaptive screen because seed=$seed method=$method failed" |
        Tee-Object -FilePath $screenLog -Append
      exit $exitCode
    }
  }
}

"[$(Get-Date -Format o)] PACS adaptive screen completed" |
  Tee-Object -FilePath $screenLog -Append
