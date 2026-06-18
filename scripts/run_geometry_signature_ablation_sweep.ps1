param(
    [string]$PythonExe = "C:\Users\zhang\anaconda3\envs\pytorch\python.exe",
    [string[]]$Seeds = @("0", "1", "2", "3", "4"),
    [string[]]$Variants = @(
        "label_only",
        "proto_only",
        "proto_label",
        "proto_cov",
        "proto_cov_radius",
        "no_uncertainty",
        "no_missing",
        "full"
    ),
    [int]$MaxAttempts = 3,
    [string]$LogRoot = "results\pami_revision_stats\geometry_signature_ablation_runs"
)

$ErrorActionPreference = "Continue"

$repo = Resolve-Path (Join-Path $PSScriptRoot "..")
$repoPath = $repo.Path
Set-Location $repo

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$runLogDir = Join-Path $LogRoot $timestamp
New-Item -ItemType Directory -Force -Path $runLogDir | Out-Null
$mainLog = Join-Path $runLogDir "sweep.log"
$statusCsv = Join-Path $runLogDir "status.csv"
"timestamp,variant,seed,status,exit_code,config,log" | Out-File -FilePath $statusCsv -Encoding utf8

function Write-Log {
    param([string]$Message)
    $line = "$(Get-Date -Format o) $Message"
    $line | Tee-Object -FilePath $mainLog -Append
}

$archiveRoot = Join-Path $runLogDir "incomplete_archives"

function Archive-RunRoot {
    param(
        [string]$RunRoot,
        [string]$Variant,
        [string]$Seed,
        [string]$Reason
    )
    if (-not (Test-Path $RunRoot)) {
        return
    }

    $metricsPath = Join-Path $RunRoot "metrics.csv"
    $roundRows = 0
    if (Test-Path $metricsPath) {
        $roundRows = [Math]::Max(0, ((Get-Content $metricsPath | Measure-Object -Line).Lines - 1))
    }

    New-Item -ItemType Directory -Force -Path $archiveRoot | Out-Null
    $safeReason = $Reason -replace "[^A-Za-z0-9_-]", "_"
    $archivePath = Join-Path $archiveRoot "${Variant}_seed${Seed}_rows${roundRows}_${safeReason}"
    if (Test-Path $archivePath) {
        $archivePath = Join-Path $archiveRoot "${Variant}_seed${Seed}_rows${roundRows}_${safeReason}_$(Get-Date -Format 'HHmmss')"
    }

    $resolvedRunRoot = (Resolve-Path $RunRoot).Path
    $resolvedArchivePath = [System.IO.Path]::GetFullPath((Join-Path (Get-Location).Path $archivePath))
    if (-not $resolvedRunRoot.StartsWith($repoPath, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to move run directory outside repo: $resolvedRunRoot"
    }
    if (-not $resolvedArchivePath.StartsWith($repoPath, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to archive outside repo: $resolvedArchivePath"
    }

    Write-Log "Archiving run variant=$Variant seed=$Seed rows=$roundRows reason=$Reason -> $archivePath"
    Move-Item -LiteralPath $RunRoot -Destination $archivePath
}

Write-Log "Starting FedGeo geometry signature ablation sweep"
Write-Log "Repo: $repoPath"
Write-Log "Python: $PythonExe"
Write-Log "Variants: $($Variants -join ',')"
Write-Log "Seeds: $($Seeds -join ',')"
Write-Log "MaxAttempts: $MaxAttempts"

foreach ($variant in $Variants) {
    $config = "configs\pami_geometry_ablations\$variant.yaml"
    if (-not (Test-Path $config)) {
        Write-Log "Missing config: $config"
        "$(Get-Date -Format o),$variant,,missing_config,,$config," | Out-File -FilePath $statusCsv -Append -Encoding utf8
        continue
    }

    foreach ($seed in $Seeds) {
        $logPath = Join-Path $runLogDir "${variant}_seed${seed}.log"
        $errPath = Join-Path $runLogDir "${variant}_seed${seed}.err.log"
        $runRoot = "results\pacs_pretrained_unfrozen_active_sparse30_geometry_ablation_${variant}_seed${seed}"
        $metricsPath = Join-Path $runRoot "metrics.csv"

        if (Test-Path $metricsPath) {
            $roundRows = [Math]::Max(0, ((Get-Content $metricsPath | Measure-Object -Line).Lines - 1))
            if ($roundRows -eq 10) {
                Write-Log "Skipping completed variant=$variant seed=$seed ($roundRows rounds)"
                & $PythonExe "scripts\summarize_experiments.py" $runRoot >> $logPath 2>> $errPath
                "$(Get-Date -Format o),$variant,$seed,skipped_completed,0,$config,$logPath" | Out-File -FilePath $statusCsv -Append -Encoding utf8
                continue
            }
            Archive-RunRoot -RunRoot $runRoot -Variant $variant -Seed $seed -Reason "nonfinal_preexisting"
        }

        $completed = $false
        for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
            if ($attempt -gt 1) {
                Archive-RunRoot -RunRoot $runRoot -Variant $variant -Seed $seed -Reason "failed_attempt_$($attempt - 1)"
            }

            Write-Log "Running variant=$variant seed=$seed attempt=$attempt/$MaxAttempts config=$config"
            $pyArgs = @("-m", "fedgeo.train", "--config", $config, "--seeds", $seed, "--methods", "fedgeo_full")
            try {
                & $PythonExe @pyArgs > $logPath 2> $errPath
                $exitCode = $LASTEXITCODE
            } catch {
                Write-Log "EXCEPTION variant=$variant seed=${seed} attempt=${attempt}: $($_.Exception.Message)"
                "$(Get-Date -Format o),$variant,$seed,exception_attempt_$attempt,,$config,$logPath" | Out-File -FilePath $statusCsv -Append -Encoding utf8
                $exitCode = -999
            }

            if ($exitCode -eq 0) {
                Write-Log "Completed variant=$variant seed=$seed attempt=$attempt"
                & $PythonExe "scripts\summarize_experiments.py" $runRoot >> $logPath 2>> $errPath
                "$(Get-Date -Format o),$variant,$seed,completed,$exitCode,$config,$logPath" | Out-File -FilePath $statusCsv -Append -Encoding utf8
                $completed = $true
                break
            }

            Write-Log "FAILED variant=$variant seed=$seed attempt=$attempt exit=$exitCode; see $logPath and $errPath"
            "$(Get-Date -Format o),$variant,$seed,failed_attempt_$attempt,$exitCode,$config,$logPath" | Out-File -FilePath $statusCsv -Append -Encoding utf8
        }

        if (-not $completed) {
            Write-Log "FAILED variant=$variant seed=$seed after $MaxAttempts attempts"
            "$(Get-Date -Format o),$variant,$seed,failed_exhausted,,$config,$logPath" | Out-File -FilePath $statusCsv -Append -Encoding utf8
            exit 1
        }
    }
}

Write-Log "Finished FedGeo geometry signature ablation sweep"
