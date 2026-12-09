$steps = @(
    @{ Name = "run_phaseB.py"; Cmd = { python .\run_phaseB.py } },
    @{ Name = "fix_phaseB_csv.py"; Cmd = { python .\fix_phaseB_csv.py } },
    @{ Name = "summarize_phaseB.py"; Cmd = { python .\summarize_phaseB.py } },
    @{ Name = "run_phaseC.py (random, site)"; Cmd = { python run_phaseC.py --algos XGB RF SVR ElasticNet --sets Env Comb5 --schemes random site --repeats 20 --grid mid } },
    @{ Name = "run_phaseC.py (season, region)"; Cmd = { python run_phaseC.py --algos XGB RF SVR ElasticNet --sets Env Comb5 --schemes season region --grid mid } },
    @{ Name = "summarize_phaseC.py"; Cmd = { python summarize_phaseC.py } },
    @{ Name = "run_oof_predictions_repeats.py"; Cmd = { python run_oof_predictions_repeats.py } },
    @{ Name = "run_phaseC3_ablation.py"; Cmd = { python run_phaseC3_ablation.py } },
    @{ Name = "fix_ablation_csv.py"; Cmd = { python fix_ablation_csv.py } },
    @{ Name = "run_final_shap.py"; Cmd = { python run_final_shap.py } },
    @{ Name = "run_phaseC4_permutation.py"; Cmd = { python run_phaseC4_permutation.py } },
    @{ Name = "summarize_phaseC4_permutation.py"; Cmd = { python summarize_phaseC4_permutation.py } },
    @{ Name = "make_si_table_origscale.py"; Cmd = { python make_si_table_origscale.py } },
    @{ Name = "r34b_gain_concentration.py"; Cmd = { python r34b_gain_concentration.py } },
    @{ Name = "make_si_tables.py"; Cmd = { python make_si_tables.py } }
)

function Format-Duration([TimeSpan]$ts) {
    if ($ts.TotalHours -ge 1) {
        return "{0}h {1}m {2}s" -f [int][Math]::Floor($ts.TotalHours), $ts.Minutes, $ts.Seconds
    } elseif ($ts.TotalMinutes -ge 1) {
        return "{0}m {1}s" -f $ts.Minutes, $ts.Seconds
    } else {
        return "{0:N1}s" -f $ts.TotalSeconds
    }
}

$records = @()
$pipelineStart = Get-Date
$total = $steps.Count
$failedStep = $null
$failedIndex = -1

for ($i = 0; $i -lt $total; $i++) {
    $step = $steps[$i]
    $idx = $i + 1
    $start = Get-Date

    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host ("[{0}/{1}] RUNNING: {2}" -f $idx, $total, $step.Name) -ForegroundColor Yellow
    Write-Host ("Start: {0}" -f $start.ToString("yyyy-MM-dd HH:mm:ss")) -ForegroundColor DarkGray
    Write-Host "============================================================" -ForegroundColor Cyan

    & $step.Cmd
    $exitCode = $LASTEXITCODE

    $end = Get-Date
    $elapsed = $end - $start
    $elapsedStr = Format-Duration $elapsed

    if ($exitCode -ne 0) {
        $status = "FAILED (exit $exitCode)"
        $failedStep = $step.Name
        $failedIndex = $idx

        Write-Host "------------------------------------------------------------" -ForegroundColor Red
        Write-Host ("[STOPPED] [{0}/{1}] {2} | {3} | Elapsed: {4}" -f $idx, $total, $step.Name, $status, $elapsedStr) -ForegroundColor Red
        Write-Host "------------------------------------------------------------" -ForegroundColor Red

        $records += [PSCustomObject]@{
            Step    = "$idx/$total"
            Script  = $step.Name
            Status  = $status
            Elapsed = $elapsedStr
        }
        break
    } else {
        $status = "DONE"
        Write-Host "------------------------------------------------------------" -ForegroundColor DarkGray
        Write-Host ("[DONE] [{0}/{1}] {2} | Elapsed: {3}" -f $idx, $total, $step.Name, $elapsedStr) -ForegroundColor Green
        Write-Host "------------------------------------------------------------" -ForegroundColor DarkGray

        $records += [PSCustomObject]@{
            Step    = "$idx/$total"
            Script  = $step.Name
            Status  = $status
            Elapsed = $elapsedStr
        }
    }
}

if ($failedIndex -gt 0 -and $failedIndex -lt $total) {
    for ($j = $failedIndex; $j -lt $total; $j++) {
        $remStep = $steps[$j]
        $remIdx = $j + 1
        $records += [PSCustomObject]@{
            Step    = "$remIdx/$total"
            Script  = $remStep.Name
            Status  = "NOT RUN"
            Elapsed = "-"
        }
    }
}

$totalElapsed = Format-Duration ((Get-Date) - $pipelineStart)

Write-Host ""
Write-Host "==================== SUMMARY ====================" -ForegroundColor Cyan
$records | Format-Table -AutoSize

$doneCount = ($records | Where-Object { $_.Status -eq "DONE" }).Count
$notRunCount = ($records | Where-Object { $_.Status -eq "NOT RUN" }).Count

Write-Host ("Done: {0} | Not run: {1} | Total elapsed: {2}" -f $doneCount, $notRunCount, $totalElapsed) -ForegroundColor Cyan

if ($null -ne $failedStep) {
    Write-Host ("Stopped at step {0}/{1}: {2}" -f $failedIndex, $total, $failedStep) -ForegroundColor Red
    exit 1
} else {
    Write-Host "All steps completed!" -ForegroundColor Green
    exit 0
}
