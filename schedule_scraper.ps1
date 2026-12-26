<#
.SYNOPSIS
    Automates RemWorld's scraper.py using Windows Task Scheduler.

.EXAMPLE
    .\schedule_scraper.ps1                  # Install/update task (every 4 hours)
    .\schedule_scraper.ps1 -IntervalHours 2 # Run every 2 hours
    .\schedule_scraper.ps1 -Status          # Check task status & last run
    .\schedule_scraper.ps1 -Uninstall       # Remove scheduled task
#>
[CmdletBinding()]
param(
    [int]$IntervalHours = 4,
    [switch]$Status,
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$TaskName = "RemWorld-JobScraper"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $ProjectDir ".venv\Scripts\python.exe"
$LogFile = Join-Path $ProjectDir "scraper.log"

if ($Uninstall) {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Removed scheduled task '$TaskName'." -ForegroundColor Yellow
    } else {
        Write-Host "Scheduled task '$TaskName' is not installed."
    }
    exit 0
}

if ($Status) {
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if (-not $task) {
        Write-Host "Scheduled task '$TaskName' is not installed."
        exit 0
    }
    $info = Get-ScheduledTaskInfo -TaskName $TaskName
    [PSCustomObject]@{
        TaskName       = $task.TaskName
        State          = $task.State
        LastRunTime    = $info.LastRunTime
        LastTaskResult = $info.LastTaskResult
        NextRunTime    = $info.NextRunTime
        LogFile        = $LogFile
    } | Format-List
    exit 0
}

if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment Python not found at: $PythonExe"
}

$RunnerCmd = "Set-Location -LiteralPath '$ProjectDir'; & '$PythonExe' scraper.py *>> '$LogFile'"
$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -Command `"$RunnerCmd`"" `
    -WorkingDirectory $ProjectDir

$Trigger = New-ScheduledTaskTrigger `
    -Once `
    -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Hours $IntervalHours) `
    -RepetitionDuration (New-TimeSpan -Days 3650)

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Fetches fresh tech jobs for RemWorld and broadcasts unposted roles to Telegram." `
    -Force | Out-Null

Write-Host "Scheduled task '$TaskName' installed (runs every $IntervalHours hour(s))." -ForegroundColor Green
Write-Host "Logs will be written to: $LogFile"
