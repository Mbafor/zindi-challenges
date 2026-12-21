# Run one pipeline script with the project's Python and folders.
# Usage:  .\run.ps1 features_v2.py
#         .\run.ps1 train_v2.py lgb --seeds 0 --lr 0.05 --tag _quick
param([Parameter(ValueFromRemainingArguments = $true)] $rest)
$root = $PSScriptRoot
$env:DATA_DIR = "$root\data"
$env:OUT_DIR  = "$root\work\features"
$env:FEAT_DIR = "$root\work\features"
$env:PRED_DIR = "$root\work\preds"
$env:PYTHONUNBUFFERED = "1"
New-Item -ItemType Directory -Force $env:OUT_DIR, $env:PRED_DIR | Out-Null
$script = $rest[0]; $args2 = @($rest | Select-Object -Skip 1)
Write-Host "=== running $script $args2  ($(Get-Date -Format HH:mm:ss))" -ForegroundColor Cyan
$t = Get-Date
& "C:\Users\mbafo\zindi-venv\Scripts\python.exe" "$root\code\$script" @args2
Write-Host ("=== finished in {0:N1} min" -f ((Get-Date) - $t).TotalMinutes) -ForegroundColor Green
