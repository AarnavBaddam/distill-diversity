# Restart Ollama with the pre-registered server settings, then continue the run (150-item interim, then all 500).
# Usage (from this folder): .\resume.ps1
Set-Location $PSScriptRoot
Get-Process | Where-Object { $_.ProcessName -like "ollama*" } | Stop-Process -Force -Confirm:$false
Start-Sleep 2
$env:OLLAMA_FLASH_ATTENTION = "1"; $env:OLLAMA_KV_CACHE_TYPE = "q8_0"; $env:OLLAMA_NUM_PARALLEL = "2"
Start-Process -WindowStyle Hidden -FilePath "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" -ArgumentList "serve" -RedirectStandardError "$PSScriptRoot\ollama_serve.log"
Start-Sleep 5
.\run_all.ps1 -N 150
.\run_all.ps1 -N 500
