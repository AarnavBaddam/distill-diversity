# Stop the run: wrapper scripts first (so they cannot start the next model), then evals, then Ollama.
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "resume.ps1|run_all|overnight.ps1|OVERNIGHT DONE|seeds.ps1" -and $_.ProcessId -ne $PID } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue }
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "run_eval" } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue }
Get-Process ollama* -ErrorAction SilentlyContinue | Stop-Process -Force -Confirm:$false
