# Finish the 500-item run, then robustness check 4 (second seed, 150-item subset) for the three H1 models.
# Usage: .\overnight.ps1 -StopAt "15:00"   (stops everything at that time, finished or not)
param([string]$StopAt = "15:00")
Set-Location $PSScriptRoot
$deadline = [datetime]::Parse($StopAt); if ($deadline -lt (Get-Date)) { $deadline = $deadline.AddDays(1) }
# watchdog in its own process so it fires even while a model is mid-run
Start-Process -WindowStyle Hidden powershell -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
  "Start-Sleep -Seconds $([int]($deadline - (Get-Date)).TotalSeconds); & '$PSScriptRoot\stop.ps1'"
.\resume.ps1
foreach ($m in @(@("r1_llama8b_s1", "hf.co/bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF:Q4_K_M"),
                 @("ot1_7b_s1", "hf.co/bartowski/OpenThinker-7B-GGUF:Q4_K_M"),
                 @("ot3_7b_s1", "hf.co/bartowski/open-thoughts_OpenThinker3-7B-GGUF:Q4_K_M"))) {
  python run_eval.py --model $m[1] --tag $m[0] --n 150 --seed 1 --workers 2 2>$null
}
"OVERNIGHT DONE"
