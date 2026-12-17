# Finish robustness check 4: second seed (150 items) for OT3 and R1-Qwen. Resumable.
Set-Location $PSScriptRoot
.\resume.ps1   # restarts Ollama with the pre-registered settings; main runs are complete, so it only skips
python run_eval.py --model "hf.co/bartowski/open-thoughts_OpenThinker3-7B-GGUF:Q4_K_M" --tag ot3_7b_s1 --n 150 --seed 1 --workers 2 2>$null
python run_eval.py --model deepseek-r1:7b --tag r1_qwen7b_s1 --n 150 --seed 1 --workers 2 2>$null
"SEEDS DONE"
