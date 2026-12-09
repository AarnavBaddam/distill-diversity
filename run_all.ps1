# Run every model on the first N items (stratified), in order. Resumable: rerun to continue.
# Usage: .\run_all.ps1 -N 150     then later: .\run_all.ps1 -N 500
param([int]$N = 150)
Set-Location $PSScriptRoot
$models = [ordered]@{
  "r1_qwen7b"      = "deepseek-r1:7b"
  "r1_llama8b"     = "hf.co/bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF:Q4_K_M"
  "qwen_math7b_it" = "hf.co/bartowski/Qwen2.5-Math-7B-Instruct-GGUF:Q4_K_M"
  "llama31_8b_it"  = "llama3.1:8b"
  "qwen25_7b_it"   = "qwen2.5:7b-instruct"
  "ot1_7b"         = "hf.co/bartowski/OpenThinker-7B-GGUF:Q4_K_M"
  "ot3_7b"         = "hf.co/bartowski/open-thoughts_OpenThinker3-7B-GGUF:Q4_K_M"
}
foreach ($tag in $models.Keys) {
  python run_eval.py --model $models[$tag] --tag $tag --n $N --workers 2 2>$null
}
"ALL DONE N=$N"
