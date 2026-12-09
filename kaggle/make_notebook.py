"""Builds kaggle/distill_diversity_vllm.ipynb. Run: python kaggle/make_notebook.py"""
import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# Distill-diversity: MATH-500 generation with vLLM (Kaggle, 2x T4)

Settings (Notebook sidebar): **Accelerator = GPU T4 x2**, **Internet = On**.
Run with **Save Version -> Save & Run All (Commit)** so it keeps going after you close the tab (12 h limit).
Resumable: rerun and finished chunks are skipped. Results land in `/kaggle/working/outputs/<tag>.jsonl`
(Output tab of the saved version). Same prompt, sampling and grading as the local Ollama pipeline;
differences: fp16 weights (not Q4), vLLM engine, tensor parallel over 2 GPUs.""")

code("""!pip install -q vllm "math-verify[antlr4_13_2]" 2>&1 | tail -n 2
import torch; print(torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])""")

code(r'''import os, json, gc, re, time, shutil
from pathlib import Path
os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"   # Qwen2.5-Math-7B-Instruct declares 4k; same 16k budget for every model
os.environ["HF_HOME"] = "/tmp/hf"                    # big scratch disk; /kaggle/working is only 20 GB

from huggingface_hub import hf_hub_download
rows = [json.loads(l) for l in open(hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset"), encoding="utf-8")]
print(len(rows), "items")

# tag -> HF repo. Llama-3.1-8B-Instruct is gated on meta-llama; unsloth hosts an ungated copy of the same weights.
MODELS = {
    "r1_llama8b":     "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "ot1_7b":         "open-thoughts/OpenThinker-7B",
    "ot3_7b":         "open-thoughts/OpenThinker3-7B",
    "r1_qwen7b":      "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "qwen_math7b_it": "Qwen/Qwen2.5-Math-7B-Instruct",
    "llama31_8b_it":  "unsloth/Llama-3.1-8B-Instruct",
    "qwen25_7b_it":   "Qwen/Qwen2.5-7B-Instruct",
}
PROMPT = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
MAX_TOKENS, CHUNK = 16384, 250
OUT = Path("/kaggle/working/outputs"); OUT.mkdir(parents=True, exist_ok=True)''')

code(r'''from math_verify import parse, verify

def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0: return None
    j = text.find("{", i)
    if j < 0: return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{": depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0: return text[j + 1:k]
    return None

def is_correct(gold, pred):
    if pred is None: return False
    try:
        if verify(parse(f"${gold}$"), parse(f"${pred}$")): return True
    except Exception:
        pass
    norm = lambda s: re.sub(r"\\text\{|\\left|\\right|[\s{}$]|\\!|\\,", "", s).lower()
    return norm(gold) == norm(pred)

assert is_correct(r"\frac{1}{2}", "0.5") and not is_correct("5", "6")
assert last_boxed(r"x \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
print("grader ok")''')

code(r'''from vllm import LLM, SamplingParams

for tag, repo in MODELS.items():
    out = OUT / f"{tag}.jsonl"
    done = {json.loads(l)["item"] for l in out.open()} if out.exists() else set()
    todo = [r for r in rows if r["unique_id"] not in done]
    if not todo:
        print(tag, "already complete"); continue
    print(f"== {tag}: {len(todo)} items to go", flush=True)
    llm = LLM(model=repo, dtype="half", tensor_parallel_size=2, max_model_len=MAX_TOKENS + 1024,
              gpu_memory_utilization=0.92, seed=0)
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=MAX_TOKENS, seed=0)
    for s in range(0, len(todo), CHUNK):
        batch = todo[s:s + CHUNK]
        t0 = time.time()
        res = llm.chat([[{"role": "user", "content": PROMPT.format(problem=r["problem"])}] for r in batch], sp, use_tqdm=True)
        dt = time.time() - t0
        with out.open("a") as f:
            for r, o in zip(batch, res):
                c = o.outputs[0]
                pred = last_boxed(c.text)
                f.write(json.dumps({
                    "model": repo, "tag": tag, "item": r["unique_id"], "level": r["level"], "subject": r["subject"],
                    "gold": r["answer"], "answer": pred, "correct": is_correct(r["answer"], pred),
                    "tokens": len(c.token_ids), "truncated": c.finish_reason == "length",
                    "seconds": None, "tok_per_s": None, "temperature": 0.6, "seed": 0, "max_tokens": MAX_TOKENS,
                    "engine": "vllm-fp16-tp2", "raw": c.text}) + "\n")
        toks = sum(len(o.outputs[0].token_ids) for o in res)
        acc = sum(is_correct(r["answer"], last_boxed(o.outputs[0].text)) for r, o in zip(batch, res)) / len(batch)
        print(f"{tag} chunk {s // CHUNK}: {len(batch)} items, acc {acc:.3f}, {toks} tok in {dt/60:.1f} min = {toks/dt:.0f} tok/s", flush=True)
    del llm; gc.collect(); torch.cuda.empty_cache()
    from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
    destroy_model_parallel(); destroy_distributed_environment()
    shutil.rmtree(f"/tmp/hf/hub/models--{repo.replace('/', '--')}", ignore_errors=True)   # free disk for the next model
print("ALL DONE")''')

code(r'''import pandas as pd
df = pd.concat([pd.read_json(p, lines=True) for p in OUT.glob("*.jsonl")])
print(df.groupby("tag").agg(n=("item", "size"), acc=("correct", "mean"), trunc=("truncated", "mean"), mean_tok=("tokens", "mean")).round(3))''')

nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).with_name("distill_diversity_vllm.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote notebook")
