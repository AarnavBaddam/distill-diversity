"""Run one Ollama model on MATH-500 items; append one JSON row per item to outputs/<tag>.jsonl.

Resumable: items already in the output file are skipped.
Usage: python run_eval.py --model deepseek-r1:7b --tag r1q7 --n 20 --max-tokens 16384
"""
import argparse, json, random, threading, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from grade import last_boxed, is_correct

warnings.filterwarnings("ignore")
PROMPT = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
URL = "http://localhost:11434/api/chat"


def pilot_items(rows, n, seed=0):
    """Fixed sample stratified by level, so the pilot sees easy and hard items."""
    if n >= len(rows):
        return rows
    rng = random.Random(seed)
    by_level = {}
    for r in rows:
        by_level.setdefault(r["level"], []).append(r)
    picked = []
    for lvl in sorted(by_level):
        k = round(n * len(by_level[lvl]) / len(rows))
        picked += rng.sample(by_level[lvl], k)
    return picked[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open("data/test.jsonl", encoding="utf-8")]
    items = pilot_items(rows, a.n)
    out = Path(f"outputs/{a.tag}.jsonl")
    done = {json.loads(l)["item"] for l in out.open(encoding="utf-8")} if out.exists() else set()

    todo = [r for r in items if r["unique_id"] not in done]
    lock = threading.Lock()

    def run_one(r):
        t0 = time.time()
        resp = requests.post(URL, json={
            "model": a.model, "stream": False,
            "messages": [{"role": "user", "content": PROMPT.format(problem=r["problem"])}],
            "options": {"temperature": a.temperature, "top_p": 0.95, "seed": a.seed,
                        "num_predict": a.max_tokens, "num_ctx": a.max_tokens + 1024},
        }, timeout=3600).json()
        msg = resp["message"]
        content, thinking = msg.get("content", ""), msg.get("thinking", "") or ""
        pred = last_boxed(content) or last_boxed(thinking)
        row = {
            "model": a.model, "tag": a.tag, "item": r["unique_id"], "level": r["level"],
            "subject": r["subject"], "gold": r["answer"], "answer": pred,
            "correct": is_correct(r["answer"], pred),
            "tokens": resp.get("eval_count"), "truncated": resp.get("done_reason") == "length",
            "seconds": round(time.time() - t0, 1),
            "tok_per_s": round(resp["eval_count"] / (resp["eval_duration"] / 1e9), 1),
            "temperature": a.temperature, "seed": a.seed, "max_tokens": a.max_tokens,
            "raw": (thinking + "\n</think>\n" + content) if thinking else content,
        }
        with lock:
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{a.tag} {r['unique_id']:<40} L{r['level']} ok={row['correct']!s:<5} tok={row['tokens']:>6} "
                  f"trunc={row['truncated']!s:<5} {row['seconds']}s {row['tok_per_s']}tok/s", flush=True)

    # workers must match OLLAMA_NUM_PARALLEL on the server, or requests just queue
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(run_one, todo))


if __name__ == "__main__":
    main()
