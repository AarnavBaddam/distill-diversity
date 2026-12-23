"""Grade the public student outputs (PREREGISTRATION_V2.md section 3) into v2/data/<set>.json.

Usage: python grade_v2.py --pub DIR --math500 test.jsonl --mmlupro test.parquet [--early] SET [SET ...]
DIR/SET holds the parquet files of mlfoundations-dev/SET. For each item and repeat stores an answer class:
0 = correct, >0 = class of equivalent wrong answers, -1 = no boxed answer. Classes are shared by all sets,
through a per-item list of representatives in v2/data/classes.json.
"""
import argparse, glob, hashlib, json, re, sys
from multiprocessing import Pool
from pathlib import Path
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grade import is_correct, last_boxed

TASKS = {"AIME24": 10, "AMC23": 10, "JEEBench": 3, "MATH500": 1, "MMLUPro": 1}
HERE = Path(__file__).resolve().parent


_L = r"\(?\b[A-J]\b\)?"
_CHOICE = re.compile(r"(?i:answers?|option|choice|choose)(?i:\s+(?:is|are|would be|must be|should be))?[\s:*\"“\[]*(?:(?i:option)\s*)?(" + _L + r"(?:\s*(?:,|and|&|\s)\s*(?:and\s+)?" + _L + r")*)")
_VALUE = re.compile(r"(?i)answer(?:\s+(?:is|would be|must be))?[\s:*]*\$?(-?\d[\d,]*(?:\.\d+)?(?:/\d+)?)")


def extract(text, kind):
    """Last \\boxed{} answer. Amendment v2.1: if there is none, an explicit answer statement that ends the output."""
    a = last_boxed(text)
    if a is not None:
        return a
    tail = text.rsplit("</think>", 1)[-1].strip()[-300:]
    m = re.findall(r"boxed\{([^{}]*)\}[\s.*$]*$", tail)
    if m:
        return m[-1]
    if kind == "choice":
        if re.fullmatch(r"[\s*(\[]*[A-J][\s*)\].]*", tail):
            return re.search(r"[A-J]", tail).group()
        found = [x for x in _CHOICE.finditer(tail) if len(tail) - x.end() <= 80]
        return "".join(re.findall(r"\b[A-J]\b", found[-1].group(1))) if found else None
    found = [x for x in _VALUE.finditer(tail) if len(tail) - x.end() <= 10]
    return found[-1].group(1) if found else None


def letters(s):
    lead = re.match(r"\s*(?:\\text\{)?\(?([A-J])\)?\s*[.:)]\s*\S", s)     # "G. -2m" or "(C) 5 J": the option with its text
    if lead and not re.match(r"[\s(]*[A-J][\s).,]*(?:,|and)?\s*\(?[A-J]\b", s):
        return lead.group(1)
    s = re.sub(r"\\(text|mathrm|mathbf|textbf|boxed)", "", s)
    s = re.sub(r"[\s{}()\\,.;$]|and", "", s)
    return "".join(sorted(set(s))) if re.fullmatch(r"[A-J]+", s) else None


def number(s):
    s = re.sub(r"\\[,!;]|[$\s,]|\\(text|mathrm)\{[^}]*\}", "", s)
    m = re.fullmatch(r"([-+]?\d*\.?\d+)(?:(?:\\times|×|\*)10\^\{?(-?\d+)\}?)?(?:~|\\)*(?![nxyzkabti]$)[A-Za-zµμ°%Ω/]*", s)   # unit allowed
    return float(m.group(1)) * 10 ** int(m.group(2) or 0) if m else None


def same(kind, a, b):
    """Is answer b equivalent to answer a (a is the key or a class representative)?"""
    if a == b:
        return True
    if kind == "choice":
        la, lb = letters(a), letters(b)
        return la is not None and la == lb
    if kind in ("integer", "numeric"):
        x, y = number(a), number(b)
        if x is not None and y is not None:
            return abs(x - y) <= (0.01 + 1e-9 if kind == "numeric" else 1e-9)
    try:
        return is_correct(a, b)
    except Exception:
        return False


def classify(job):
    """Assign each distinct answer of one item to a class. reps[0] is the key."""
    key, kind, reps, answers = job
    out = {}
    for a in answers:
        for k, r in enumerate(reps):
            if same(kind, r, a):
                out[a] = k
                break
        else:
            reps.append(a)
            out[a] = len(reps) - 1
    return key, reps, out


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pub", required=True)
    ap.add_argument("--math500", required=True)
    ap.add_argument("--mmlupro", required=True)
    ap.add_argument("--early", action="store_true", help="use the 8-shard upload (robustness R1)")
    ap.add_argument("sets", nargs="+")
    a = ap.parse_args()
    math = {norm(r["problem"]): r["answer"] for r in map(json.loads, open(a.math500, encoding="utf-8"))}
    mmlu = {}
    for r in pq.read_table(a.mmlupro, columns=["question", "options", "answer"]).to_pylist():
        opts = ", ".join(f"{chr(65 + k)}. {o}" for k, o in enumerate(r["options"]))
        mmlu[norm(r["question"] + "\nOptions: " + opts)] = r["answer"]
    store = HERE / "data" / "classes.json"
    store.parent.mkdir(exist_ok=True)
    reps = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    info, got = {}, {}
    for name in a.sets:
        files = sorted(glob.glob(f"{a.pub}/{name}/*.parquet"))
        counts = sorted({f.rsplit("-", 1)[1] for f in files}, key=lambda s: int(s.split(".")[0]))
        if len(counts) > 1:                                 # two uploads in one repository
            files = [f for f in files if f.endswith(counts[0 if a.early else -1])]
        tag = name + ("_early" if a.early else "")
        got[tag] = {}
        for f in files:
            for r in pq.read_table(f, columns=["task_name", "repeat_idx", "context", "metadata", "model_outputs"],
                                   filters=[("task_name", "in", list(TASKS))]).to_pylist():
                task, md, q = r["task_name"], r["metadata"], r["context"][-1]["content"]
                if task == "MMLUPro" and "Problem: " not in q:   # other prompt format (only in the S3 Llama set)
                    continue
                kind, key = "math", md.get("expected_answer")
                if task == "MATH500":
                    key = math.get(norm(q.split("Problem: ", 1)[1].rsplit("\nMark your", 1)[0]))
                elif task == "MMLUPro":
                    kind, key = "choice", mmlu.get(norm(q.split("Problem: ", 1)[1]))
                elif task == "JEEBench":
                    kind = {"Integer": "integer", "Numeric": "numeric"}.get(md["type"], "choice")
                item = task + "|" + hashlib.sha1(norm(q).encode()).hexdigest()[:12]
                info[item] = (kind, key)
                got[tag].setdefault(item, {})[r["repeat_idx"]] = extract(r["model_outputs"] or "", kind)
        print(tag, len(files), "files", len(got[tag]), "items", flush=True)
    missing = sorted(i for i, (_, k) in info.items() if not k)
    print("items without a key, dropped:", {t: sum(m.startswith(t) for m in missing) for t in TASKS})
    jobs = []
    for item, (kind, key) in info.items():
        if key:
            answers = sorted({x for g in got.values() for x in g.get(item, {}).values() if x is not None})
            jobs.append((item, kind, reps.get(item, [key]), answers))
    with Pool(4) as pool:
        res = pool.map(classify, jobs, chunksize=8)
    cls = {}
    for item, rp, m in res:
        reps[item], cls[item] = rp, m
    store.write_text(json.dumps(reps, ensure_ascii=False), encoding="utf-8")
    for tag, g in got.items():
        out = {i: [cls[i].get(x[k], -1) if x[k] is not None else -1 for k in sorted(x)] for i, x in g.items() if i in cls}
        (HERE / "data" / f"{tag}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    assert letters(r"\text{A, C}") == "AC" and letters("(B)") == "B" and letters("42") is None
    assert same("numeric", "90.39", "90.4") and not same("numeric", "90.39", "90.41") and same("integer", "5", "5.0")
    assert same("choice", "ABD", "A, B, D") and not same("choice", "AB", "A")
    assert letters("G. -2m") == "G" and letters("(B) and (D)") == "BD" and letters("A, B") == "AB" and letters("(A), (B)") == "AB"
    assert number("6.15 L") == 6.15 and number(r"5.78 \\times 10^3".replace("\\\\", "\\")) == 5780 and number("n+1") is None and number("2n") is None and number("0.90") == .9
    for t, k, want in [("so B.\n</think>\n\nB", "choice", "B"), ("x</think>\n\n**Answer:** E", "choice", "E"), ("**Final Answer:** A", "choice", "A"),
                       ("Final Answer\n\n(B) and (D).", "choice", "BD"), ("Thus, the answer is: (A), (B).", "choice", "AB"),
                       ("So the answer is G.\nboxed{G}", "choice", "G"), ("The final answer is 4.", "math", "4"),
                       ("Alternatively, perhaps the problem requires the use of", "math", None), ("the correct answer is D: pKa=2 " + "x" * 90, "choice", None),
                       ("is an answer A", "choice", "A"), (r"\boxed{3} the answer is 4", "math", "3")]:
        assert extract(t, k) == want, (t, extract(t, k))
    main()
