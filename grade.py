"""MATH answer grading with math-verify. Timeouts disabled: they use multiprocessing, which breaks on Windows."""
import re
from math_verify import parse, verify


def last_boxed(text: str) -> str | None:
    """Return the contents of the last \\boxed{...} in text, brace-balanced."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None  # unbalanced: answer was cut off


def is_correct(gold: str, pred: str | None) -> bool:
    if pred is None:
        return False
    g = parse(f"${gold}$", parsing_timeout=None)
    p = parse(f"${pred}$", parsing_timeout=None)
    if verify(g, p, timeout_seconds=None):
        return True
    # fallback: normalized string match (catches text answers like "\text{(C)}")
    norm = lambda s: re.sub(r"\\text\{|\\left|\\right|[\s{}$]|\\!|\\,", "", s).lower()
    return norm(gold) == norm(pred)


if __name__ == "__main__":
    assert last_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert last_boxed(r"\boxed{1} then \boxed{2}") == "2"
    assert last_boxed(r"\boxed{\frac{1}{2") is None
    assert is_correct(r"\frac{1}{2}", "0.5")
    assert is_correct(r"\left( 3, \frac{\pi}{2} \right)", r"(3, \frac{\pi}{2})")
    assert not is_correct("5", "6")
    assert is_correct(r"\text{Evelyn}", r"\text{Evelyn}")
    print("grade.py self-check ok")
