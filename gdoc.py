"""Turn a small markdown dialect into Google Docs batchUpdate requests, appended in order from index 1 of an empty tab.
Dialect: '% ' title, '# '/'## '/'### ' headings, '- ' bullets, '|' table rows (separator rows skipped),
other non-blank lines = body paragraphs. Inline **bold**; backticks are dropped.
Usage: python gdoc.py FILE.md TAB_ID > requests.json"""
import json, re, sys

u16 = lambda s: len(s.encode("utf-16-le")) // 2
STYLE = {"% ": "TITLE", "# ": "HEADING_1", "## ": "HEADING_2", "### ": "HEADING_3"}


def inline(s):
    """Strip ** and backticks; return text and bold (start, end) offsets in UTF-16 units."""
    s = s.replace("`", "")
    out, bolds, pos = "", [], 0
    for k, part in enumerate(re.split(r"\*\*", s)):
        if k % 2:
            bolds.append((u16(out), u16(out) + u16(part)))
        out += part
    return out, bolds


def build(md, tab):
    R, cur = [], 1
    rng = lambda a, b: {"startIndex": a, "endIndex": b, "tabId": tab}
    lines = [l.rstrip("\n") for l in md.splitlines()]
    i, after_table = 0, False
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1; continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append([inline(c)[0] for c in cells])
                i += 1
            nr, nc = len(rows), len(rows[0])
            t = cur - 1   # end of previous paragraph, so no blank line before the table
            R.append({"insertTable": {"rows": nr, "columns": nc, "location": {"index": t, "tabId": tab}}})
            for r in range(nr - 1, -1, -1):
                for c in range(nc - 1, -1, -1):
                    txt = rows[r][c]
                    if txt:
                        at = t + 4 + r * (2 * nc + 1) + 2 * c
                        R.append({"insertText": {"location": {"index": at, "tabId": tab}, "text": txt}})
            # header row bold: its cells come first, so their final positions are easy to compute
            pos = t + 4
            for c in range(nc):
                L = u16(rows[0][c])
                if L:
                    R.append({"updateTextStyle": {"range": rng(pos, pos + L), "textStyle": {"bold": True}, "fields": "bold"}})
                pos += L + 2
            total = sum(u16(x) for row in rows for x in row)
            cur = t + 3 + nr * (2 * nc + 1) + total  # empty paragraph Google adds after the table
            after_table = True
            continue
        if line.startswith("- "):
            start = cur
            while i < len(lines) and lines[i].startswith("- "):
                txt, bolds = inline(lines[i][2:])
                R.append({"insertText": {"location": {"index": cur, "tabId": tab}, "text": txt + "\n"}})
                R.append({"updateParagraphStyle": {"range": rng(cur, cur + u16(txt) + 1), "paragraphStyle": {"namedStyleType": "NORMAL_TEXT"}, "fields": "namedStyleType"}})
                R.append({"updateTextStyle": {"range": rng(cur, cur + u16(txt)), "textStyle": {}, "fields": "bold,italic"}})
                R += [{"updateTextStyle": {"range": rng(cur + a, cur + b), "textStyle": {"bold": True}, "fields": "bold"}} for a, b in bolds]
                last = (cur, cur + u16(txt) + 1)
                cur += u16(txt) + 1
                i += 1
            R.append({"createParagraphBullets": {"range": rng(start, cur - 1), "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE"}})
            R.append({"updateParagraphStyle": {"range": rng(*last), "paragraphStyle": {"spaceBelow": {"magnitude": 8, "unit": "PT"}}, "fields": "spaceBelow"}})
            after_table = False
            continue
        style = next((v for k, v in STYLE.items() if line.startswith(k)), None)
        body = line[line.index(" ") + 1:] if style else line
        txt, bolds = inline(body)
        R.append({"insertText": {"location": {"index": cur, "tabId": tab}, "text": txt + "\n"}})
        ps, f = {"namedStyleType": style or "NORMAL_TEXT"}, ["namedStyleType"]
        if not style:
            ps["spaceBelow"] = {"magnitude": 8, "unit": "PT"}; f.append("spaceBelow")
            if after_table:
                ps["spaceAbove"] = {"magnitude": 8, "unit": "PT"}; f.append("spaceAbove")
        R.append({"updateParagraphStyle": {"range": rng(cur, cur + u16(txt) + 1), "paragraphStyle": ps, "fields": ",".join(f)}})
        if not style:
            R.append({"updateTextStyle": {"range": rng(cur, cur + u16(txt)), "textStyle": {}, "fields": "bold,italic"}})
            R += [{"updateTextStyle": {"range": rng(cur + a, cur + b), "textStyle": {"bold": True}, "fields": "bold"}} for a, b in bolds]
        cur += u16(txt) + 1
        after_table = False
        i += 1
    return R


if __name__ == "__main__":
    assert inline("a **b** c") == ("a b c", [(2, 3)])
    print(json.dumps(build(open(sys.argv[1], encoding="utf-8").read(), sys.argv[2])))
