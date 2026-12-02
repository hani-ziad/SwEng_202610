"""Split a LaTeX body into blocks (headings, paragraphs, environments) and number them."""
import re, sys, json

ENV_ATOMIC = ("table", "table*", "figure", "figure*", "equation", "equation*", "align", "itemize", "enumerate",
              "proposition", "definition", "proof", "abstract", "IEEEkeywords", "thebibliography", "tabular")
HEAD = re.compile(r"\\(section|subsection|subsubsection|paragraph)\*?\{")

def blocks(src):
    out, cur, depth, kind = [], [], 0, None
    def flush():
        nonlocal cur, kind
        if cur:
            out.append((kind or "par", "\n".join(cur)))
        cur, kind = [], None
    for line in src.split("\n"):
        opens = re.findall(r"\\begin\{([^}]*)\}", line); closes = re.findall(r"\\end\{([^}]*)\}", line)
        if depth == 0:
            if not line.strip():
                flush(); continue
            if HEAD.match(line.strip()):
                flush(); out.append(("head", line)); continue
            if line.strip().startswith(("\\label", "\\appendix", "\\maketitle", "\\titlepgskip", "%")) and not cur:
                out.append(("raw", line)); continue
            if any(e in ENV_ATOMIC for e in opens) and not cur:
                kind = "env"
            elif any(e in ENV_ATOMIC for e in opens):
                flush(); kind = "env"
        cur.append(line)
        depth += sum(e in ENV_ATOMIC for e in opens) - sum(e in ENV_ATOMIC for e in closes)
        if depth == 0 and kind == "env":
            flush()
    flush()
    return out

ABBR = re.compile(r"(et al|Fig|Figs|vs|e\.g|i\.e|cf|resp|Sec|Eq|No|approx|\\ |[A-Z])\.$")
def tokens(par):
    """Space-separated tokens, keeping {...} groups and $...$ together."""
    toks, cur, d, math = [], "", 0, False
    i = 0
    while i < len(par):
        c = par[i]
        if c == "\\" and i + 1 < len(par):
            cur += par[i:i+2]; i += 2; continue
        if c == "$": math = not math
        if c == "{": d += 1
        if c == "}": d -= 1
        if c in " \n" and d == 0 and not math:
            if cur: toks.append(cur); cur = ""
        else:
            cur += c
        i += 1
    if cur: toks.append(cur)
    return toks

def sentences(par):
    toks, sents, cur = tokens(par), [], []
    for k, t in enumerate(toks):
        cur.append(t)
        nxt = toks[k + 1] if k + 1 < len(toks) else ""
        if re.search(r"[.!?][)']*$", t) and not ABBR.search(t) and (not nxt or re.match(r"[A-Z\\(`$]", nxt)):
            sents.append(cur); cur = []
    if cur: sents.append(cur)
    return sents

if __name__ == "__main__":
    src = open(sys.argv[1]).read()
    mac = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
    ex = lambda t: re.sub(r"\\([A-Za-z]+)(\{\})?", lambda m: mac.get(m.group(1), m.group(0)), t).replace("$-$", "-")
    n = {"par": 0, "env": 0, "head": 0}
    for kind, text in blocks(src):
        if kind == "raw": continue
        n[kind] += 1
        tag = {"par": "P", "env": "E", "head": "H"}[kind] + str(n[kind])
        if kind == "par":
            ss = sentences(text)
            print(f"\n[{tag}] " + " ".join(f"<{i+1}> " + ex(" ".join(s)) for i, s in enumerate(ss)))
        elif kind == "head":
            print(f"\n#### [{tag}] {text}")
        else:
            first = text.strip().split("\n")[0][:60]; cap = re.search(r"\\caption\{(.*)", text)
            print(f"\n[{tag}] ENV {first} :: {ex(cap.group(1)[:200]) if cap else ex(text[:200]).replace(chr(10),' ')}")
