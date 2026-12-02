"""Build a guided-reading PDF: the paper's own text, key sentences highlighted, plain-language notes after each
paragraph, section and table. Usage: python build.py <notes module> <body.tex> <macros.tex> <bib.tex> <srcdir> <out name>"""
import importlib, re, subprocess, sys, os
from split import blocks, sentences

notes = importlib.import_module(sys.argv[1])
body, macros, bib, srcdir, out = open(sys.argv[2]).read(), open(sys.argv[3]).read(), open(sys.argv[4]).read(), sys.argv[5], sys.argv[6]

PRE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[a4paper,left=2.1cm,right=2.1cm,top=2.2cm,bottom=2.3cm]{geometry}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{booktabs,multirow,graphicx,url,array}
\usepackage[table]{xcolor}
\usepackage[most]{tcolorbox}
\usepackage{fancyhdr}
\usepackage{float}
\graphicspath{{%(src)s/}}
\definecolor{hlc}{HTML}{FFF07A}
\definecolor{noteb}{HTML}{EAF6EC}\definecolor{notef}{HTML}{4C9A5A}
\definecolor{secb}{HTML}{E6F0FB}\definecolor{secf}{HTML}{3F7FBF}
\definecolor{tabb}{HTML}{FFF4E0}\definecolor{tabf}{HTML}{D9902B}
\newcommand{\hlw}[1]{\begingroup\setlength{\fboxsep}{0pt}\colorbox{hlc}{\rule[-0.6ex]{0pt}{2.2ex}#1}\endgroup}
\newcommand{\hlsp}{{\color{hlc}\leaders\vrule height 1.6ex depth 0.6ex\hskip 0.33em plus 0.17em minus 0.11em}}
\newtcolorbox{note}{enhanced,breakable,colback=noteb,colframe=notef,boxrule=0pt,leftrule=3pt,arc=0pt,left=6pt,right=6pt,top=3pt,bottom=3pt,before skip=4pt,after skip=9pt,fontupper=\sffamily\small}
\newtcolorbox{secnote}{enhanced,breakable,colback=secb,colframe=secf,boxrule=0pt,leftrule=3pt,arc=0pt,left=6pt,right=6pt,top=3pt,bottom=3pt,before skip=4pt,after skip=9pt,fontupper=\sffamily\small}
\newtcolorbox{tabnote}{enhanced,breakable,colback=tabb,colframe=tabf,boxrule=0pt,leftrule=3pt,arc=0pt,left=6pt,right=6pt,top=3pt,bottom=3pt,before skip=6pt,after skip=4pt,fontupper=\sffamily\small}
\newcommand{\nlabel}[1]{\textbf{#1}\ }
\newtheorem{proposition}{Proposition}
\newtheorem{definition}{Definition}
\newcommand{\IEEEPARstart}[2]{#1#2}
\newenvironment{IEEEkeywords}{\par\medskip\noindent\textbf{Keywords: }}{\par\medskip}
\makeatletter\newcommand{\tabinput}[1]{\@@input %(src)s/#1 }\makeatother
\providecommand{\IEEEauthorrefmark}[1]{}
\providecommand{\balance}{}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}
\fancyfoot[L]{\sffamily\footnotesize Guided reading copy. Not the submission version.}\fancyfoot[R]{\sffamily\footnotesize\thepage}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\floatplacement{table}{H}\floatplacement{figure}{H}
\sloppy
"""

def esc(t): return t

def hl_tokens(toks):
    out = []
    for t in toks:
        m = re.match(r"\\(emph|textbf|textit)\{(.*)\}([.,;:]?)$", t, re.S)
        if m and " " in m.group(2) and m.group(2).count("{") == m.group(2).count("}"):
            ws = m.group(2).split(" ")
            out += ["\\%s{%s}" % (m.group(1), w) for w in ws[:-1]] + ["\\%s{%s}%s" % (m.group(1), ws[-1], m.group(3))]
        else:
            out.append(t)
    return "\\hlsp ".join("\\hlw{%s}" % t for t in out)

def render_par(text, hls):
    ss = sentences(text)
    return " ".join(hl_tokens(s) if (i + 1) in hls else " ".join(s) for i, s in enumerate(ss))

def box(env, label, text): return "\\begin{%s}\\nlabel{%s}%s\\end{%s}\n" % (env, label, text, env)

doc, n, pending, head_pending, in_app = [], {"par": 0, "env": 0, "head": 0}, None, None, False
for kind, text in blocks(body):
    if kind == "raw":
        if text.strip().startswith(("\\maketitle", "\\titlepgskip")): continue
        doc.append(text); continue
    if head_pending:
        doc.append(box("secnote", "This part:", head_pending)); head_pending = None
    n[kind] += 1
    tag = {"par": "P", "env": "E", "head": "H"}[kind] + str(n[kind])
    if kind == "head":
        if pending: doc.append(box("note", "In simple words:", pending)); pending = None
        doc.append("\n" + text)
        head_pending = notes.H.get(tag)
    elif kind == "par":
        hls, note = notes.P.get(tag, ([], None))
        doc.append("\n" + render_par(text, set(hls)) + "\n")
        if note:
            if re.search(r"[.!?)}]\s*$", text.strip()):
                doc.append(box("note", "In simple words:", note))
            else:
                pending = note
    else:
        tnote = notes.E.get(tag)
        if text.lstrip().startswith("\\begin{abstract}"):
            inner = text.split("\\begin{abstract}", 1)[1].rsplit("\\end{abstract}", 1)[0].strip()
            doc.append("\n\\section*{Abstract}\n" + render_par(inner, set(getattr(notes, "ABS_HL", []))) + "\n")
            if tnote: doc.append(box("note", "In simple words:", tnote))
            continue
        text = text.replace("{table*}", "{table}").replace("{figure*}", "{figure}")
        text = re.sub(r"\\begin\{(table|figure)\}\[[^\]]*\]", r"\\begin{\1}[H]", text)
        if "\\begin{tabular}" in text and "\\begin{table}" in text:
            text = text.replace("\\begin{tabular}", "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{\\begin{tabular}", 1)
            k = text.rindex("\\end{tabular}") + len("\\end{tabular}")
            text = text[:k] + "}" + text[k:]
        text = re.sub(r"(?:\d*\.\d+)?\\columnwidth", lambda m: "0.62\\linewidth", text).replace("\\centering\\scriptsize", "\\centering\\footnotesize").replace("width=\\linewidth", "width=0.8\\linewidth").replace("width=\\textwidth", "width=0.9\\linewidth")
        if tnote and re.search(r"\\end\{(table|figure)\}\s*$", text):
            text = re.sub(r"\\end\{(table|figure)\}\s*$", lambda m: box("tabnote", "How to read this:", tnote).replace("\\", "\\\\") and (box("tabnote", "How to read this:", tnote) + "\\end{%s}" % m.group(1)), text)
            doc.append("\n" + text + "\n")
        else:
            doc.append("\n" + text + "\n")
            if tnote: doc.append(box("tabnote", "In simple words:", tnote))
        if pending and not re.search(r"\\begin\{(table|figure)", text):
            pass  # the note waits for the paragraph that continues after the equation
    if kind == "par" and pending and re.search(r"[.!?)}]\s*$", text.strip()) and notes.P.get(tag, ([], None))[1] is None:
        doc.append(box("note", "In simple words:", pending)); pending = None

front = "\\begin{document}\n\\begin{center}{\\sffamily\\footnotesize\\color{secf} " + notes.SUB + "}\\\\[6pt]{\\Large\\bfseries " + notes.TITLE + "\\par}\\end{center}\n"
front += "\\begin{tcolorbox}[colback=white,colframe=black!40,boxrule=0.5pt,arc=2pt,fontupper=\\sffamily\\small]\\textbf{How to use this copy.} The paper's own words are unchanged. \\hlw{Yellow}\\hlsp\\hlw{highlight} marks the sentences that matter most. Three kinds of boxes explain things in simple words:\\par\\smallskip" \
    + box("secnote", "This part:", "what a section is for.") + box("note", "In simple words:", "what the paragraph above says.") + box("tabnote", "How to read this:", "how to read a table or figure.") \
    + "A reader in a hurry can read only the boxes and the yellow text.\\end{tcolorbox}\n"
front += "\\begin{tcolorbox}[colback=secb,colframe=secf,boxrule=0.5pt,arc=2pt,fontupper=\\sffamily\\small,title={The whole paper in a few lines},fonttitle=\\sffamily\\bfseries]\\begin{enumerate}\\setlength{\\itemsep}{1pt}" \
    + "".join("\\item " + x for x in notes.SUMMARY) + "\\end{enumerate}\\end{tcolorbox}\n"
front += "\\begin{tcolorbox}[enhanced,breakable,colback=tabb,colframe=tabf,boxrule=0.5pt,arc=2pt,fontupper=\\sffamily\\small,title={Words you need},fonttitle=\\sffamily\\bfseries]\\begin{description}\\setlength{\\itemsep}{1pt}" \
    + "".join("\\item[%s] %s" % g for g in notes.GLOSSARY) + "\\end{description}\\end{tcolorbox}\n\\bigskip\n"

tex = PRE % {"src": srcdir} + macros + "\n" + front + "\n".join(doc) + "\n\n" + bib + "\n\\end{document}\n"
os.makedirs("out", exist_ok=True)
open(f"out/{out}.tex", "w").write(tex)
for _ in range(3):
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-directory", "out", f"out/{out}.tex"], capture_output=True, text=True, errors="replace")
log = open(f"out/{out}.log", errors="replace").read()
errs = re.findall(r"^! .*(?:\n.*){0,3}", log, re.M)
print("errors:", len(errs)); print("\n".join(errs[:8]))
print(re.findall(r"Output written.*", log)[-1:] , len(re.findall(r"Overfull \\hbox", log)), "overfull;", "undefined refs:", len(re.findall(r"undefined", log)))
