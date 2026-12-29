"""Build the preprint PDF from manuscript.md, so the Markdown stays the single source.

    uv run python paper/build_pdf.py

Converts the subset of Markdown the manuscript uses (headings, emphasis, pipe tables, lists,
links, images) to LaTeX and compiles it with pdflatex. Writes paper/manuscript.tex and
paper/manuscript.pdf.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
PDFLATEX = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"

# pdflatex without unicode-math needs these spelled out.
UNICODE = {
    "—": "---", "–": "--", "’": "'", "‘": "`", "“": "``", "”": "''",
    "±": r"$\pm$", "×": r"$\times$", "≈": r"$\approx$", "≥": r"$\geq$", "≤": r"$\leq$",
    "∈": r"$\in$", "✓": r"\checkmark{}", "−": "-", "µ": r"$\mu$", "³": r"$^3$", "²": r"$^2$", "…": r"\ldots{}",
}

PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=1in]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{caption}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{setspace}
\usepackage{titlesec}
\titleformat{\section}{\normalfont\large\bfseries}{\thesection}{1em}{}
\titleformat{\subsection}{\normalfont\normalsize\bfseries}{\thesubsection}{1em}{}
\setlength{\parskip}{0.5em}
\setlength{\parindent}{0pt}
\captionsetup{font=small,labelfont=bf}
\begin{document}
"""


def escape(text: str) -> str:
    """Escape LaTeX specials, then apply inline Markdown, then map unicode."""
    for ch in ("\\", "{", "}", "&", "%", "$", "#", "_"):
        text = text.replace(ch, {"\\": r"\textbackslash{}"}.get(ch, "\\" + ch))
    text = text.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
    # Inline markdown, innermost first.
    text = re.sub(r"`([^`]+)`", r"\\texttt{\1}", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: f"\\href{{{m.group(2)}}}{{{m.group(1)}}}", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\\textit{\1}", text)
    for a, b in UNICODE.items():
        text = text.replace(a, b)
    # Bare URLs left after link handling.
    return re.sub(r"(?<!\{)(https?://[^\s,)]+)", r"\\url{\1}", text)


def table(rows: list[str]) -> str:
    """One pipe table to a booktabs tabular."""
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    header, body = cells[0], cells[2:]  # row 1 is the --- separator
    spec = "l" + "r" * (len(header) - 1)
    out = [r"\begin{center}", r"\small", f"\\begin{{tabular}}{{{spec}}}", r"\toprule"]
    out.append(" & ".join(escape(c) for c in header) + r" \\")
    out.append(r"\midrule")
    out += [" & ".join(escape(c) for c in row) + r" \\" for row in body]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    return "\n".join(out)


def convert(md: str) -> str:
    lines = md.split("\n")
    out: list[str] = []
    i, in_list = 0, False

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            out.append(r"\end{itemize}")
            in_list = False

    while i < len(lines):
        line = lines[i]

        if line.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].strip()) <= set("|-: "):
            close_list()
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            out.append(table(block))
            continue

        if match := re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", line):
            close_list()
            out += [
                r"\begin{figure}[htbp]", r"\centering",
                f"\\includegraphics[width=\\textwidth]{{{match.group(2)}}}",
                r"\end{figure}",
            ]
        elif line.startswith("---") and line.strip() == "---":
            close_list()
        elif match := re.match(r"^(#{1,4})\s+(.*)", line):
            close_list()
            level = len(match.group(1))
            title = escape(re.sub(r"^\d+(\.\d+)*\.?\s+", "", match.group(2)))
            if level == 1:
                out.append(f"\\begin{{center}}\n{{\\LARGE\\bfseries {title}}}\n\\end{{center}}\n\\vspace{{0.5em}}")
            else:
                out.append(f"\\{'sub' * (level - 2)}section*{{{title}}}")
        elif re.match(r"^[-*]\s+", line):
            if not in_list:
                out.append(r"\begin{itemize}")
                in_list = True
            out.append(r"\item " + escape(re.sub(r"^[-*]\s+", "", line)))
        elif not line.strip():
            close_list()
            out.append("")
        else:
            close_list()
            out.append(escape(line))
        i += 1

    close_list()
    return PREAMBLE + "\n".join(out) + "\n\\end{document}\n"


def main() -> None:
    tex = HERE / "manuscript.tex"
    tex.write_text(convert((HERE / "manuscript.md").read_text()))
    for _ in range(2):  # twice, so hyperref settles
        result = subprocess.run(
            [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", tex.name],
            cwd=HERE, capture_output=True, text=True,
        )
    if result.returncode != 0:
        print(result.stdout[-3000:])
        raise SystemExit("pdflatex failed")
    for suffix in (".aux", ".log", ".out"):
        tex.with_suffix(suffix).unlink(missing_ok=True)
    print(f"wrote {tex.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
