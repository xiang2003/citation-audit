"""Results audit (the `results-audit` skill): every result number in the paper must
come from the generated macros in paper/numbers.tex or paper/tables/.

    python -m citeaudit.audit_numbers paper/main.tex [--numbers paper/numbers.tex]

Flags (1) literal percentages and decimals typed into the text, and (2) macros
the text uses that numbers.tex does not define. Exit code 1 if anything is found.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_NUM = re.compile(r"(?<![\\\w.{-])(\d+\.\d+|\d+(?:\\?%))(?![\w}])")
# Contexts where numbers are layout, not results.
_SKIP_LINE = re.compile(r"\\(includegraphics|vspace|hspace|setlength|usepackage|documentclass|"
                        r"input|label|ref|cite|bibliographystyle|columnwidth|linewidth|"
                        r"textwidth|newcommand|def|arraystretch)")
_MACRO = re.compile(r"\\([A-Z][A-Za-z]+)")


def _tex_files(main: Path) -> list[Path]:
    files, todo = [], [main]
    while todo:
        f = todo.pop()
        if f in files or not f.exists():
            continue
        files.append(f)
        for inc in re.findall(r"\\(?:input|include)\{([^}]+)\}", f.read_text(encoding="utf-8")):
            p = (main.parent / inc)
            p = p if p.suffix else p.with_suffix(".tex")
            if "numbers" not in p.name and "tables" not in p.parts:
                todo.append(p)
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tex")
    ap.add_argument("--numbers", help="generated macro file (default: numbers.tex next to tex)")
    args = ap.parse_args(argv)
    main_tex = Path(args.tex)
    numbers = Path(args.numbers) if args.numbers else main_tex.parent / "numbers.tex"
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", numbers.read_text(encoding="utf-8"))) \
        if numbers.exists() else set()

    problems = []
    for f in _tex_files(main_tex):
        in_env = False
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            code = re.sub(r"(?<!\\)%.*", "", line)
            if re.search(r"\\begin\{(figure|table)", code):
                in_env = True
            if re.search(r"\\end\{(figure|table)", code):
                in_env = False
            if not code.strip() or _SKIP_LINE.search(code) or in_env:
                continue
            for m in _NUM.finditer(code):
                problems.append(f"{f}:{i}: literal number '{m.group(1)}' -- use a macro from {numbers.name}")
            for m in _MACRO.finditer(code):
                name = m.group(1)
                if defined and name not in defined and re.match(r"(All|Closed|Retrieval|Diff|Judge|N)[A-Z]", name):
                    problems.append(f"{f}:{i}: macro \\{name} is not defined in {numbers.name}")
    for p in problems:
        print(p)
    print(f"{len(problems)} problem(s); {len(defined)} generated macros available")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
