#!/usr/bin/env python3
"""Build the survey's standalone XeLaTeX upload from a built source tree."""
import json
from pathlib import Path
import re
import sys
from zipfile import ZIP_DEFLATED, ZipFile

if len(sys.argv) != 3:
    sys.exit("usage: export_arxiv.py SOURCE_DIR OUTPUT_ZIP")
source, output = map(Path, sys.argv[1:])


def read(name):
    return (source / name).read_text(encoding="utf-8").removesuffix("\n")


tex = read("main.tex")
for name in ("preprint", "abstract", "article", "evidence"):
    tex = tex.replace(r"\input{" + name + "}", read(name + ".tex"))

# Preserve the original references bookmark and typeset the resolved entries.
begin = tex.index("\\makeatletter\n\\newcommand{\\tabinput}")
end = tex.index(r"\newcommand{\indexlegend}", begin)
bookmark = tex[tex.index(r"\clearpage\phantomsection", begin):tex.index(r"\bibliographystyle", begin)].strip()
tex = tex[:begin] + tex[end:]
tex = tex.replace(r"\referencessection", bookmark + "\n" + read("main.bbl"))
tex, tables = re.subn(r"^\\(?:tab)?input\{(results/\w+)\}$",
                      lambda m: read(m[1] + ".tex"), tex, flags=re.M)

# Expand the actual figure definition so captions, labels and Alt stay in sync.
prefix = r"\newcommand{\paperfig}[3]{"
begin = tex.index(prefix)
end = tex.index(r"\newcolumntype{L}", begin)
template = tex[begin + len(prefix):end].rstrip().removesuffix("}")
tex = tex[:begin] + tex[end:]
graphics = {}


def expand_figure(match):
    name, caption, label = match.groups()
    filename = name + ".pdf"
    graphics[filename] = (source / "figures" / filename).read_bytes()
    body = template.replace("figures/#1.pdf", filename)
    return body.replace("#1", name).replace("#2", caption).replace("#3", label)


tex = re.sub(r"^\\paperfig\{(\w+)\}\{(.+)\}\{([^{}]+)\}$", expand_figure, tex, flags=re.M)
if tables != 11 or len(graphics) != 8 or re.search(
        r"\\(?:input|tabinput|paperfig|referencessection|bibliography(?:style)?)\{", tex):
    sys.exit("Unexpected source layout or unexpanded dependency")
config = {"process": {"compiler": "xelatex"},
          "sources": [{"filename": "main.tex", "usage": "toplevel"}]}
with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
    archive.writestr("00README.json", json.dumps(config, indent=2) + "\n")
    archive.writestr("main.tex", tex + "\n")
    for filename, data in graphics.items():
        archive.writestr(filename, data)
