"""Resolve @code markers to versioned line links and render a self-contained map."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"
TEMPLATE = DOC / "formulas.md.in"
MARKDOWN = DOC / "formulas.md"
OUT = DOC / "formulas.html"
BASE = "https://github.com/KirillSalnikov/BEM-CPP/blob/v" + (ROOT / "VERSION").read_text().strip()
PATTERN = re.compile(r"^@code (\S+) \| (.+)$", re.M)
CSS = """<style>
body{max-width:57rem;padding:2rem;color:#17364a;font:17px/1.53 system-ui,sans-serif}
h1,h2{color:#11365b;line-height:1.16;letter-spacing:-.02em}
h2{border-top:1px solid #c5d6d9;padding-top:1.45rem;margin-top:2rem}
nav {background:#f0f7f8;padding:.5rem 1rem;border-radius:.5rem}
a{color:#006963;text-underline-offset:3px} a:hover{color:#bd4d14}
code{font-size:.865em} math[display=block]{overflow-x:auto;padding:.6rem 0}
@media(max-width:600px){body{font-size:15px;padding:1rem}math{font-size:.9em}}
</style>"""


def render_source():
    text = TEMPLATE.read_text()

    def replace(match):
        name, needle = match.groups()
        lines = (ROOT / name).read_text().splitlines()
        hits = [i + 1 for i, line in enumerate(lines) if needle in line]
        if len(hits) != 1:
            raise SystemExit(f"{name} expected one occurrence of {needle!r}, found {len(hits)}")
        symbol = needle.rstrip(" ({").split()[-1]
        if not symbol.isidentifier():
            raise SystemExit(f"cannot identify symbol in {needle!r}")
        return f"- [`{symbol}`]({BASE}/{name}#L{hits[0]}) · `{name}`, строка {hits[0]}"

    source = PATTERN.sub(replace, text)
    if "@code" in source:
        raise SystemExit("unresolved code markers")
    return source


def digest(text):
    return sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    md = render_source()
    # GitHub displays Pandoc's YAML as a table. Write a heading in its place.
    title = re.match(r'^---\ntitle: "([^"\n]+)"\nlang: ru\n---\n', md)
    if not title:
        raise SystemExit("missing formula map title")
    github = (
        f"# {title[1]}\n\n"
        "<!-- Generated from docs/formulas.md.in by scripts/build_formula_map.py -->\n"
        + md[title.end() :]
    )
    source = digest(md + CSS + Path(__file__).read_text())

    def content(html):
        return f"<!-- source {source} | rendered {digest(html)} -->\n" + html

    if args.check:
        data = OUT.read_text()
        if data != content(data.partition("\n")[2]) or MARKDOWN.read_text() != github:
            raise SystemExit("run python3 scripts/build_formula_map.py")
    else:
        with tempfile.TemporaryDirectory() as work:
            css = Path(work) / "map.html"
            css.write_text(CSS)
            cmd = [
                "pandoc",
                "--from",
                "markdown+tex_math_dollars",
                "--to",
                "html5",
                "--mathml",
                "--fail-if-warnings",
                "--standalone",
                "--toc",
                "--section-divs",
                "--include-in-header",
                css,
                "--metadata",
                "toc-title=Разделы",
            ]
            result = subprocess.run(cmd, text=True, input=md, check=True, stdout=subprocess.PIPE)
        OUT.write_text(content(result.stdout))
        MARKDOWN.write_text(github)
    print("Formula map OK")


if __name__ == "__main__":
    main()
