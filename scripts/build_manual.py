"""Generate the Russian short guide, or validate its receipt without TeX."""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "manual"
MD = DOC / "MANUAL.md"
PDF = DOC / "MANUAL.pdf"
RECEIPT = DOC / "SHA256SUMS"
VERSION = (ROOT / "VERSION").read_text().strip()


def figures():
    return [
        ROOT / "doc" / "figures" / f"{name}.{ext}"
        for name in ("convergence", "mesh")
        for ext in ("pdf", "png")
    ]


def receipt():
    files = [ROOT / "VERSION", Path(__file__).resolve(), MD, DOC / "style.tex", PDF, *figures()]
    return "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n"
        for p in files
    )


def source():
    def link(m):
        dest = m.group(1)
        if dest.startswith(("https://", "#")):
            return m[0]
        dest, _, anchor = dest.partition("#")
        path = (DOC / dest).resolve()
        name = path.relative_to(ROOT).as_posix()
        if not path.exists():
            raise SystemExit(f"broken manual link {dest}")
        if path.suffix == ".png":
            # Use vector originals for publication. The Markdown stays readable on GitHub.
            return "](" + dest[:-4] + ".pdf)"
        kind = "tree" if path.is_dir() else "blob"
        url = f"https://github.com/KirillSalnikov/BEM-CPP/{kind}/v{VERSION}/{quote(name)}"
        return "](" + url + ("#" + anchor if anchor else "") + ")"

    content = re.sub(r"\]\(([^)]+)\)", link, MD.read_text())
    sections = re.split(r"(?m)(?=^# )", content)
    if sections[0].strip() or len(sections) != 9:
        raise SystemExit("expected eight sections in the short guide")
    return "\n\n\\clearpage\n\n".join(sections[1:])


def run():
    content = source()
    with tempfile.TemporaryDirectory(prefix=".manual-", dir=DOC) as name:
        work = Path(name)
        tex = work / "MANUAL.tex"
        subprocess.run(
            [
                "pandoc",
                "--columns=128",
                "--from",
                "markdown+tex_math_dollars+raw_tex",
                "--to",
                "latex",
                "--standalone",
                "--number-sections",
                "--metadata",
                "lang=ru-RU",
                "-V",
                "geometry:a4paper,left=19mm,right=19mm,top=24mm,bottom=22mm",
                "-V",
                "fontsize=11pt",
                "-V",
                "mainfont=Noto Serif",
                "-V",
                "sansfont=Lato",
                "-V",
                "monofont=DejaVu Sans Mono",
                "-V",
                "monofontoptions=Scale=0.825",
                "--syntax-highlighting=tango",
                "-H",
                "style.tex",
                "-o",
                tex,
            ],
            text=True,
            input=content,
            cwd=DOC,
            check=True,
        )
        for _ in range(2):
            proc = subprocess.run(
                [
                    "xelatex",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    f"-output-directory={work}",
                    tex,
                ],
                cwd=DOC,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if proc.returncode:
                raise SystemExit(proc.stdout[-1800:])
        log = (work / "MANUAL.log").read_text()
        problems = re.findall(r"(?m)^.*(?:Overfull|Missing character|undefined references).*$", log)
        output = work / "MANUAL.pdf"
        data = subprocess.check_output(["pdfinfo", output], text=True)
        count = int(re.search(r"Pages:\s*(\d+)", data)[1])
        if count != 8 or problems:
            text = subprocess.check_output(["pdftotext", "-layout", output, "-"], text=True)
            for i, page in enumerate(text.split("\f")[:count], 1):
                print(
                    i,
                    " | ".join(line.strip()[:70] for line in page.splitlines()[1:] if line.strip())[
                        :130
                    ],
                )
            raise SystemExit(f"expected 8 clean pages, got {count}\n" + "\n".join(problems[:16]))
        shutil.copyfile(output, PDF)
    RECEIPT.write_text(receipt())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        source()
        if not RECEIPT.exists() or RECEIPT.read_text() != receipt():
            raise SystemExit("manual inputs or PDF changed, run python3 scripts/build_manual.py")
    else:
        run()
    print(f"BEM-CPP {VERSION} manual OK")


if __name__ == "__main__":
    main()
