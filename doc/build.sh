#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
temp="$(mktemp -d .guide.XXXXXXXX)"
trap 'rm -rf -- "$temp"' EXIT
pandoc method.md --from markdown+tex_math_dollars+raw_tex --standalone -N \
    -V geometry:"a4paper,left=19mm,right=19mm,top=21mm,bottom=20mm" \
    -V fontsize=11pt -V mainfont="Noto Serif" -V sansfont="Lato" \
    -V monofont="DejaVu Sans Mono" -V monofontoptions=Scale=0.85 \
    -V colorlinks=true -H style.tex --syntax-highlighting=tango -t latex -o method.tex
for run in 1 2; do
    xelatex -output-directory="$temp" -interaction=nonstopmode -halt-on-error method.tex > render.log || { tail -32 render.log;exit 1; }
done
mv "$temp/method.log" method.log
mv "$temp/method.pdf" method.pdf
pdfinfo method.pdf |grep -E 'Pages|Page size'
grep -E '(Overfull|Missing character)' method.log |head -15 || true
