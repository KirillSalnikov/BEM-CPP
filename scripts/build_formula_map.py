"""Render the Russian execution map. Readers and the freshness check need no Pandoc."""
import argparse
import hashlib
import html
from html.parser import HTMLParser
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs/formulas.md'
PAGE = SOURCE.with_suffix('.html')
CSS = """
:root{color:#162e3b;background:#fbfcfb;font:17px/1.65 'Source Sans 3',system-ui,sans-serif}
*{box-sizing:border-box}body{margin:0}header,main,.layout{min-width:0}header{padding:2.8rem max(4vw,1rem) 1rem;border-bottom:1px solid #bdcbcf}
h1,h2,h3{line-height:1.2;text-wrap:balance}h1{font-size:clamp(1.9rem,4vw,3.1rem);margin:0 0 .4rem}
h2{font-size:1.75rem;border-bottom:2px solid #92adb4;padding-bottom:.45rem;margin-top:2.8rem}
h3{font-size:1.3rem;margin-top:2.3rem}a{color:#09596b;text-underline-offset:.15em}
.layout{max-width:84rem;margin:auto;display:grid;grid-template-columns:minmax(12rem,17rem) minmax(0,56rem);gap:3vw;padding:0 3vw 3rem}
nav{position:sticky;top:1rem;align-self:start;max-height:95vh;overflow:auto;padding:1rem 0}nav ol{padding-left:1.55rem}
nav li{padding:.18rem 0} main{padding:0 0 2rem} p{margin:.75rem 0}strong{color:#173e4d}
math{font-family:'STIX Two Math','Cambria Math','Latin Modern Math',math}
.equation{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:.4rem;padding:.65rem .6rem;background:#edf3f3;border-left:3px solid #59919b;margin:1rem 0}
.equation p{min-width:0;overflow-x:auto;margin:0;padding:.4rem .2rem}.eqref{font-size:.8rem;text-decoration:none}
math[display=block]{margin:.15rem auto;width:max-content;max-width:none}code{font: .87em/1.5 ui-monospace,monospace;overflow-wrap:anywhere}
details{margin:.5rem 0;font-size:.91rem}summary{cursor:pointer;color:#21576a;overflow-wrap:anywhere}pre{overflow:auto;background:#eaf0f2;padding:.8rem}pre code{white-space:pre}
table{border-collapse:collapse;width:100%;margin:.7rem 0}th,td{text-align:left;vertical-align:top;padding:.5rem;border-bottom:1px solid #d5dfe0}
.route{display:grid;gap:.5rem;grid-template-columns:repeat(auto-fit,minmax(11rem,1fr));margin:1rem 0}.route div{border-top:3px solid #669198;padding:.6rem;background:#edf3f3}.route a{display:block}
:target{scroll-margin-top:1rem} @media(max-width:800px){.layout{display:block;padding:0 1rem}nav{position:static;max-height:none}table{display:block;overflow:auto}}
@media print{.layout{display:block}nav{display:none}body{background:white;color:black;font-size:11pt}h2,h3{break-after:avoid}.equation,table tr{break-inside:avoid}header{padding:0}details{font-size:9pt}}
"""
MARKER = re.compile(r'^@code ([^|\n]+) \| ([^|\n]+) \| (\d+)$', re.M)


def excerpt(match):
    name, anchor, count = match.groups()
    lines = (ROOT / name).read_text().splitlines()
    hits = [j for j, line in enumerate(lines) if anchor in line]
    if len(hits) != 1:
        raise ValueError(f'{name}: "{anchor}" has {len(hits)} matches')
    j = hits[0]
    sample = '\n'.join(f'{n+1:5}  {lines[n]}'.rstrip() for n in range(j, min(j+int(count), len(lines))))
    return (f'<details><summary>Код · {html.escape(name)} · строка {j+1}</summary>\n'
            f'<pre><code>{html.escape(sample)}</code></pre>\n'
            f'<a href="../{html.escape(name)}">Открыть исходный файл</a></details>')


def inputs():
    source = MARKER.sub(excerpt, SOURCE.read_text())
    if '@code ' in source:
        raise ValueError('Malformed @code reference')
    version = (ROOT/'VERSION').read_text().strip()
    digest = hashlib.sha256(Path(__file__).read_bytes() + version.encode() + source.encode()).hexdigest()
    return source, version, digest


def number_equations(source):
    section, number, local = '', 0, 0
    tokens = re.compile(r'^#{2,3} .*?\{#([\w-]+)\}$|^\$\$\n([\s\S]+?)\n\$\$$', re.M)

    def label(match):
        nonlocal section, number, local
        if match[1]:
            section, local = match[1], 0
            return match[0]
        number += 1
        local += 1
        anchor = f'eq-{section}-{local}'
        return (f'::: {{#{anchor} .equation}}\n\n{match[0]}\n\n'
                f'<a class="eqref" href="#{anchor}" aria-label="Формула {number}">({number})</a>\n\n:::')

    return tokens.sub(label, source)


def render(source, version):
    command = [os.environ.get('PANDOC', 'pandoc'), '--from=markdown+raw_html', '--to=html5',
               '--mathml', '--wrap=none', '--fail-if-warnings']
    if os.environ.get('PANDOC_DATA_DIR'):
        command.append('--data-dir=' + os.environ['PANDOC_DATA_DIR'])
    result = subprocess.run(command, input=number_equations(source), text=True, capture_output=True)
    if result.returncode:
        raise SystemExit(result.stderr or 'Pandoc failed')
    menu = ''.join(f'<li><a href="#{key}">{html.escape(title)}</a></li>'
                   for title, key in re.findall(r'^## (.+) \{#([\w-]+)\}$', source, re.M))
    return f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Математика и исполнение · BEM-CPP</title><style>{CSS}</style></head>
<body><header><h1>От граничного уравнения до матрицы Мюллера</h1>
<p>BEM-CPP {version} · <a href="manual/MANUAL.md">Руководство</a> · <a href="../AGENTS.md">Протокол работы с кодом</a></p></header>
<div class="layout"><nav aria-label="Разделы"><strong>Содержание</strong><ol>{menu}</ol></nav>
<main>{result.stdout}</main></div></body></html>
'''


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            if attrs['id'] in self.ids:
                raise ValueError('Duplicate id: ' + attrs['id'])
            self.ids.add(attrs['id'])
        if tag == 'a' and 'href' in attrs:
            self.links.append(attrs['href'])


def check_links(body):
    parser = Links()
    parser.feed(body)
    for link in parser.links:
        if link.startswith('#'):
            if link[1:] not in parser.ids:
                raise ValueError('Broken section link: ' + link)
        elif not link.startswith(('https://', 'http://')) and not (PAGE.parent/link.split('#')[0]).is_file():
            raise ValueError('Missing local source: ' + link)


def signature(body, digest):
    output = hashlib.sha256(body.encode()).hexdigest()
    return f'<!-- source {digest} html {output} -->\n'


def check():
    _, _, digest = inputs()
    body, marker = PAGE.read_text().rsplit('<!-- source ', 1)
    if signature(body, digest) != '<!-- source ' + marker:
        raise ValueError('Rebuild docs/formulas.html with scripts/build_formula_map.py')
    check_links(body)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    if parser.parse_args().check:
        check()
    else:
        source, version, digest = inputs()
        body = render(source, version)
        check_links(body)
        PAGE.write_text(body + signature(body, digest))
