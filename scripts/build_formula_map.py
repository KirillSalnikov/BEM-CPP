"""Build the offline formula index from unique anchors in the release sources."""
import argparse
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'docs/formulas.html'
GROUPS = {
    'Мюллер': [
        ('Блочные строки для токов J и M', 'A₁₁ = iK₁/ω, A₂₂ = −iK₁/ω; A₁₂ = (εᵢ+εₑ)S/2 + K₂ε, A₂₁ = (μᵢ+μₑ)S/2 + K₂μ.',
         'src/muller_dense.cpp', 'const cdouble omega = k_exterior;', 23),
        ('Компенсация сингулярности', 'H = ∇∇(Gₑ − Gᵢ). При малом kr член порядка n пропорционален (n−1) rⁿ⁻³ [I + (n−3) uuᵀ].',
         'src/muller_nodal.cpp', 'if (scaled_radius < taylor_switch) {', 24, 'MullerTensor3 muller_hessian_difference('),
        ('Правый предобуславливатель', 'A P⁻¹ y = b, x = P⁻¹ y. Локальные блоки строятся один раз и факторизуются.',
         'src/muller_mbj_fmm.cpp', 'void MullerMbjPreconditioner::build(', 15),
    ],
    'Дирак': [
        ('Материальные веса', 'c=1/m, ε=m². Диагональные P, N, P′, N′ удовлетворяют P N′ + N P′ = I.',
         'src/dirac_transmission.cpp', 'Scaling scaling(C m){', 14),
        ('Действие двух сред', 'Ah = h + P Eᵢ N′h − N Eₑ P′h. Внешней среде соответствует индекс 0, внутренней — 1.',
         'src/dirac_transmission.cpp', 'void Transmission::apply(const C*h,C*out)const{', 7),
        ('След падающего поля', 'b = 2N f. Для единичного направления d и поляризации e магнитное поле пропорционально d × e.',
         'src/dirac_transmission.cpp', 'void Transmission::rhs(', 13),
    ],
    'PMCHWT': [
        ('Ребро и две панели', 'На каждом общем ребре есть электрический и магнитный коэффициенты RWG. Размер системы равен 2Nₑ.',
         'src/rwg.cpp', 'RWG build_rwg(', 24),
        ('Сборка электрического и магнитного уравнений', 'A₁₁ = ηₑLₑ + ηᵢLᵢ, A₁₂ = −(Kₑ+Kᵢ), A₂₁ = −A₁₂, A₂₂ = Lₑ/ηₑ + Lᵢ/ηᵢ. В базовом PMCHWT масштабы равны 1, k_identity = 0.',
         'src/operator_config.h', 'std::complex<double> ksum = K_ext[ij] + int_op_sign * K_int[ij];', 11),
        ('Независимое построение блоков', 'Слагаемые L и K обеих сред образуют четыре блока размера Nₑ × Nₑ. Эталон NumPy позволяет проверить знаки независимо от CUDA.',
         'scripts/operator_block_audit.py', 'def form_pmchwt_numpy(', 18),
    ],
    'От мод к наблюдаемым величинам': [
        ('Входные и выходные индексы', 'N = 2L(L+2). У каждой степени l две семьи волн и 2l+1 азимутальных индексов.',
         'scripts/tmatrix_reference.py', 'def modes(order):', 4),
        ('Усреднение по SO(3)', 'При усреднении элементы T-матрицы умножаются на комплексно-сопряжённые элементы этой же матрицы. Коэффициенты углового разложения сворачиваются до вычисления диаграммы при заданном θ.',
         'third_party/mstm/so3_average.f90', 'subroutine coefficients(', 22),
        ('Угловая диаграмма среднего', 'ct = cos θ. Разложение усреднённой матрицы по угловым функциям восстанавливает зависимость от направления наблюдения.',
         'third_party/mstm/so3_average.f90', 'subroutine ranorienscatmatrixcalc(', 22),
        ('Матрица одной ориентации', 'Mᵢⱼ = Re Tr(σᵢ J σⱼ J†)/2. Здесь J — матрица Джонса после проекции полей на локальный поляризационный базис и умножения на ka.',
         'scripts/scattering_frame.py', 'def mueller(fields, et, ep, ka):', 7),
    ],
}


def page():
    version = (ROOT / 'VERSION').read_text().strip()
    parts = ['''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Формулы и код · BEM-CPP</title>
<style>body{max-width:60rem;margin:auto;padding:2rem 5vw;color:#192b37;font:1rem/1.6 system-ui,sans-serif}
nav{display:flex;flex-wrap:wrap;gap:1rem}a{color:#005288}section{margin:3rem 0}article{border-top:1px solid #bdccd2;padding:.8rem 0}
pre{overflow:auto;background:#f0f4f6;padding:1rem;line-height:1.4}summary{cursor:pointer}h1,h2,h3{line-height:1.25}
@media print{details pre{white-space:pre-wrap}nav{display:none}}</style>
<main><h1>Формулы и код BEM-CPP</h1>''',
             f'<p>Версия {version}. Фрагменты извлечены из файлов этой версии. Ссылки открывают файл в локальной копии или соответствующую строку ветки main на GitHub.</p><nav>']
    for i, title in enumerate(GROUPS):
        parts.append(f'<a href="#group{i}">{title}</a>')
    parts.append('</nav>')
    for i, (title, entries) in enumerate(GROUPS.items()):
        parts.append(f'<section id="group{i}"><h2>{title}</h2>')
        for name, formula, file, anchor, count, *scope in entries:
            lines = (ROOT / file).read_text().splitlines()
            start = 0
            if scope:
                start = next(j for j, line in enumerate(lines) if scope[0] in line)
                # Restrict the duplicate short-distance condition to its function.
                end = lines.index('}', start) + 1
            else:
                end = len(lines)
            matches = [j for j in range(start, end) if anchor in lines[j]]
            if len(matches) != 1:
                raise ValueError(f'{file}: expected one match for {anchor!r}, found {matches}')
            first = matches[0]
            sample = html.escape('\n'.join(lines[first:first + count]))
            github = f'https://github.com/KirillSalnikov/BEM-CPP/blob/main/{file}#L{first+1}'
            parts.append(f'<article><h3>{name}</h3><p>{html.escape(formula)}</p>'
                         f'<a href="../{file}">{file}</a> · <a href="{github}">строка {first+1} на GitHub</a>'
                         f'<details><summary>Исходный код</summary><pre><code>{sample}</code></pre></details></article>')
        parts.append('</section>')
    return '\n'.join(parts) + '</main></html>\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    if parser.parse_args().check:
        if not PAGE.is_file() or PAGE.read_text() != page():
            raise SystemExit('Rebuild docs/formulas.html with scripts/build_formula_map.py')
    else:
        PAGE.write_text(page())
