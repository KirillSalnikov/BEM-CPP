"""BEM-CPP. Полноволновое рассеяние на однородной диэлектрической частице."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from . import average_t, backscatter, column_krylov, direct, direct_orientations, facets, prism, tuning
from .cases import ASPECT, THETA, WAVE
from .mesh import load_mesh

ROOT = prism.ROOT
VERSION = (ROOT / "VERSION").read_text().strip()
COLUMNS = ("sciice-column", "prism")
TASKS = ("fixed", "numeric-average", "analytic-average", "tmatrix", "backscatter")
METHODS = """Уравнение Мюллера для электрического и магнитного поверхностных токов

  d6h      правильная шестиугольная призма, вещественный показатель
  facets   одна замкнутая граница, OBJ, STL, MBS DAT, гречанка или сфера
  auto     выбор по форме и материалу

  fixed             одно падение или список --incident-file, две поляризации
  numeric-average   квадратура по ориентациям при прямом падении плоских волн
  analytic-average  однородное среднее SO(3) через T-матрицу
  tmatrix           сохранить только T-матрицу и диагностику
  backscatter       угловая квадратура только назад, D6h, M11, M22, M44 и LDR

По умолчанию для D6h подбираются устройство, сборка и размещение блоков.
В ./bem plan смотрите optimization, поле reason объясняет выбор.
--device cpu или cuda фиксирует устройство, --no-auto-tune отключает подбор.
--economy ограничивает память, --save-t сохраняет T-матрицу после усреднения.

./bem solve --help     параметры, единицы и примеры
./bem plan --brief --ka 80   выбор метода, флаги, память и диск
./bem mesh greek       проверить исходный OBJ без решения
./bem ensemble --help  среднее по набору форм равного веса и ориентациям
"""


def show(data):
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def read(path):
    return json.loads(Path(path).read_text())


def positive(value):
    v = float(value)
    if not (math.isfinite(v) and v > 0):
        raise argparse.ArgumentTypeError("требуется положительное конечное число")
    return v


def material(value):
    try:
        index = complex(value.replace("i", "j"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("задайте 1.3116 или 1.6+0.002i") from exc
    if not (np.isfinite(index) and index.real > 0 and index.imag >= 0):
        raise argparse.ArgumentTypeError("при exp(−iωt) нужен Re(m)>0 и Im(m)≥0")
    return index


def device(requested):
    if requested != "auto":
        return requested
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0") in ("", "-1"):
        return "cpu"
    if (ROOT / "build/prism_cuda").is_file() and shutil.which("nvidia-smi"):
        try:
            if subprocess.check_output(
                ["nvidia-smi", "-L"], timeout=4, stderr=subprocess.DEVNULL
            ).startswith(b"GPU "):
                return "cuda"
        except (OSError, subprocess.SubprocessError):
            pass
    return "cpu"


def angle_args(p):
    opts = p.add_mutually_exclusive_group()
    opts.add_argument(
        "--angles", type=float, nargs="+", help="углы рассеяния в градусах, например 0 90 180"
    )
    opts.add_argument("--ntheta", type=int, help="число углов от 0 до 180° включительно, обычно 1801")
    opts.add_argument("--angle-file", type=Path, help="текстовый файл, один угол в градусах на строку")


def angles(a):
    if a.angles is not None:
        return facets.angles_array(a.angles)
    if a.angle_file is not None:
        return facets.angles_array(np.loadtxt(a.angle_file, ndmin=1))
    if a.ntheta is not None:
        if not 2 <= a.ntheta <= 100000:
            raise ValueError("--ntheta от 2 до 100000")
        return np.linspace(0.0, 180.0, a.ntheta)
    return THETA


def equipment(p, tune=False):
    p.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default=None if tune else "cpu",
        help=("для вещественной призмы FP32 переход на GPU от ka=30, для осевого падения от 45. "
              "При μ ≥ 0.5 и standard/fine пороги 25 и 40. cpu и cuda фиксируют устройство, "
              "auto пробует GPU и на малых размерах" if tune else
              "процессор или процессор с NVIDIA GPU, по умолчанию cpu"),
    )
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    p.add_argument("-j", "--threads", type=int, default=None if tune else min(8, n),
                   help="до 8 потоков, до 16 для призм от ka=20 на CPU, от 60 для T-матрицы "
                        "с CUDA и от 80 для плоских волн с CUDA"
                   if tune else "число потоков CPU")
    p.add_argument("-o", "--out", type=Path, help="новый каталог результата")


def common(p, ensemble=False):
    if ensemble:
        p.set_defaults(shape="ensemble", method="facets", task="analytic-average")
        p.add_argument(
            "--shapes", required=True, nargs="+", help="файлы или встроенные формы равного веса"
        )
        p.add_argument(
            "--so3-threads",
            type=int,
            default=0,
            help="отдельные потоки усреднения одновременно с решением следующей формы, 0 последовательно",
        )
        p.add_argument("--keep-members", action="store_true", help="сохранить среднее для каждой формы")
        p.add_argument(
            "--resume",
            action="store_true",
            help="продолжить прерванный ансамбль из того же каталога, включает --keep-members",
        )
    else:
        p.add_argument(
            "--shape",
            default="sciice-column",
            help="sciice-column, prism, sphere, greek или файл OBJ/STL/DAT",
        )
        p.add_argument(
            "--method",
            choices=("auto", "muller", "d6h", "facets"),
            default="auto",
            help="формулировка Мюллера, auto выбирает реализацию",
        )
        p.add_argument("--task", choices=TASKS, default="analytic-average")
    size = p.add_mutually_exclusive_group(required=True)
    size.add_argument("--ka", type=positive, help="2πa/λ по радиусу равновеликого шара")
    size.add_argument("--radius-um", type=positive, help="радиус равновеликого шара в мкм")
    p.add_argument(
        "--wavelength", type=positive, default=WAVE, help="длина волны в среде, мкм, по умолчанию 0.532"
    )
    p.add_argument(
        "--index", type=material, default=complex(1.3116), help="относительный m, например 1.6+0.002i"
    )
    p.add_argument("--loss", type=float, help="положительная мнимая часть m при exp(−iωt)")
    p.add_argument(
        "--aspect", type=positive, help="высота призмы / расстояние между параллельными гранями"
    )
    if not ensemble:
        p.add_argument(
            "--cavity-mu",
            type=float,
            default=0.0,
            help="для prism и sciice-column две пирамидальные полости глубиной μH/2, 0 ≤ μ < 1",
        )
    else:
        p.set_defaults(cavity_mu=0.0)
    p.add_argument("--preset", choices=tuple(prism.PRESETS),
                   help="плотность сетки и порядок, по умолчанию fast, с явным --economy по умолчанию fine")
    equipment(p, tune=not ensemble)
    p.set_defaults(auto_tune=False)
    if not ensemble:
        p.add_argument(
            "--no-auto-tune", action="store_false", dest="auto_tune", default=True,
            help="отключить новый подбор устройства, блочного LU, экономии памяти и БПФ, "
                 "оставить прежние умолчания и явные ключи",
        )
    if ensemble:
        p.set_defaults(save_t=False)
    else:
        p.add_argument("--save-t", action="store_true", help="оставить T-матрицу после усреднения")
        p.add_argument(
            "--keep-members", action="store_true", help="сохранить поля каждой строки --incident-file"
        )
    p.add_argument(
        "--plan", "--dry-run", dest="plan", action="store_true", help="показать план без расчёта"
    )
    p.add_argument("--verbose", action="store_true", help="вывести все показатели")
    p.add_argument("--fp64", action="store_true", help="двойная точность решения плотной системы")
    p.add_argument("--memory-gib", type=positive, help="бюджет оперативной памяти в ГиБ")
    p.add_argument("--scratch", type=Path, help="временные файлы общего решателя")
    p.add_argument(
        "--L", "--lmax", dest="order", type=int, help="максимальная степень сферических волн"
    )
    p.add_argument(
        "--check",
        "--residual-sites",
        type=prism.site_count,
        help="число узлов проверки невязки или all. Автоматический блочный LU D6h проверяет "
             "до 128 для fixed и T-матрицы, --krylov на D6h до 128 орбит, явный --economy до 32",
    )
    angle_args(p)
    orient = p.add_argument_group("Плоские волны")
    select = orient.add_mutually_exclusive_group()
    if ensemble:
        p.set_defaults(incident_file=None)
    else:
        select.add_argument(
            "--incident-file", type=Path, help="для fixed, строки β φ ψ [вес] в градусах"
        )
    select.add_argument(
        "--incident",
        type=float,
        nargs=2,
        metavar=("BETA", "PHI"),
        help="направление волны в осях тела, градусы",
    )
    select.add_argument(
        "--orientation",
        type=float,
        nargs=3,
        metavar=("A", "B", "G"),
        help="активный поворот тела ZYZ, градусы",
    )
    orient.add_argument(
        "--roll", type=float, help="поворот плоскости рассеяния вокруг падающего луча, градусы"
    )
    orient.add_argument(
        "--euler",
        type=int,
        nargs=3,
        metavar=("NPHI", "NBETA", "NROLL"),
        help="узлы прямой квадратуры по азимуту, cos β и вращению вокруг луча",
    )
    orient.add_argument(
        "--rqmc",
        type=int,
        nargs=3,
        metavar=("REPLICAS", "RAYS", "ROLLS"),
        help="независимые сетки Соболя, направлений на сетку (2^k), поворотов на направление",
    )
    orient.add_argument("--seed", type=int, help="начальное число для --rqmc, по умолчанию 0")
    orient.add_argument("--polar", type=int, help="число положительных узлов cos β для backscatter")
    orient.add_argument(
        "--direct-angles",
        action="store_true",
        help="numeric-average без интерполяции по углу рассеяния",
    )
    orient.add_argument(
        "--full-orbit", action="store_true", help="numeric-average без сокращения по отражениям призмы"
    )
    az = orient.add_mutually_exclusive_group()
    az.add_argument("--azimuth", type=int, help="узлы на сектор 30° для backscatter")
    az.add_argument("--azimuth-tail", type=float, help="порог адаптивной сетки backscatter")
    mesh = p.add_argument_group("Произвольная форма")
    mesh.add_argument("--ref", type=int, help="число разбиений каждого треугольника на четыре")
    mesh.add_argument(
        "--strict-mesh",
        action="store_true",
        help="отклонить вырожденные грани и исправление ориентации",
    )
    nodes = mesh.add_mutually_exclusive_group()
    nodes.add_argument(
        "--degree", type=int, choices=(0, 1, 2), help="степень интерполяции на треугольнике"
    )
    mesh.add_argument(
        "--max-patch-edge",
        type=positive,
        help="максимальное ребро треугольника в единицах 1/k при --density",
    )
    nodes.add_argument("--density", type=positive, help="порядок квадратуры на единицу длины k₀x")
    mesh.add_argument("--padding", type=float, help="добавочный порядок для переменной сетки")
    mesh.add_argument("--quad", type=int, help="порядок ближней квадратуры или добавка к спектральной")
    mesh.add_argument(
        "--reach",
        type=positive,
        help="радиус коррекции в единицах 1/k₀ для --density, иначе в диаметрах грани",
    )
    gpu = p.add_argument_group("CUDA и большие частицы")
    gpu.add_argument(
        "--gpu-weights",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="ближняя квадратура CUDA для призмы или треугольной сетки",
    )
    gpu.add_argument(
        "--tensor-lu",
        action="store_true",
        help="ускорить LU на треугольниках с проверкой невязки (CUDA FP32, T-матрица)",
    )
    gpu.add_argument(
        "--stream-lu",
        action="store_true",
        help="решить LU по блокам строк с хранением верхних блоков в ОЗУ",
    )
    gpu.add_argument(
        "--stream-bits",
        choices=(22, 32),
        type=int,
        help="бит на вещественное число в ОЗУ при --stream-lu, по умолчанию 32",
    )
    column_krylov.arguments(p, positive)
    gpu.add_argument(
        "--krylov", action="store_true", help="GMRES без плотной матрицы для fixed и --rqmc"
    )
    gpu.add_argument(
        "--gmres-schur", action="store_true",
        help="правый предобуславливатель с дополнением Шура и хранением FP16 для --mlfma-tuned",
    )
    gpu.add_argument(
        "--gmres-ray-pairs", action="store_true",
        help="совместно читать ближние поправки для пар направлений в --rqmc с --gmres-schur",
    )
    gpu.add_argument(
        "--gmres-join-angle", type=float, metavar="DEG",
        help="группировать для --gmres-schur соседние треугольники с углом между нормалями до DEG",
    )
    fft = gpu.add_mutually_exclusive_group()
    fft.add_argument(
        "--mlfma", action="store_true", help="многоуровневый перенос плоских волн для --krylov"
    )
    fft.add_argument(
        "--mlfma-compact", dest="mlfma", action="store_const", const="compact",
        help="MLFMA для --krylov с выбором по времени и контролем по прямому произведению",
    )
    fft.add_argument(
        "--mlfma-tuned", dest="mlfma", action="store_const", const="tuned",
        help="компактный MLFMA с меньшим порядком, ранней проверкой невязки и блоками по граням",
    )
    gpu.add_argument(
        "--mlfma-leaf", type=int, metavar="N",
        help="ребро нижней ячейки в единицах 1/k₀ для --mlfma-compact или --mlfma-tuned, 8–32, по умолчанию 16",
    )
    fft.add_argument(
        "--pfft", action="store_true", help="FFT дальних взаимодействий для --krylov на D6h и facets"
    )
    fft.add_argument(
        "--pfft-bricks", dest="pfft", action="store_const", const="bricks",
        help="двухуровневая FFT с блоками поверхности 4×4×4 для --krylov",
    )
    gpu.add_argument(
        "--pfft-d6h", choices=("off", "mesh", "near", "lists"),
        help="только для --method facets с --pfft или --pfft-bricks, призмы и --ref 0 по умолчанию lists "
        "(общие веса и списки), near только веса, mesh контроль без сжатия, off исходная сетка",
    )
    gpu.add_argument("--gmres-restart", type=int,
                     help="шагов до перезапуска, D6h с pFFT и секторами при ka ≥ 60 берёт 28 или 40, "
                          "остальные D6h 64, facets 96")
    gpu.add_argument("--gmres-limit", type=int, help="предел итераций GMRES, по умолчанию 1536")
    gpu.add_argument(
        "--gmres-window-mib",
        type=int,
        help="окно для передачи ближних поправок из ОЗУ при нехватке видеопамяти, МиБ",
    )
    gpu.add_argument(
        "--gmres-rtol", type=positive, help="относительная невязка GMRES, по умолчанию 3e-6"
    )
    tiles = gpu.add_mutually_exclusive_group()
    tiles.add_argument("--gpu-tile", type=int, help="ширина панели правых частей CUDA")
    tiles.add_argument(
        "--gpu-arrays-gib",
        type=positive,
        help="бюджет массивов GPU для --economy, GMRES или T на треугольниках, ГиБ. "
             "В plan и solve разрешает подбор потокового LU для T с --density и CUDA FP32",
    )
    js = p.add_argument_group("Призма D6h")
    js.add_argument("--engine", choices=("gauss", "mstm"), help="алгоритм аналитического усреднения")
    js.add_argument(
        "--panel-fft", action=argparse.BooleanOptionalAction,
        help="БПФ по граням для numeric-average D6h в CUDA FP32, автоматически на густой сетке",
    )
    js.add_argument(
        "--spectral-azimuth",
        action="store_true",
        help="восстановить токи D6h по азимуту с независимой проверкой, включает блочное LU и --panel-fft",
    )
    js.add_argument(
        "--fast-panel",
        action="store_true",
        help="ускоренная БПФ FP32 по граням и усреднение на GPU в FP64 с прямой проверкой",
    )
    js.add_argument("--mmax", type=lambda x: x if x == "all" else int(x), metavar="M|all",
                    help="для T-матрицы D6h, предел |m| по пресету, число или all для всех |m| ≤ L")
    js.add_argument(
        "--axial-reciprocity", action="store_true",
        help="усреднить прямую и взаимную амплитуды для одного осевого падения D6h",
    )
    js.add_argument("--raw", action="store_true", help="пропустить симметризацию T по взаимности")
    js.add_argument("--low-memory", action="store_true", help="раздельная сборка чётностей")
    js.add_argument(
        "--mixed-assembly",
        action="store_true",
        help="смешанная точность CUDA без парной сборки, в том числе для блочного LU",
    )
    js.add_argument(
        "--paired-assembly",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="парная сборка CUDA FP32 на малой сетке D6h. Явный выбор отключает подбор LU",
    )
    modes = js.add_mutually_exclusive_group()
    js.add_argument(
        "--economy", action="store_true",
        help="принудительно делить LU по памяти на CUDA D6h для fixed, tmatrix и analytic-average. "
             "Автоматически при нехватке памяти или L > 440. Явный ключ выбирает fine, "
             "если нет --preset. До 20 ГиБ GPU, временные файлы рядом с результатом",
    )
    modes.add_argument("--block-lu", action="store_true",
                       help="принудительно обычное блочное LU CUDA, автоматически от 49 152 узлов D6h")
    modes.add_argument("--schur-stream", action="store_true", help="потоковое исключение Шура на CUDA")
    js.add_argument("--lu-scratch", type=Path,
                    help="каталог для временных блоков LU на SSD, в автоматическом режиме рядом с результатом")
    js.add_argument(
        "--lu-scratch-gib", type=float,
        help="для fixed с --economy, общий лимит временных данных LU и весов на всех дисках, ГиБ",
    )
    js.add_argument(
        "--lu-overflow", type=Path, action="append",
        help="для fixed с --economy, каталог на дополнительном диске, ключ можно повторять",
    )
    js.add_argument("--lu-cache-gib", type=float, help="лимит кэша LU в ОЗУ, ГиБ. Остальное на SSD "
                    "(--lu-scratch). С --economy сюда входят веса")
    js.add_argument(
        "--lu-vram-gib", type=float,
        help="для --block-lu, --economy или --stream-lu, лимит кэша GPU в ГиБ, "
             "автоматически по свободной памяти, 0 отключает",
    )
    js.add_argument(
        "--lu-gemm", choices=("auto", "standard", "3m"),
        help="для --block-lu или --economy, auto включает 3m для крупных блоков FP32 при --mixed-assembly. "
             "При интерполяции токов 3m применяется только к факторизации",
    )
    js.add_argument(
        "--weight-storage", choices=("auto", "stream", "resident", "grouped"),
        help="хранение весов ближних интегралов на GPU или передача по частям",
    )
    js.add_argument(
        "--pinned-transfer", action="store_true",
        help="окно LU на 32 МиБ в закреплённой ОЗУ и совмещение загрузок с умножениями при наличии места",
    )
    js.add_argument("--batch", type=int, help="пакет углового интеграла или прямого расчёта назад")
    for key, dtype in (("step", positive), ("near", positive), ("margin", int), ("edge", positive)):
        js.add_argument("--" + key, type=dtype)
    if ensemble:
        # Share defaults with solve, keep the ensemble help focused on usable flags.
        omit = {
            "aspect",
            "engine",
            "full_orbit",
            "polar",
            "incident",
            "orientation",
            "roll",
            "euler",
            "azimuth",
            "azimuth_tail",
            "step",
            "near",
            "margin",
            "mmax",
            "raw",
            "batch",
            "low_memory",
            "mixed_assembly",
            "panel_fft",
            "fast_panel",
            "spectral_azimuth",
            "axial_reciprocity",
            "block_lu",
            "economy",
            "schur_stream",
            "lu_scratch",
            "lu_scratch_gib",
            "lu_overflow",
            "lu_cache_gib",
            "lu_vram_gib",
            "lu_gemm",
            "weight_storage",
            "paired_assembly",
            "pinned_transfer",
        }
        for action in p._actions:
            if action.dest in omit:
                action.help = argparse.SUPPRESS


def parser():
    p = argparse.ArgumentParser(
        prog="bem",
        description=__doc__,
        epilog="Пример  ./bem solve --shape greek --ka 1.1 --index 1.6+0.002i --wavelength 1.064",
    )
    p.add_argument("--version", action="version", version=f"BEM-CPP {VERSION}")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("methods", help="формы, методы и виды результатов")
    overview = dict(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Начните с ./bem plan --brief --ka 80. Для расчёта замените plan --brief на solve.\n"
            "У столбика D6h устройство и размещение блоков подбираются автоматически.\n"
            "Явные ключи имеют приоритет. Для прежних настроек добавьте --no-auto-tune.\n\n"
            "Среднее через T-матрицу   --ka 80 --cavity-mu 0.8\n"
            "Сохранить все моды       --ka 200 --preset standard --L 341 --mmax all --save-t\n"
            "Только одна ориентация   --ka 80 --task fixed --incident 60 15\n"
            "Ограничить память        --ka 200 --device cuda --economy --gpu-arrays-gib 12"
        ),
    )
    common(sub.add_parser("solve", help="рассеяние, T-матрица или среднее по ориентациям",
                          usage="bem solve (--ka KA | --radius-um R) [параметры] [-o КАТАЛОГ]", **overview))
    plan = sub.add_parser("plan", help="размер системы и память, --brief для краткого вывода",
                          usage="bem plan [--brief] (--ka KA | --radius-um R) [параметры]", **overview)
    common(plan)
    plan.add_argument("--brief", action="store_true",
                      help="показать выбор метода, проверку памяти и действующие флаги вместо JSON")
    common(
        sub.add_parser("ensemble", help="равновесовое среднее по формам и ориентациям"), ensemble=True
    )
    direct_orientations.add_arguments(
        sub.add_parser("orientations", help="усреднение D6h на вложенных сетках с контролем допуска")
    )
    mesh = sub.add_parser("mesh", help="проверить геометрию, ориентацию и размер")
    mesh.add_argument("shape")
    mesh.add_argument("--ka", type=positive, default=1.0)
    mesh.add_argument("--aspect", type=positive)
    mesh.add_argument(
        "--cavity-mu", type=float, default=0.0, help="глубина каждой полости в долях полувысоты"
    )
    mesh.add_argument("--ref", type=int, default=0)
    mesh.add_argument("--strict-mesh", action="store_true")
    mesh.add_argument("--write-obj", type=Path, help="записать нормализованную границу в единицах 1/k₀")
    avg = sub.add_parser(
        "average", help="повторить усреднение по T или вычислить среднее на новых углах"
    )
    avg.add_argument("source", type=Path)
    avg.add_argument(
        "--reuse-mean",
        action="store_true",
        help="взять готовое аналитическое среднее без чтения T (на CPU)",
    )
    angle_args(avg)
    equipment(avg)
    orient = sub.add_parser("project", help="получить амплитуды для новой ориентации из сохранённой T")
    orient.add_argument("source", type=Path)
    group = orient.add_mutually_exclusive_group()
    group.add_argument("--incident", type=float, nargs=2, metavar=("BETA", "PHI"))
    group.add_argument("--orientation", type=float, nargs=3, metavar=("A", "B", "G"))
    group.add_argument("--incident-file", type=Path, help="строки β φ ψ [вес], углы в градусах")
    orient.add_argument(
        "--keep-members", action="store_true", help="сохранить результат каждого падения"
    )
    orient.add_argument(
        "--direct-angles", action="store_true", help="вычислить все углы без интерполяции"
    )
    orient.add_argument("--roll", type=float)
    orient.add_argument("-o", "--out", type=Path, required=True)
    orient.add_argument("-j", "--threads", type=int, default=2)
    angle_args(orient)
    comp = sub.add_parser("compare", help="сравнить два результата по всем 16 элементам")
    comp.add_argument("calculation", type=Path)
    comp.add_argument("reference", type=Path)
    comparison = comp.add_mutually_exclusive_group()
    comparison.add_argument(
        "--match-angles",
        action="store_true",
        help="выбрать все углы первого расчёта из второго без интерполяции",
    )
    comparison.add_argument(
        "--per-shape",
        action="store_true",
        help="для ensemble --keep-members взять модуль разности до усреднения по формам",
    )
    series = sub.add_parser("series", help="свести результаты из подкаталогов в CSV")
    series.add_argument("root", type=Path)
    return p


def column_aspect(a):
    if a.aspect is not None and a.shape not in COLUMNS:
        raise ValueError("--aspect относится к призмам, геометрия файла задаётся его координатами")
    return a.aspect or (10.0 / 7.0 if a.shape == "prism" else ASPECT)


def validate(a):
    a.plan = a.plan or a.action == "plan"
    a.ka = a.ka or 2 * np.pi * a.radius_um / a.wavelength
    a.aspect = column_aspect(a)
    if a.loss is not None:
        if a.index.imag or not (np.isfinite(a.loss) and a.loss >= 0):
            raise ValueError("задайте поглощение либо в --index, либо через --loss ≥ 0")
        a.index = complex(a.index.real, a.loss)
    a.loss = a.index.imag
    a.index = a.index.real
    a.bits = 64 if a.fp64 else 32
    a.theta = angles(a)
    if a.action == "ensemble" and a.rqmc is not None:
        if a.so3_threads:
            raise ValueError("--so3-threads применяется только для ансамбля через T")
        a.task = "numeric-average"
    a.harmonic = a.task in ("tmatrix", "analytic-average")
    a.generic = a.method == "facets" or a.shape not in COLUMNS or a.loss > 0.0
    tuning.hardware(a)
    if a.threads is None:
        n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        threshold = 20 if a.device == "cpu" else 60 if a.harmonic else 80
        wide = a.auto_tune and not a.generic and a.ka >= threshold
        a.threads = min(16 if wide else 8, n)
    a.native_gmres = column_krylov.options(a)
    a.tune_reason = ""
    a.tune_d6h = tuning.eligible(a)
    a.forced_block = a.block_lu
    if a.tune_d6h and (a.lu_scratch is not None or a.lu_cache_gib is not None
                       or (a.task == "fixed" and a.check is not None)):
        a.block_lu = True
    a.auto_panel = a.tune_d6h and a.task == "numeric-average" and a.panel_fft is None
    if a.panel_fft is False and (a.spectral_azimuth or a.fast_panel):
        raise ValueError("--no-panel-fft несовместим с --fast-panel и --spectral-azimuth")
    a.panel_fft = bool(a.panel_fft)
    a.preset = a.preset or ("fine" if a.economy else "fast")
    if a.lu_overflow and not a.economy:
        raise ValueError("--lu-overflow требует --economy")
    if a.lu_scratch_gib is not None and not a.economy:
        raise ValueError("--lu-scratch-gib требует --economy")
    if a.economy:
        if (a.action == "ensemble" or (a.task != "fixed" and not a.harmonic) or a.generic or a.device != "cuda"
                or a.fp64 or a.paired_assembly or a.schur_stream or a.gpu_weights is False):
            raise ValueError("--economy требует fixed, tmatrix или analytic-average, D6h и CUDA FP32")
        a.block_lu = a.low_memory = a.pinned_transfer = True
        a.gpu_weights = a.mixed_assembly = True
        if a.gpu_arrays_gib is None:
            a.gpu_arrays_gib = min(20., tuning.gpu_budget(a))
            if a.gpu_arrays_gib <= 0:
                raise MemoryError("Недостаточно свободной видеопамяти для CUDA")
        if a.harmonic:
            if a.lu_overflow or a.lu_scratch_gib is not None:
                raise ValueError("--lu-overflow и --lu-scratch-gib доступны для --task fixed")
            if a.engine == "mstm" or a.weight_storage not in (None, "stream"):
                raise ValueError("Для T-матрицы с --economy нужны потоковые веса и усреднение Гаусса")
            a.weight_storage = "stream"
        if a.check is None:
            a.check = 32
    if not 0 <= a.cavity_mu < 1:
        raise ValueError("--cavity-mu требует 0 ≤ μ < 1")
    if a.cavity_mu and a.shape not in COLUMNS:
        raise ValueError("--cavity-mu требует sciice-column или prism")
    if a.axial_reciprocity and (
        a.action == "ensemble" or a.task != "fixed" or a.generic or a.incident_file or a.keep_members
    ):
        raise ValueError("--axial-reciprocity требует одно осевое падение D6h и задачу fixed")
    if a.spectral_azimuth:
        a.block_lu = a.pinned_transfer = True
    if a.stream_lu and a.lu_gemm is not None:
        raise ValueError("--lu-gemm требует блочного решателя D6h")
    prism.lu_options(a.block_lu or a.stream_lu, a.bits, a.lu_vram_gib, a.lu_gemm)
    if a.fast_panel or a.spectral_azimuth:
        a.panel_fft = True
    if a.panel_fft and (a.task != "numeric-average" or a.device != "cuda" or a.fp64 or a.generic):
        raise ValueError("--panel-fft требует numeric-average, D6h и CUDA FP32")
    if a.generic and a.method == "d6h":
        raise ValueError("D6h требует правильной призмы и вещественного показателя")
    if a.order is not None and (a.order < (1 if a.generic else 3) or not a.harmonic):
        raise ValueError("--L задаёт порядок только для T-матрицы, от 3 для D6h и от 1 для общей формы")
    if a.save_t and not a.harmonic:
        raise ValueError("--save-t требует analytic-average или tmatrix")
    if a.task in ("tmatrix", "backscatter") and a.theta is not THETA:
        raise ValueError("список углов не применяется для этой задачи")
    if a.task != "fixed" and any(
        v is not None for v in (a.incident, a.roll, a.orientation, a.incident_file)
    ):
        raise ValueError("параметры падения требуют --task fixed")
    if a.roll is not None and (a.orientation is not None or a.incident_file is not None):
        raise ValueError("поворот уже задан в --orientation или --incident-file")
    if a.action != "ensemble" and a.keep_members and a.incident_file is None:
        raise ValueError("--keep-members применим вместе с --incident-file")
    if a.task != "numeric-average" and (a.euler is not None or a.direct_angles):
        raise ValueError("--euler задаёт сетку для numeric-average")
    if a.rqmc is not None:
        from .orientation import settings

        if not a.generic or a.task != "numeric-average" or a.euler is not None:
            raise ValueError("--rqmc требует --method facets и --task numeric-average без --euler")
        settings(a.rqmc, a.seed or 0)
    elif a.seed is not None:
        raise ValueError("--seed применяется с --rqmc")
    if a.full_orbit and (a.generic or a.task != "numeric-average"):
        raise ValueError("--full-orbit относится к numeric-average для призмы D6h")
    if a.task != "backscatter" and any(v is not None for v in (a.polar, a.azimuth, a.azimuth_tail)):
        raise ValueError("параметры --polar и --azimuth применимы только для backscatter")
    if a.task != "analytic-average" and a.engine is not None:
        raise ValueError("--engine задаёт способ аналитического усреднения")
    if a.generic and a.task == "backscatter":
        raise ValueError(
            "используйте --task analytic-average --angles 180 или --task numeric-average --angles 180"
        )
    if a.generic and any(
        v is not None and v is not False
        for v in (
            a.step,
            a.near,
            a.margin,
            a.mmax,
            a.raw,
            a.batch,
            a.engine,
            a.low_memory,
            a.mixed_assembly,
            a.paired_assembly,
            a.block_lu,
            a.schur_stream,
            a.lu_scratch,
            a.lu_cache_gib,
            a.weight_storage,
            a.pinned_transfer,
        )
    ):
        raise ValueError("для общей формы выберите --density или --degree и --quad, --reach")
    if (
        not a.generic
        and any(
            v is not None
            for v in (
                a.degree,
                a.density,
                a.ref,
                a.reach,
                a.padding,
                a.quad,
                a.scratch,
                a.max_patch_edge,
            )
        )
        or (not a.generic and a.strict_mesh)
    ):
        raise ValueError("для расчёта призмы на треугольниках добавьте --method facets")
    if a.gmres_ray_pairs and (not a.gmres_schur or a.rqmc is None):
        raise ValueError("--gmres-ray-pairs требует --rqmc и --gmres-schur")
    if a.gmres_join_angle is not None and not a.gmres_schur:
        raise ValueError("--gmres-join-angle требует --gmres-schur")
    if a.gmres_schur and (a.mlfma != "tuned" or not a.gmres_block):
        raise ValueError("--gmres-schur требует --mlfma-tuned и явный --gmres-block")
    if a.mlfma and not a.krylov:
        raise ValueError("--mlfma, --mlfma-compact и --mlfma-tuned требуют --krylov")
    if a.mlfma_leaf is not None and (a.mlfma not in ("compact", "tuned") or not 8 <= a.mlfma_leaf <= 32):
        raise ValueError("--mlfma-leaf требует --mlfma-compact или --mlfma-tuned и целое число от 8 до 32")
    if a.pfft_d6h == "off":
        if not a.pfft:
            raise ValueError("--pfft-d6h off требует --pfft или --pfft-bricks")
        a.pfft_d6h = None
    elif (a.auto_tune and a.pfft and a.pfft_d6h is None and a.method == "facets"
          and a.shape in COLUMNS and not a.ref and not (a.gmres_block or a.gmres_coarse)
          and a.gmres_panels in (None, "warp")):
        a.pfft_d6h = "lists"
        a.tune_reason = "призма с --ref 0, общие ближние веса и списки D6h"
    if a.pfft_d6h and (
        not a.pfft or a.method != "facets" or a.shape not in COLUMNS or a.ref
    ):
        raise ValueError(
            "--pfft-d6h требует --method facets, --pfft или --pfft-bricks, "
            "prism или sciice-column и --ref 0"
        )
    if a.pfft and not a.krylov:
        raise ValueError("--pfft требует --krylov")
    if not a.pfft and any(v is not None for v in (
            a.pfft_backend, a.pfft_batch, a.pfft_step, a.pfft_width, a.pfft_radius)):
        raise ValueError("параметры --pfft-* требуют --pfft или --pfft-bricks")
    if a.krylov and not a.native_gmres and (
        not a.generic or (a.task != "fixed" and not a.rqmc) or a.device != "cuda" or a.fp64
    ):
        raise ValueError(
            "--krylov требует --method facets, CUDA FP32 и fixed или numeric-average с --rqmc"
        )
    if not a.krylov and any(
        v is not None for v in (a.gmres_restart, a.gmres_limit, a.gmres_rtol, a.gmres_window_mib,
                                a.gmres_recycle, a.gmres_check_period, a.gmres_block,
                                a.gmres_coarse, a.gmres_quadrature, a.gmres_refine, a.gmres_panels)
    ):
        raise ValueError("параметры --gmres-* применяются только с --krylov")
    if a.stream_bits is not None and not a.stream_lu:
        raise ValueError("--stream-bits требует --stream-lu")
    if a.stream_lu and (not a.generic or not a.harmonic or a.device != "cuda" or a.fp64):
        raise ValueError("--stream-lu требует --method facets, CUDA FP32 и расчёт через T-матрицу")
    if a.tensor_lu and (not a.generic or not a.harmonic or a.device != "cuda" or a.fp64):
        raise ValueError("--tensor-lu требует --method facets, CUDA FP32 и расчёт через T-матрицу")
    if a.gpu_arrays_gib is not None and not (a.generic or a.economy or a.native_gmres):
        raise ValueError("--gpu-arrays-gib требует --method facets, --economy или --krylov")
    if a.device != "cuda" and (
        a.paired_assembly
        or a.mixed_assembly
        or a.gpu_weights
        or a.gpu_tile is not None
        or a.gpu_arrays_gib is not None
        or a.block_lu
        or a.schur_stream
        or a.lu_scratch
        or a.lu_cache_gib is not None
        or a.weight_storage
        or a.pinned_transfer
    ):
        raise ValueError("параметры CUDA требуют --device cuda")
    direct_blocks = a.block_lu and not a.generic and a.task in ("fixed", "numeric-average")
    if not a.harmonic and (
        (a.mixed_assembly and not direct_blocks)
        or a.gpu_tile is not None
        or (a.gpu_arrays_gib is not None and not (a.krylov or a.economy))
        or (a.block_lu and not direct_blocks)
        or a.schur_stream
        or (a.lu_scratch and not direct_blocks)
        or (a.lu_cache_gib is not None and not direct_blocks)
        or a.weight_storage
        or (a.pinned_transfer and not direct_blocks)
        or a.mmax is not None
        or a.raw
        or (a.check is not None and not a.native_gmres and not a.generic and not (direct_blocks and a.task == "fixed"))
    ):
        raise ValueError("параметры сборки T несовместимы с прямой плоской волной")
    if a.task not in ("analytic-average", "backscatter") and a.batch is not None:
        raise ValueError("--batch относится к усреднению через T или к backscatter")
    if a.mmax == "all":
        a.mmax = a.order or prism.parameters(a.ka, a.aspect, a.index, a.preset, a.cavity_mu)["lmax"]
    if a.mmax is not None and a.mmax < 1:
        raise ValueError("--mmax должен быть положительным")
    if a.task == "backscatter" and (a.fp64 or a.low_memory or a.index == 1):
        raise ValueError("для backscatter нужны ненулевой контраст и FP32")
    a.beam = (
        direct.body_angles(a.orientation)
        if a.orientation
        else (*(a.incident or [0.0, 0.0]), a.roll or 0.0)
    )
    if a.incident_file is not None:
        a.beam = np.loadtxt(a.incident_file, ndmin=2)
    if a.paired_assembly is None:
        a.paired_assembly = (
            a.device == "cuda"
            and not a.mixed_assembly
            and not a.native_gmres
            and not a.generic
            and not a.fp64
            and not a.block_lu
            and not a.schur_stream
            and 0.8 <= a.index <= 2.0
            and abs(a.index - 1.0) >= 0.02
        )
    if a.paired_assembly and a.mixed_assembly:
        raise ValueError("--paired-assembly и --mixed-assembly задают разные режимы сборки")
    if (a.paired_assembly or a.mixed_assembly) and (
        a.fp64 or not (0.8 <= a.index <= 2.0 and abs(a.index - 1.0) >= 0.02)
    ):
        raise ValueError("смешанная сборка требует FP32, 0.8 ≤ n ≤ 2 и |n−1| ≥ 0.02")
    if a.gpu_weights is None and not a.generic:
        a.gpu_weights = (
            a.device == "cuda"
            and not a.fp64
            and (25 if a.auto_tune else 40) <= a.ka <= 160
            and 0.8 <= a.aspect <= 3
            and a.index <= 1.7
            and a.step is None
            and a.edge is None
        )
    if a.out is None:
        a.out = Path("runs") / f"{Path(a.shape).stem}_ka{a.ka:g}_{a.task}"
    if (a.economy or (a.tune_d6h and a.lu_cache_gib is not None)) and a.lu_scratch is None:
        a.lu_scratch = tuning.scratch(a)
    if a.auto_panel:
        width = prism.column_width(a.ka, a.aspect, a.cavity_mu)
        outer = width * np.hypot(1 / np.sqrt(3), 0.5 * a.aspect)
        nphi, nbeta, nroll = default_euler(a, outer)
        detectors = nroll * len(direct_angles(a, outer))
        a.panel_fft = nphi * nbeta * nroll > 1 and 8192 <= detectors <= 1_000_000
    if a.action == "ensemble" and a.resume:
        a.keep_members = True
    elif not a.plan:
        empty(a.out)


def empty(out):
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"выберите новый или пустой каталог, {out} уже занят")


def default_euler(a, outer):
    if a.euler is not None or a.task != "numeric-average" or a.rqmc is not None:
        return a.euler
    ell = math.ceil(outer + 2 * outer ** (1 / 3) + 1)
    rolls = 2 * ell + 4
    if np.all((a.theta == 0.0) | (a.theta == 180.0)):
        # At either pole the detector direction is independent of roll.
        # Jones is bilinear in two rotating bases, so Mueller only contains
        # harmonics 0, ±2, ±4. Three equally spaced rolls cancel both pairs.
        # Keep the D6h roll grid even to allow reflection of the incident ray.
        rolls = 3 if a.generic else 6
    return (4 * ell // (1 if a.generic else 6) + 1, 2 * ell + 1, rolls)


def direct_angles(a, outer):
    """Opposite rolls make the Mueller sum even in theta. Its high Fourier
    coefficients are bounded by Bessel tails with argument at most 2*outer.
    Explicit --direct-angles is an independent full-grid check.
    """
    if a.task != "numeric-average" or a.direct_angles or (a.rqmc or default_euler(a, outer))[2] % 2:
        return a.theta
    extent = 2 * outer
    n = math.ceil(extent + 8 * extent ** (1 / 3) + 10)
    return np.linspace(0.0, 180.0, n + 1) if n + 1 < len(a.theta) else a.theta


def restore_angles(a, result):
    if a.task != "numeric-average":
        return
    result.report.update(
        radiation_samples=len(result.theta),
        theta_count=len(a.theta),
        interpolated=len(result.theta) != len(a.theta),
    )
    if result.matrix is None or len(result.theta) == len(a.theta):
        return
    from .quadrature import interpolate

    def restore(matrix):
        values = matrix.reshape(len(result.theta), 16).T
        table = np.concatenate(
            [interpolate(values, a.theta[i : i + 1024]) for i in range(0, len(a.theta), 1024)]
        )
        return table.reshape(len(a.theta), 4, 4)

    if result.orientation is None:
        result.matrix = restore(result.matrix)
        result.theta = a.theta
    else:
        from . import orientation

        # Interpolating a standard deviation would lose angular covariances.
        x = result.orientation["replica_means_um2_per_sr"]
        restored = orientation.interpolate_replicas(x, a.theta)
        result.theta = a.theta
        orientation.attach(result, restored)
    result.report.pop("m11_back", None)
    result.report.pop("ldr", None)
    if np.min(result.matrix[:, 0, 0]) < 0.0:
        raise ArithmeticError("ошибка угловой интерполяции, используйте --direct-angles")


def general_inputs(a):
    ref = (1 if a.shape == "sphere" else 0) if a.ref is None else a.ref
    m = load_mesh(a.shape, a.ka, aspect=a.aspect, ref=ref, strict=a.strict_mesh, cavity_mu=a.cavity_mu)
    if a.pfft_d6h:
        m.report["aspect"] = a.aspect
    removed = len(m.report["removed_triangles"])
    changed = m.report["reoriented_triangles"]
    if removed or changed:
        print(
            f"Сетка {m.report['name']}  удалено нулевых граней {removed}, развёрнуто {changed}",
            file=sys.stderr,
        )
    density = a.density
    ri = abs(complex(a.index, a.loss))
    sparse = len(m.triangles) < 50 and m.report["max_edge_k"] < 10.0
    padding = 1.0
    if (
        a.degree is None
        and density is None
        and (
            sparse
            or m.report["max_edge_k"] * max(1.0, ri) > 3.5
            or a.padding is not None
            or a.edge is not None
        )
    ):
        density = dict(fast=0.68, standard=0.78, fine=0.90)[a.preset] * max(1.0, ri) / 1.465
        if sparse:
            density *= 1.6
            padding = dict(fast=2.0, standard=3.0, fine=4.0)[a.preset]
    if density is None and (a.padding is not None or a.edge is not None):
        raise ValueError("--padding и --edge задают сетку с переменным порядком, уберите --degree")
    if density is not None:
        q, reach = dict(fast=(5, 3.2), standard=(6, 3.7), fine=(8, 4.7))[a.preset]
    else:
        q, reach = dict(fast=(8, 1.1), standard=(10, 1.35), fine=(14, 1.6))[a.preset]
    check = 16 if a.check is None else -1 if a.check == 2**31 - 1 else a.check
    return m, dict(
        index=a.index,
        loss=a.loss,
        wavelength=a.wavelength,
        degree=2 if a.degree is None else a.degree,
        order=a.order,
        density=density,
        padding=padding if a.padding is None else a.padding,
        edge=a.edge or 6.0,
        quad=q if a.quad is None else a.quad,
        reach=a.reach or reach,
        bits=a.bits,
        check=check,
        gpu_weights=a.gpu_weights,
        gpu_tile=a.gpu_tile,
        gpu_arrays_gib=a.gpu_arrays_gib,
        **({"tensor_lu": True} if a.tensor_lu else {}),
        **({"stream_lu": True} if a.stream_lu else {}),
        **({"lu_vram_gib": a.lu_vram_gib} if a.stream_lu and a.lu_vram_gib is not None else {}),
        **({"stream_bits": a.stream_bits} if a.stream_bits is not None else {}),
        **({"mlfma": a.mlfma} if a.mlfma else {}),
        **({"gmres_schur": True} if a.gmres_schur else {}),
        **({"gmres_ray_pairs": True} if a.gmres_ray_pairs else {}),
        **({"gmres_join_angle": a.gmres_join_angle} if a.gmres_join_angle is not None else {}),
        **({"mlfma_leaf": a.mlfma_leaf} if a.mlfma_leaf is not None else {}),
        **({"pfft": a.pfft} if a.pfft else {}),
        **({"pfft_d6h": a.pfft_d6h} if a.pfft_d6h else {}),
        **({"krylov": True} if a.krylov else {}),
        **({"max_patch_edge": a.max_patch_edge} if a.max_patch_edge is not None else {}),
        **{
            v: getattr(a, v)
            for v in ("gmres_restart", "gmres_limit", "gmres_rtol", "gmres_window_mib",
                      "gmres_recycle", "gmres_check_period", "gmres_block", "gmres_coarse",
                      "gmres_quadrature", "gmres_panels", "gmres_refine", "pfft_batch", "pfft_backend",
                      "pfft_step", "pfft_width", "pfft_radius")
            if getattr(a, v) is not None
        },
        theta=direct_angles(a, m.report["radius_k"]),
        incident=a.beam,
        euler=default_euler(a, m.report["radius_k"]),
        **({"rqmc": a.rqmc, "seed": a.seed or 0, "output_count": len(a.theta)} if a.rqmc else {}),
    )


def build_general(a):
    binary = facets.solver_binary(a.device, a.pfft, a.mlfma)
    prism.build_if_needed(binary, "mstm" if a.task == "analytic-average" else "none")


def general(a):
    m, kw = general_inputs(a)
    if (a.krylov and a.auto_tune and a.gmres_block is None and not a.pfft_d6h
            and m.report["ka"] >= 20):
        kw["gmres_block"] = "auto"
    if (a.auto_tune and a.harmonic and a.device == "cuda" and a.bits == 32
            and not a.stream_lu and kw["density"] is not None and a.gpu_arrays_gib is not None):
        kw["auto_stream"] = True
    keep = a.task == "tmatrix" or a.save_t
    if not a.plan:
        build_general(a)
    result = facets.solve(
        m,
        **kw,
        task=a.task,
        threads=a.threads,
        device=a.device,
        members=a.out / "members" if a.keep_members else None,
        save_t=a.out / "tmatrix.bin" if keep else None,
        scratch=a.scratch,
        memory_gib=a.memory_gib,
        plan=a.plan,
    )
    if a.plan:
        result.report["keep_t"] = keep
    if result.report.get("auto_stream_reason"):
        a.stream_lu = True
        a.stream_bits = result.report["stream_bits"]
        a.tune_reason = ("потоковый LU, превышен предел строк одной тензорной факторизации"
                         if result.report["auto_stream_reason"] == "tensor_rows"
                         else "потоковый LU, матрица оператора превышает бюджет GPU")
    if kw.get("gmres_block") == "auto":
        a.gmres_block = result.report["gmres_block"]
    return result


def ensemble_average(a):
    from contextlib import closing
    from itertools import chain
    from . import ensemble, orientation

    start = time.monotonic()
    cases = []
    for i, shape in enumerate(a.shapes):
        particle = argparse.Namespace(**vars(a))
        particle.shape = shape
        if a.rqmc:
            particle.seed = orientation.member_seed(a.seed or 0, i)
        particle.aspect = 10.0 / 7.0 if shape == "prism" else ASPECT
        m, kw = general_inputs(particle)
        cases.append((i, m, kw))
    control = dict(
        device=a.device, threads=a.threads, angular_threads=a.so3_threads, memory_gib=a.memory_gib
    )
    r = dict(
        task=a.task,
        method="ensemble",
        device=a.device,
        members=len(cases),
        wavelength_um=a.wavelength,
        averaging="equal weights",
        shapes=a.shapes,
        angular_threads=a.so3_threads,
    )
    if a.rqmc:
        reps, directions, turns = a.rqmc
        r.update(
            rqmc=list(a.rqmc),
            seed=a.seed or 0,
            member_seeds=[kw["seed"] for _, _, kw in cases],
            rays_per_member=reps * directions,
            rolls=turns,
            orientations_per_member=reps * directions * turns,
            orientations=len(cases) * reps * directions * turns,
            theta_count=len(a.theta),
            keep_t=False,
        )
    if a.plan:
        r.update(resources=ensemble.plan(cases, **control))
        return facets.Result(r, a.theta)
    build_general(a)
    if a.keep_members:
        from .ensemble_checkpoint import Checkpoint

        checkpoint = Checkpoint(a, cases, VERSION)
        done = checkpoint.done
        previous = checkpoint.completed()
        r.update(reused_members=done, calculated_members=len(cases) - done)
    else:
        done, previous = 0, ()
    rows = []
    shape = (len(a.theta), 4, 4)
    total = np.zeros((reps, *shape) if a.rqmc else shape)
    with closing(ensemble.iter_results(cases[done:], **control, scratch=a.scratch)) as results:
        for i, result in chain(previous, results):
            rec = result.report
            rec.update(shape=a.shapes[i], version=VERSION)
            if a.rqmc:
                # Different enclosing spheres may give different radiation
                # grids. Interpolate each replicate before shape averaging.
                if i >= done:
                    restore_angles(a, result)
                if not np.array_equal(a.theta, result.theta) or rec["seed"] != r["member_seeds"][i]:
                    raise ValueError("изменились углы или параметры ориентаций частицы")
                samples = result.orientation["replica_means_um2_per_sr"]
                if samples.shape != total.shape or not np.array_equal(
                    samples.mean(axis=0), result.matrix
                ):
                    raise ValueError("повторы не воспроизводят среднее для частицы")
                total += samples
            else:
                total += result.matrix
            if a.keep_members and i >= done:
                checkpoint.commit(i, result)
            row = {
                k: rec[k]
                for k in (
                    "shape",
                    "points",
                    "order",
                    "wall_s",
                    "residual_max",
                    "gpu_weights",
                    "gpu_tile",
                    "tensor_lu",
                    "lu_fallback",
                    "stream_rows",
                    "stream_bits",
                    "stream_blocks",
                    "seed",
                    "radiation_samples",
                    "interpolated",
                    "gmres_iterations",
                    "gmres_residual",
                    "gmres_host_bytes",
                    "mlfma_mode",
                    "mlfma_leaf",
                    "mlfma_first_gap",
                    "mlfma_early_checks",
                    "mlfma_audit_rejected",
                    "mlfma_timing_rejected",
                    "mlfma_timed_audit",
                    "mlfma_probe_pairs",
                    "mlfma_probe_s",
                    "direct_probe_s",
                    "factor_s",
                    "triangular_s",
                    "csca",
                    "cext",
                )
                if k in rec
            }
            row["sha256"] = rec["mesh"].get("sha256")
            rows.append(row)
            timing = "проверено" if i < done else f"{row['wall_s']:.3f} с"
            print(f"{i + 1}/{len(cases)}  {row['shape']}  {timing}", file=sys.stderr)
    r.update(particles=rows, wall_s=time.monotonic() - start)
    if any("residual_max" in row for row in rows):
        r["residual_max"] = max(row.get("residual_max", 0) for row in rows)
    total /= len(rows)
    if a.rqmc:
        # A replicate includes the same fixed population of shapes. Do
        # not treat individual members or rolls as independent repeats.
        mean, error, detail = orientation.estimate(total, a.theta)
        r.update(
            orientation_error=error,
            interpolated=any(row["interpolated"] for row in rows),
            wall_s=time.monotonic() - start,
        )
        return facets.Result(r, a.theta, mean, orientation=detail)
    r.update(
        csca=float(np.mean([row["csca"] for row in rows])),
        cext=float(np.mean([row["cext"] for row in rows])),
    )
    return facets.Result(r, a.theta, total)


def harmonic_options(a):
    engine = "none" if a.task == "tmatrix" else a.engine or ("mstm" if a.fp64 else "gauss")
    argv = [
        "--ka",
        a.ka,
        "--index",
        a.index,
        "--aspect",
        a.aspect,
        "--wavelength",
        a.wavelength,
        "--threads",
        a.threads,
        "--out",
        a.out,
        "--device",
        a.device,
        "--preset",
        a.preset,
        "--engine",
        engine,
    ]
    for key in (
        "fp64",
        "low_memory",
        "raw",
        "mixed_assembly",
        "paired_assembly",
        "gpu_weights",
        "block_lu",
        "schur_stream",
        "pinned_transfer",
    ):
        if getattr(a, key):
            argv.append("--" + key.replace("_", "-"))
    if not a.save_t and a.task != "tmatrix":
        argv.append("--discard-t")
    for key in (
        "cavity_mu",
        "mmax",
        "batch",
        "gpu_tile",
        "lu_scratch",
        "lu_cache_gib",
        "lu_vram_gib",
        "lu_gemm",
        "weight_storage",
        "memory_gib",
        "step",
        "edge",
        "near",
        "margin",
    ):
        val = getattr(a, key)
        if val is not None:
            argv.extend(["--" + key.replace("_", "-"), val])
    if a.order is not None:
        argv.extend(["--lmax", a.order])
    if a.economy:
        argv.extend(["--economy-gpu-gib", a.gpu_arrays_gib])
    if a.check is not None:
        argv.extend(["--residual-sites", a.check])
    opts = prism.parse_args(list(map(str, argv)))
    opts.theta = a.theta
    opts.allow_replay = a.auto_tune
    return opts


def sector(a):
    opts = harmonic_options(a)
    if a.plan:
        opts.plan = True
        cmd, _, plan = prism.make_plan(opts)
        plan.update(
            method="d6h",
            task=a.task,
            keep_t=not opts.discard_t,
            device=a.device,
            bits=a.bits,
            native_command=cmd + ["--out", str(a.out)],
            gpu_solve_gib=plan["gpu_solver_bytes_min"] / facets.GIB,
            lu_preferred_gpu_gib=plan.get("lu_preferred_gpu_bytes", 0) / facets.GIB,
            gpu_angular_min_gib=plan.get("gpu_angular_bytes_min", 0) / facets.GIB,
            angular_before_batch_reduction_gib=plan["angular_bytes"] / facets.GIB,
            output_arrays_gib=plan["file_bytes"] / facets.GIB,
            t_disk_gib=plan["t_payload_bytes"] / facets.GIB if "--skip-t-files" not in cmd else 0.0,
            disk=prism.disk_plan(a.out, opts.lu_scratch, plan),
            scratch_gib=(plan["block_scratch_bytes"] + plan.get("lu_weight_scratch_bytes", 0)) / facets.GIB,
            shared_peak_gib=plan.get("lu_shared_peak_bytes", plan["file_bytes"] + plan["block_scratch_bytes"]) / facets.GIB,
        )
        return facets.Result(plan, a.theta)
    prism.run(opts)
    meta = read(a.out / "surface.json")
    r = read(a.out / "summary.json")
    r.update(
        task=a.task,
        method="d6h",
        device=a.device,
        order=meta["order"],
        max_m=meta["max_m"],
        residual_mode="phase_coded" if a.check else "off",
        points=meta["points"],
        # MSTM reads sector files even for an average-only run. The native
        # report describes their creation, prism.run owns their retention.
        t_blocks_written=bool(meta["keep_t"]),
        bits=a.bits,
        threads=a.threads,
        reciprocity=meta["raw_reciprocity"],
        ldr=r["ldr_180"],
        grid={k: meta[k] for k in ("step", "near", "margin", "edge") if k in meta},
        paired_assembly=bool(meta.get("paired_assembly")),
        gpu_weights=bool(meta.get("gpu_weights")),
        gpu_array_bytes=meta.get("gpu_array_bytes"),
    )
    if a.block_lu:
        r.update(prism.lu_report(meta))
    for k in ("near_s", "assembly_s", "waves_s", "solve_s", "projection_s", "pack_s", "angular_s"):
        r[k] = meta[k]
    matrix = None
    if a.task != "tmatrix":
        with np.load(a.out / "mueller.npz") as file:
            matrix = file["matrix"]
    return facets.Result(r, a.theta, matrix)


def incident(a):
    grid = {k: getattr(a, k) for k in ("step", "edge", "near", "margin") if getattr(a, k) is not None}
    width = prism.column_width(a.ka, a.aspect, a.cavity_mu)
    outer = width * np.hypot(1 / np.sqrt(3), 0.5 * a.aspect)
    return direct.column(
        a.ka,
        cavity_mu=a.cavity_mu,
        aspect=a.aspect,
        index=a.index,
        wavelength=a.wavelength,
        threads=a.threads,
        device=a.device,
        bits=a.bits,
        theta=direct_angles(a, outer),
        incident=a.beam,
        euler=default_euler(a, outer),
        members=a.out / "members" if a.keep_members else None,
        preset=a.preset,
        settings=grid,
        paired=a.paired_assembly,
        block_lu=a.block_lu,
        panel_fft=a.panel_fft,
        fast_panel=a.fast_panel,
        spectral_azimuth=a.spectral_azimuth,
        axial_reciprocity=a.axial_reciprocity,
        mixed_assembly=a.mixed_assembly,
        pinned_transfer=a.pinned_transfer,
        scratch=a.lu_scratch,
        lu_cache_gib=a.lu_cache_gib,
        lu_vram_gib=a.lu_vram_gib,
        lu_gemm=a.lu_gemm,
        economy_gpu_gib=a.gpu_arrays_gib if a.economy else None,
        overflow=a.lu_overflow,
        scratch_gib=a.lu_scratch_gib,
        checks=a.check,
        native_gmres=a.native_gmres,
        gpu_weights=a.gpu_weights,
        fold=not a.full_orbit,
        low_memory=a.low_memory,
        memory_gib=a.memory_gib,
        plan=a.plan,
    )


def backward(a):
    grid = prism.parameters(a.ka, a.aspect, a.index, a.preset, a.cavity_mu)
    for k in ("step", "edge", "near", "margin"):
        if getattr(a, k) is not None:
            grid[k] = getattr(a, k)
    nz = a.polar if a.polar is not None else grid["lmax"] + 12
    na = a.azimuth if a.azimuth is not None else math.ceil(grid["mmax"] / 3) + 6
    tail = a.azimuth_tail if a.azimuth_tail is not None else 0.0
    batch = a.batch if a.batch is not None else 256
    if min(nz, na, batch) < 1 or not 0 <= tail < 1:
        raise ValueError("недопустимая сетка backscatter")
    argv = [
        "--ka",
        a.ka,
        "--index",
        a.index,
        "--aspect",
        a.aspect,
        "--wavelength",
        a.wavelength,
        "--threads",
        a.threads,
        "--cavity-mu",
        a.cavity_mu,
        "--out",
        a.out / "backscatter.json",
        "--device",
        a.device,
        "--preset",
        a.preset,
        "--polar",
        nz,
        "--batch",
        batch,
    ]
    argv.extend(["--azimuth-tail", tail] if tail else ["--azimuth", na])
    if a.paired_assembly:
        argv.append("--paired-assembly")
    if a.gpu_weights:
        argv.append("--gpu-weights")
    for k in ("step", "edge", "near", "margin"):
        argv.extend(["--" + k, grid[k]])
    if a.memory_gib is not None:
        argv.extend(["--memory-gib", a.memory_gib])
    if a.plan:
        return facets.Result(backscatter.main([*map(str, argv), "--plan"]), np.array([180.0]))
    backscatter.main(list(map(str, argv)))
    result = read(a.out / "backscatter.json")
    result.update(
        method="d6h", task=a.task, device=a.device, ldr=result["ldr_180"], m11_back=result["M11"]
    )
    return facets.Result(result, np.array([180.0]))


def save_and_print(result, out, verbose=False):
    r = result.report
    if result.matrix is not None:
        if not np.isfinite(result.matrix).all():
            raise ArithmeticError("нечисловые элементы матрицы")
        back = np.flatnonzero(result.theta == 180.0)
        if len(back):
            m = result.matrix[back[0]]
            r["m11_back"] = float(m[0, 0])
            den = m[0, 0] + m[1, 1]
            if den > 0 and r["task"] not in ("fixed", "weighted-average"):
                r["ldr"] = float((m[0, 0] - m[1, 1]) / den)
        r["theta_count"] = len(result.theta)
    facets.save(result, out)
    if verbose:
        show(r)
    values = [
        f"{label}={r[key]:.7g}"
        for key, label in (
            ("csca", "Csca"),
            ("cext", "Cext"),
            ("m11_back", "M11(180°)"),
            ("ldr", "LDR"),
            ("residual_max", "невязка"),
        )
        if r.get(key) is not None
    ]
    print(f"{r['task']}  {r['method']}  {r['device']}  " + "  ".join(values))
    info = r.get("orientation_error", {})
    if "max_halfwidth95_percent_m11" in info:
        print(
            f"Ориентации, {info['replicas']} независимых сеток. Наибольшая полуширина "
            f"точечного интервала 95% ≈ {info['max_halfwidth95_percent_m11']:.4g}% M11 "
            f"({info['element']}, {info['theta_deg']:.5g}°)"
        )
    integrals = info.get("angular_integrals", {})
    bounds = []
    if "ldr_halfwidth95_pp" in info and "ldr" in r:
        bounds.append(f"LDR {100 * r['ldr']:.6g} ± {info['ldr_halfwidth95_pp']:.3g} %")
    if "csca_um2" in integrals:
        bounds.append(
            f"Csca {integrals['csca_um2']:.7g} ± {integrals['csca_halfwidth95_um2']:.3g} мкм²"
        )
    if "g" in integrals:
        bounds.append(f"g {integrals['g']:.7g} ± {integrals['g_halfwidth95']:.3g}")
    if bounds:
        print("По ориентациям, 95%    " + "    ".join(bounds))
    print(f"{out}   {r['wall_s']:.3f} с")


def solve(a, argv):
    start = time.monotonic()
    validate(a)
    if a.action == "ensemble" and a.keep_members and not a.plan:
        from .ensemble_checkpoint import locked

        with locked(a.out, a.resume):
            return run_prepared(a, argv, start)
    return run_prepared(a, argv, start)


def run_prepared(a, argv, start):
    fn = sector if a.harmonic else incident
    # Probe the same mesh and physical inputs as the solve. Plans invoke
    # the CPU estimator only, including when a CUDA build is selected.
    prepared = tuning.choose(a, fn)
    if a.action == "ensemble":
        result = ensemble_average(a)
    elif a.generic:
        result = general(a)
    elif a.task == "backscatter":
        result = backward(a)
    elif prepared is not None and a.plan:
        result = prepared
    else:
        if prepared is not None:
            print(f"D6h  {tuning.describe(a, prepared.report)['profile']}  {a.tune_reason}", file=sys.stderr)
        result = fn(a)
    if a.action != "ensemble":
        result.report = {"optimization": tuning.describe(a, result.report), **result.report}
        restore_angles(a, result)
    result.report.update(
        version=VERSION,
        shape=a.shape,
        ka=a.ka,
        radius_um=a.ka * a.wavelength / (2 * np.pi),
        wavelength_um=a.wavelength,
        index=a.index,
        loss=a.loss,
        preset=a.preset,
        threads=a.threads,
        bits=a.bits,
        argv=argv,
    )
    if a.shape in COLUMNS:
        result.report["aspect"] = a.aspect
        result.report["cavity_mu"] = a.cavity_mu
    if a.orientation:
        result.report["orientation_zyz_deg"] = a.orientation
    if a.plan:
        if getattr(a, "brief", False):
            print(tuning.brief(result.report))
        else:
            show(result.report)
        return
    result.report["compute_wall_s"] = result.report["wall_s"]
    result.report["wall_s"] = time.monotonic() - start
    save_and_print(result, a.out, a.verbose)


def average(a):
    start = time.monotonic()
    theta = angles(a)
    out = a.out or a.source.with_name(a.source.name + "_average")
    empty(out)
    if a.reuse_mean or not (
        (a.source / "s0p0.bin").is_file() or (a.source / "tmatrix.bin").is_file()
    ):
        return resample(a, theta, out, start)
    dev = device(a.device)
    if (a.source / "s0p0.bin").is_file():
        if out.exists():
            raise FileExistsError("для усреднения блоков укажите новый каталог")
        r = average_t.process(a.source, out, device=dev, threads=a.threads, theta=theta)
        raw = read(out / "surface.json")
        with np.load(out / "mueller.npz") as file:
            matrix = file["matrix"]
        r.update(method="d6h", order=raw["order"], wavelength_um=raw["wavelength"], ka=raw["ka"])
        if (a.source / "summary.json").exists():
            previous = read(a.source / "summary.json")
            r.update(
                {
                    k: previous[k]
                    for k in ("shape", "index", "loss", "aspect", "cavity_mu", "radius_um")
                    if k in previous
                }
            )
    else:
        r = read(a.source / "summary.json")
        if r.get("t_file") != "tmatrix.bin" or r.get("method") not in ("facets", "patches"):
            raise ValueError("нет сохранённой T-матрицы, используйте --save-t или --task tmatrix")
        if a.device == "cuda":
            raise ValueError("усреднение плотной T после записи выполняется на CPU")
        dev = "cpu"
        L = r["order"]
        q = 2 * L * (L + 2)
        avail = facets.available()
        if not 1 <= L <= 256 or (
            avail
            and facets.estimate(0, q, L, 64, a.threads, True, len(theta))["approx_ram_gib"] * facets.GIB
            > 0.85 * avail
        ):
            raise MemoryError("недостаточно памяти для усреднения этой T-матрицы")
        prism.build_if_needed(ROOT / "build/compact_so3", "none")
        matrix = facets.mean_from_t(a.source / "tmatrix.bin", L, r["wavelength_um"], theta, a.threads)
        r = {
            k: r[k]
            for k in (
                "ka",
                "shape",
                "index",
                "loss",
                "wavelength_um",
                "radius_um",
                "method",
                "order",
                "csca",
                "cext",
            )
        }
    r.update(
        device=dev,
        keep_t=False,
        version=VERSION,
        source=str(a.source),
        threads=a.threads,
        task="analytic-average",
        wall_s=time.monotonic() - start,
    )
    save_and_print(facets.Result(r, theta, matrix), out)


def resample(a, theta, out, start):
    """Analytic means have degree <= 2L in cos(theta) for all 16 entries."""
    from . import quadrature

    if not (a.source / "summary.json").is_file():
        raise ValueError("нет описания аналитического среднего в summary.json")
    r = read(a.source / "summary.json")
    if r.get("task") != "analytic-average" or not r.get("order"):
        raise ValueError("нет усреднённого результата или T-матрицы")
    if a.device == "cuda":
        raise ValueError("повторная оценка полинома выполняется на CPU")
    engine = "polynomial"
    table = None
    indices = None
    if a.reuse_mean and (a.source / "mueller.npz").is_file():
        # An exact subset is lossless even for a sparse, nonuniform saved grid.
        table = load_angles(a.source)
        try:
            indices = facets.angle_indices(table[0], theta)
        except ValueError:
            indices = None
    if indices is not None and np.array_equal(table[0][indices], theta):
        engine = "saved-angles"
        m = table[1][indices]
    elif (a.source / "angular.bin").is_file() and (a.source / "surface.json").is_file():
        m = np.concatenate(
            [quadrature.read(a.source, theta[i : i + 1024]) for i in range(0, len(theta), 1024)]
        )
    else:
        if table is None and not (a.source / "mueller.npz").is_file():
            raise ValueError("нет файла аналитического среднего mueller.npz")
        u, values = table if table is not None else load_angles(a.source)
        if len(u) < 2 * r["order"] + 1 or not np.array_equal(u, np.linspace(0.0, 180.0, len(u))):
            raise ValueError(
                "для новых углов повторите average по T без --reuse-mean "
                "или рассчитайте равномерную сетку не менее 2L+1 углов"
            )
        # Cosine coefficients on the original Lobatto grid, truncated at the known band limit.
        from scipy.fft import dct

        L = r["order"]
        coeff = dct(values.reshape(len(u), 16).T, type=1, axis=-1) / (len(u) - 1)
        coeff[:, [0, -1]] *= 0.5
        x = np.cos(np.deg2rad(theta))
        m = np.polynomial.chebyshev.chebval(x, coeff[:, : 2 * L + 1].T).T.reshape(-1, 4, 4)
    info = {
        k: r[k]
        for k in (
            "ka",
            "shape",
            "index",
            "loss",
            "wavelength_um",
            "radius_um",
            "aspect",
            "cavity_mu",
            "method",
            "order",
            "csca",
            "cext",
        )
        if k in r
    }
    info.update(
        device="cpu",
        engine=engine,
        task="analytic-average",
        keep_t=False,
        source=str(a.source),
        version=VERSION,
        threads=1,
        wall_s=time.monotonic() - start,
    )
    save_and_print(facets.Result(info, theta, m), out)


def load_angles(path):
    if path.is_dir():
        path = path / "mueller.npz"
    with np.load(path, allow_pickle=False) as data:
        if "theta_deg" in data:
            t, m = data["theta_deg"], data["mueller_um2_per_sr"]
        else:
            t, m = data["theta"], data["matrix"]
    if m.shape != (len(t), 4, 4) or not np.isfinite(m).all():
        raise ValueError("ожидалась конечная матрица 4×4")
    return t, m


def per_shape_change(folders, theta, means):
    """Average absolute changes before shape cancellation, in constant memory."""
    meta = [read(folder / "summary.json") for folder in folders]
    physics = ("ka", "index", "loss", "wavelength_um")
    for folder, info in zip(folders, meta):
        if (
            info.get("method") != "ensemble"
            or info.get("averaging") != "equal weights"
            or not (folder / "members").is_dir()
        ):
            raise ValueError("--per-shape требует два расчёта ensemble --keep-members")
        if not info.get("members") or len(info.get("particles", [])) != info["members"]:
            raise ValueError("неполный список частиц")
    n = meta[0]["members"]
    if n != meta[1]["members"] or any(
        not math.isclose(meta[0][key], meta[1][key], rel_tol=1e-13) for key in physics
    ):
        raise ValueError("различаются размер, материал, длина волны или число частиц")
    total = np.zeros_like(means[0], dtype=float)
    sums = [np.zeros_like(total), np.zeros_like(total)]
    rule = meta[0].get("rqmc")
    matched = bool(
        rule and rule == meta[1].get("rqmc") and meta[0]["member_seeds"] == meta[1]["member_seeds"]
    )
    if matched:
        accumulated = [np.zeros((rule[0], *total.shape)) for _ in folders]
    for i in range(n):
        samples = []
        identities = []
        frames = None
        for folder, info, acc in zip(folders, meta, sums):
            root = folder / "members" / f"{i:05d}"
            member = read(root / "summary.json")
            row = info["particles"][i]
            if (
                member["mesh"]["sha256"] != row["sha256"]
                or member["shape"] != row["shape"]
                or any(member[k] != info[k] for k in physics)
            ):
                raise ValueError(f"не совпадают параметры участника {i} в {folder}")
            identities.append(row["sha256"] or row["shape"])
            angles, m = load_angles(root)
            if not np.array_equal(theta, angles):
                raise ValueError(f"различаются углы частицы {i}")
            if matched:
                with np.load(root / "mueller.npz", allow_pickle=False) as data:
                    replicas = data["replica_means_um2_per_sr"]
                    rays = data["incident_frames_deg"]
                if (
                    replicas.shape != accumulated[0].shape
                    or not np.array_equal(replicas.mean(axis=0), m)
                    or rays.shape != (rule[0], rule[1], 3)
                    or not np.isfinite(rays).all()
                    or member["rqmc"] != rule
                    or member["seed"] != info["member_seeds"][i]
                ):
                    raise ValueError(f"не совпадают повторы для частицы {i}")
                if frames is not None and not np.array_equal(frames, rays):
                    raise ValueError(f"не совпадают направления для частицы {i}")
                frames = rays
                accumulated[len(samples)] += replicas
            samples.append(m)
            acc += m
        if identities[0] != identities[1]:
            raise ValueError(f"различаются формы под номером {i}, проверьте порядок")
        total += abs(samples[0] - samples[1])
    for folder, acc, mean in zip(folders, sums, means):
        tolerance = np.abs(mean[:, :1, :1]) * 1.0e-12
        if np.any(abs(acc / n - mean) > tolerance):
            raise ValueError(f"результаты по частицам не воспроизводят среднее в {folder}")
    uncertainty = None
    if matched:
        from .orientation import paired

        for sample in accumulated:
            sample /= n
        uncertainty = paired(*accumulated, theta)
    return total / n, n, uncertainty


def compare(a):
    t, m = load_angles(a.calculation)
    h, r = load_angles(a.reference)
    extra = {}
    if a.match_angles:
        r = r[facets.angle_indices(h, t)]
        extra.update(compared_angles=len(t), reference_angles=len(h), interpolated=False)
    elif not np.array_equal(t, h):
        raise ValueError("нужны совпадающие углы рассеяния, для выбора из эталона есть --match-angles")
    if np.min(r[:, 0, 0]) <= 0:
        raise ValueError("нужен положительный M11 эталона")
    delta = abs(m - r)
    d = 100 * delta / r[:, :1, :1]
    if a.per_shape:
        try:
            delta, n, paired = per_shape_change([a.calculation, a.reference], t, [m, r])
        except (KeyError, TypeError) as exc:
            raise ValueError(f"неполные данные ансамбля в summary.json ({exc})") from exc
        extra.update(members=n, direct_mean_percent=float(d.max()), absolute_before_mean=True)
        if paired is not None:
            extra["paired_orientation_error"] = paired
        d = 100 * delta / r[:, :1, :1]
    l, i, j = map(int, np.unravel_index(d.argmax(), d.shape))
    show(
        dict(
            max_percent=float(d.max()),
            reference_m11_at_max=float(r[l, 0, 0]),
            reference_m11_peak=float(r[:, 0, 0].max()),
            percent_of_peak=float(100 * delta.max() / r[:, 0, 0].max()),
            element=f"M{i + 1}{j + 1}",
            theta_deg=float(t[l]),
            m11_max_percent=float(d[:, 0, 0].max()),
            per_element_percent=d.max(axis=0).tolist(),
            **extra,
        )
    )


def series(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    cols = [
        "ka",
        "radius_um",
        "task",
        "shape",
        "device",
        "order",
        "points",
        "csca",
        "cext",
        "m11_back",
        "ldr",
        "wall_s",
    ]
    writer = csv.writer(sys.stdout)
    writer.writerow(["path", *cols])
    for path in sorted(folder.rglob("summary.json")):
        r = read(path)
        if r.get("task"):
            writer.writerow([path.parent, *[r.get(k, "") for k in cols]])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = parser()
    if not argv:
        p.print_help()
        return
    a = p.parse_args(argv)
    try:
        if getattr(a, "threads", None) is not None and not 1 <= a.threads <= 1024:
            raise ValueError("допустимо от 1 до 1024 потоков")
        if a.action == "methods":
            print(METHODS)
        elif a.action in ("solve", "plan", "ensemble"):
            solve(a, argv)
        elif a.action == "mesh":
            m = load_mesh(
                a.shape,
                a.ka,
                aspect=column_aspect(a),
                ref=a.ref,
                strict=a.strict_mesh,
                cavity_mu=a.cavity_mu,
            )
            if a.write_obj:
                m.write(a.write_obj)
            show(m.report)
        elif a.action == "orientations":
            direct_orientations.run(a)
        elif a.action == "average":
            average(a)
        elif a.action == "project":
            from .project import evaluate_many

            empty(a.out)
            if (a.orientation or a.incident_file) and a.roll is not None:
                raise ValueError("поворот уже задан вместе с остальными углами")
            if a.keep_members and not a.incident_file:
                raise ValueError("--keep-members применим вместе с --incident-file")
            ray = (
                direct.body_angles(a.orientation)
                if a.orientation
                else (*(a.incident or [0.0, 0.0]), a.roll or 0.0)
            )
            rays = np.loadtxt(a.incident_file, ndmin=2) if a.incident_file else [ray]
            result = evaluate_many(
                a.source,
                rays,
                angles(a),
                a.threads,
                direct=a.direct_angles,
                members=a.out / "members" if a.keep_members else None,
            )
            result.report.update(argv=argv, version=VERSION)
            if a.orientation:
                result.report["orientation_zyz_deg"] = a.orientation
            save_and_print(result, a.out)
        elif a.action == "compare":
            compare(a)
        elif a.action == "series":
            series(a.root)
    except (
        ValueError,
        RuntimeError,
        MemoryError,
        OSError,
        ArithmeticError,
        subprocess.CalledProcessError,
    ) as exc:
        p.exit(1, f"bem — {exc}\n")


if __name__ == "__main__":
    main()
