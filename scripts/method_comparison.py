"""Reproduce the D6h comparison plots and their explicit extrapolations."""

import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from .benchmark_adda_tmatrix import projection_grid
from .figures import BLUE, LIGHT, NAVY, ORANGE, TEAL, elapsed_guides, plt, save

BEM, PO, II, AD = "BEM", "MBS-fast", "IITM", "ADDA-CUDA"
VIOLET, SOFT = "#805097", "#556c7e"
COLORS = {BEM: BLUE, PO: ORANGE, II: TEAL, AD: VIOLET}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def directions(order):
    """First admissible even polar count and azimuthal count divisible by 12."""
    return math.prod(projection_grid(order)) // 24


def power(series, lo, hi):
    """Fit positive observations to amplitude * (ka/100)**slope in log space."""
    x = np.array(sorted(k for k in series if lo <= k <= hi))
    if len(x) < 3:
        raise ValueError(f"too few points in [{lo}, {hi}]")
    if any(not (0 < series[k] < math.inf) for k in x):
        raise ValueError("samples must be positive and finite")
    y = np.log([series[k] for k in x])
    slope, offset = np.polyfit(np.log(x / 100), y, 1)
    return math.exp(offset), float(slope)


def crossing(ratio, lo, hi):
    """Log-linear interpolation of a bracketed ratio through one."""
    if not ratio[lo] > 1 > ratio[hi]:
        raise ValueError("the two measured points do not bracket a crossing")
    return lo * (hi / lo) ** (math.log(ratio[lo]) / math.log(ratio[lo] / ratio[hi]))


def measurements(folder):
    matrix = {name: {} for name in COLORS}
    order = {}
    fixed = {name: {} for name in (BEM, AD)}
    for row in read(folder / "d6h-resources.csv"):
        if row["task"] == "tmatrix":
            k = int(row["ka"])
            if row["M"] != row["L"]:
                raise ValueError(f"restricted azimuthal range at ka={k}")
            order[k] = int(row["L"])
            matrix[BEM][k] = float(row["wall_s"])
    for row in read(folder / "d6h-tmatrix-methods.csv"):
        k, degree, method = int(row["ka"]), int(row["L"]), row["method"]
        if row["profile"] == "staged-L440":
            continue
        if degree != order.setdefault(k, degree):
            raise ValueError(f"inconsistent degree at ka={k}")
        if method == PO and row["profile"] != ("stream" if k == 200 else "dense"):
            continue
        if method in (PO, AD) and (
            int(row["incidences"]) != directions(degree)
            or (int(row["nt"]), int(row["nphi"])) != projection_grid(degree)
            or (method == PO and int(row["nout"]) != degree + 1)
        ):
            raise ValueError("inconsistent incidence or output grid")
        if method == II and (int(row["nr"]), int(row["nt"])) != (3 * degree, 4 * degree):
            raise ValueError("inconsistent IITM quadrature")
        # Choose the faster measured median across CPU and CUDA, without
        # minimizing over different projection grids or different degrees.
        matrix[method][k] = min(matrix[method].get(k, math.inf), float(row["wall_s"]))
    for row in read(folder / "d6h-fixed-adda.csv"):
        k = int(row["ka"])
        if int(row["ntheta"]) != 181 or float(row["adda_residual"]) > 1e-5:
            raise ValueError("inconsistent ADDA reference")
        fixed[BEM][k] = float(row["bem_auto_s"])
        fixed[AD][k] = float(row["adda_s"])
    for row in read(folder / "d6h-fixed-181.csv"):
        k = int(row["ka"])
        if k in fixed[BEM] or int(row["ntheta"]) != 181:
            raise ValueError("duplicate or inconsistent single-incidence measurement")
        fixed[BEM][k] = float(row["wall_s"])
        if row.get("adda_s"):
            if float(row["adda_residual"]) > 1e-5:
                raise ValueError("unconfirmed ADDA residual")
            fixed[AD][k] = float(row["adda_s"])
    return matrix, fixed, order


def models(matrix, fixed, order):
    """Keep extrapolations separate even when a measured control is available."""
    # Freeze the calibration windows so later measurements serve as controls.
    n, m = 35, 20
    _, p = power(fixed[AD], 10, n)
    fits = {name: power(matrix[name], 100, 175) for name in (BEM, PO)}
    fits[II] = power(matrix[II], 80, 120)
    fit = {name: {} for name in COLORS}
    single = {}
    for k in sorted(order.keys() | fixed[BEM].keys()):
        if k >= n:
            single[k] = fixed[AD][n] * (k / n) ** p
        if k not in order:
            continue
        if k >= m:
            fit[AD][k] = matrix[AD][m] * (k / m) ** p * directions(order[k]) / directions(order[m])
        for method, (c, exponent) in fits.items():
            if k >= (80 if method == II else 100):
                fit[method][k] = c * (k / 100) ** exponent
    return fit, single


def table(path, matrix, fixed, order, fit, single, progress):
    fields = [
        "ka",
        "L",
        "incidences",
        "bem_T_s",
        "mbs_T_s",
        "iitm_T_s",
        "adda_T_s",
        "bem_fit_s",
        "mbs_fit_s",
        "iitm_fit_s",
        "adda_T_scenario_s",
        "bem_fixed_s",
        "adda_fixed_s",
        "adda_fixed_scenario_s",
        "iitm_progress_s",
    ]
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        for k in sorted(order.keys() | fixed[BEM].keys()):
            degree = order.get(k)
            cells = [matrix[name].get(k) for name in (BEM, PO, II, AD)]
            cells += [fit[name].get(k) for name in (BEM, PO, II, AD)]
            cells += [
                fixed[BEM].get(k),
                fixed[AD].get(k),
                single.get(k),
                progress if k == 200 else None,
            ]
            writer.writerow(
                [k, degree or "", directions(degree) if degree else ""]
                + [f"{v:.9g}" if v is not None else "" for v in cells]
            )


def operator_samples(folder):
    """Fixed-incidence counters and actual number of GL solves per T-matrix.

    The original GL runs recorded per-direction times but not product counts.
    Never label the fixed-direction proxy as a measured quadrature mean.
    """
    counts = {"fixed": {}, "fixed-pfft": {}, "incidences": {}}
    for path in ("d6h-fixed-adda.csv", "d6h-fixed-181.csv"):
        for row in read(folder / path):
            k = int(row["ka"])
            if row["adda_matvecs"]:
                counts["fixed"][k] = int(row["adda_matvecs"])
            if row.get("profile") == "gmres-pfft":
                products = int(row["gmres_applications"])
                if not 0 < int(row["pfft_applications"]) <= products:
                    raise ValueError(f"inconsistent pFFT counts at ka={k}")
                counts["fixed-pfft"][k] = products
    for row in read(folder / "d6h-adda-gl.csv"):
        k, n = int(row["ka"]), int(row["n"])
        if (
            k in counts["incidences"]
            or n != directions(int(row["L"]))
            or not 0 <= float(row["residual_max"]) <= 1e-5
        ):
            raise ValueError(f"incomplete ADDA sweep at ka={k}")
        counts["incidences"][k] = n
    return counts


def progress_estimates(folder):
    """Extrapolate the interrupted run using the cost profile of each small run."""
    runs = {}
    for row in read(folder / "d6h-iitm-progress.csv"):
        k = int(row["ka"])
        data = runs.setdefault(k, {})
        layers, done = int(row["layers"]), int(row["done"])
        if (
            row["block"] in data
            or layers != 3 * int(row["L"])
            or layers <= 0
            or not 0 <= done <= layers
            or not math.isfinite(float(row["wall_s"] or row["layer_sum_s"]))
            or (done > 0) != (float(row["wall_s"] or row["layer_sum_s"]) > 0)
        ):
            raise ValueError(f"inconsistent IITM progress at ka={k}")
        data[row["block"]] = row
    sectors = {f"s{s}p{parity}" for s in range(4) for parity in range(2)}
    if (
        200 not in runs
        or len(runs) < 2
        or any(
            set(data) != sectors or len({v["L"] for v in data.values()}) != 1 for data in runs.values()
        )
    ):
        raise ValueError("incomplete IITM progress table")
    stop = runs.pop(200)
    elapsed = sum(float(row["wall_s"] or row["layer_sum_s"]) for row in stop.values())
    result = {}
    for k, data in runs.items():
        for key, row in data.items():
            fraction = int(stop[key]["done"]) / int(stop[key]["layers"])
            cost = float(row["layer_sum_s"])
            prefix = float(row["prefix_s"])
            if (
                row["done"] != row["layers"]
                or not 0 <= prefix <= cost
                or (fraction in (0, 1) and not math.isclose(prefix, fraction * cost))
            ):
                raise ValueError(f"inconsistent prefix at ka={k}")
        share = sum(float(a["prefix_s"]) for a in data.values()) / sum(
            float(a["layer_sum_s"]) for a in data.values()
        )
        if not 0 < share < 1:
            raise ValueError("no partial time estimate")
        result[k] = elapsed / share
    return elapsed, result


def fit_stats(series, lo, hi):
    """Logarithmic least squares, squared correlation and worst relative gap."""
    c, p = power(series, lo, hi)
    x = np.array(sorted(k for k in series if lo <= k <= hi))
    y = np.array([series[k] for k in x])
    ratio = c * (x / 100) ** p / y
    log_y = np.log(y) - np.log(y).mean()
    denom = log_y @ log_y
    r2 = 1 - np.sum(np.log(ratio) ** 2) / denom if denom else None
    return c, p, r2, 100 * np.max(abs(ratio - 1))


def scaling_rows(matrix, fixed, samples):
    """Separate arithmetic work, fitted operator counts and full wall times.

    For common log-log fit windows, p_total = p_directions + q + p_amortized
    is an identity. A product's amortized time includes setup and I/O.
    """
    series = [
        ("tmatrix", BEM, 100, 175, "x^6"),
        ("tmatrix", PO, 100, 175, "x^5"),
        ("tmatrix", II, 80, 120, "x^7"),
        ("tmatrix", AD, 10, 20, "IA*x^5*log(x) + x^7"),
        ("fixed-lu", BEM, 40, 80, "x^6"),
        ("fixed-pfft", BEM, 90, 200, "x^6 + IB*(x^4 + x^3*log(x))"),
        ("fixed", AD, 10, 35, "IA*x^3*log(x)"),
        ("fixed", AD, 20, 40, "IA*x^3*log(x)"),
    ]
    rows = []
    for task, name, lo, hi, work in series:
        times = (matrix if task == "tmatrix" else fixed)[name]
        keys = sorted(k for k in times if lo <= k <= hi)
        c, p, r2, gap = fit_stats(times, lo, hi)
        row = {
            "task": task,
            "method": name,
            "ka_min": lo,
            "ka_max": hi,
            "n": len(keys),
            "work_O": f"O({work})",
            "coefficient_at_100_s": c,
            "time_p": p,
            "time_double": 2**p,
            "R2_log": r2,
            "max_fit_gap_pct": gap,
            "products_at_ka_min": None,
            "products_q": None,
            "products_source": None,
            "products_R2_log": None,
            "products_max_gap_pct": None,
            "directions_p": None,
            "amortized_p": None,
            "work_at_fitted_q": None,
        }
        if name == AD or task == "fixed-pfft":
            proxy = task == "tmatrix"
            row["products_source"] = "fixed_direction_proxy" if proxy else "solver_log"
            mean = samples["fixed" if proxy else task]
            mean = {k: mean[k] for k in keys}
            count = {k: samples["incidences"][k] if proxy else 1 for k in keys}
            amplitude, q, qr, qgap = fit_stats(mean, lo, hi)
            d = power(count, lo, hi)[1]
            seconds = {k: times[k] / (mean[k] * count[k]) for k in keys}
            r = power(seconds, lo, hi)[1]
            if not math.isclose(d + q + r, p, abs_tol=1e-10):
                raise ValueError("operator accounting does not close")
            conditional = {
                "tmatrix": f"x^{5 + q:.2f}*log(x) + x^7",
                "fixed": f"x^{3 + q:.2f}*log(x)",
                "fixed-pfft": f"x^6 + x^{4 + q:.2f} + x^{3 + q:.2f}*log(x)",
            }
            row.update(
                products_at_ka_min=amplitude * (lo / 100) ** q,
                products_q=q,
                products_R2_log=qr,
                products_max_gap_pct=qgap,
                directions_p=d,
                amortized_p=r,
                work_at_fitted_q=f"O({conditional[task]})",
            )
        rows.append(row)
    return rows


def scaling_table(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})


def format_number(x, _=None):
    return f"{x:g}".replace(".", ",")


def axes(ax, xticks, yticks, xlim, ylim, logarithmic_x=True):
    if logarithmic_x:
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlim=xlim, ylim=ylim)
    for axis, ticks in ((ax.xaxis, xticks), (ax.yaxis, yticks)):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(format_number))
    ax.set_axisbelow(True)
    ax.grid(which="major", color=LIGHT, lw=0.65)
    ax.tick_params(labelsize=9, length=3, color=SOFT)
    ax.spines["bottom"].set_color(SOFT)
    ax.spines["left"].set_color(SOFT)
    ax.set_xlabel("Размерный параметр $ka$", fontsize=10, labelpad=5)


def curve(ax, name, data, estimate=False):
    x = sorted(data)
    ax.plot(
        x,
        [data[t] for t in x],
        color=COLORS[name],
        marker=None if estimate else "o",
        ms=4.5,
        mec="white",
        mew=0.65,
        lw=1.6 if estimate else 2.2,
        zorder=2 if estimate else 3,
        ls=(0, (3, 2)) if estimate else "-",
        label=name,
    )


def layout(title, subtitle, names, right_title):
    f = plt.figure(figsize=(12.3, 7.24), facecolor="white")
    f.text(0.071, 0.938, title, size=17.5, weight="bold", color=NAVY)
    f.text(0.071, 0.89, subtitle, size=10, color=SOFT)
    left, right = f.add_axes((0.072, 0.394, 0.475, 0.407)), f.add_axes((0.635, 0.394, 0.34, 0.407))
    left.set_title("Полное время, с", loc="left", size=12, pad=9)
    right.set_title(right_title, loc="left", size=12, pad=9)
    labels = [Line2D([], [], color=COLORS[n], lw=2.2, marker="o", ms=4.2, label=n) for n in names]
    labels.append(Line2D([], [], lw=1.6, color=SOFT, ls=(0, (3, 2)), label="модель"))
    f.legend(
        handles=labels,
        ncol=len(labels),
        loc="upper right",
        bbox_to_anchor=(0.981, 0.978),
        handlelength=1.7,
        handletextpad=0.45,
        borderpad=0.5,
        columnspacing=0.98,
        fontsize=9.2,
        frameon=True,
        edgecolor="#c5d6e0",
        fancybox=True,
        framealpha=1.0,
    )
    return f, left, right


def decimal_power(p):
    return f"{p:.2f}".replace(".", "{,}")


def work_label(row):
    """Render the counted-work scenario, retaining any extra dense terms."""
    work = row["work_at_fitted_q"] or row["work_O"]
    work = re.sub(r"\^([\d.]+)", r"^{\1}", work).replace(".", "{,}")
    return "$" + work.replace("*log(x)", r"\log x") + "$"


def timing_key(fig, rows, is_matrix):
    """Keep the per-ray fit, operation count and wall-clock fit side by side."""
    if is_matrix:
        display = list({r["method"]: r for r in rows if r["task"] == "tmatrix"}.values())
    else:
        display = [r for r in rows if r["task"].startswith("fixed")]
    positions = [0.072, 0.28, 0.41, 0.674, 0.922]
    headings = [
        "Метод",
        "Интервал $ka$",
        "Модель вызовов на падение",
        "Работа при таком росте",
        "Время",
    ]
    fig.add_artist(
        Line2D([0.072, 0.975], [0.269, 0.269], lw=0.95, color=LIGHT, transform=fig.transFigure)
    )
    for j, (x, heading) in enumerate(zip(positions, headings)):
        fig.text(x, 0.279, heading, fontsize=9.4, color=SOFT, ha="left" if j == 0 else "center")
    for i, r in enumerate(display):
        y = 0.229 - 0.049 * i
        label = {"fixed-lu": "BEM · LU", "fixed-pfft": "BEM · GMRES и pFFT"}.get(r["task"], r["method"])
        q = r["products_q"]
        if q is None:
            count = "—"
        else:
            c = r["products_at_ka_min"]
            count = "$" + rf"{c:.0f}\,(x/{r['ka_min']})^{{{decimal_power(q)}}}$"
        values = [
            label,
            f"{r['ka_min']}–{r['ka_max']}",
            count,
            work_label(r),
            rf"$\sim x^{{{decimal_power(r['time_p'])}}}$",
        ]
        for j, (x, value) in enumerate(zip(positions, values)):
            fig.text(
                x,
                y,
                value,
                size=10.05,
                weight="bold" if j == 0 else "normal",
                color=COLORS[r["method"]] if j in (0, 4) else NAVY,
                ha="left" if j == 0 else "center",
            )


def time_note(ax, lines):
    for i, (label, color) in enumerate(lines):
        ax.text(
            0.034,
            0.886 - 0.09 * i,
            label,
            transform=ax.transAxes,
            color=color,
            size=9.7,
            weight="bold" if i == 0 else "normal",
            bbox={"fc": "white", "ec": "none", "alpha": 0.92, "pad": 1.2},
        )


def chart_matrix(folder, matrix, fit, progress, rows):
    fig, left, right = layout(
        "Полная Т-матрица",
        "Полый столбик SciIce  ·  μ = 0,8  ·  одинаковый внешний порядок L  ·  с записью на диск",
        (BEM, PO, II, AD),
        "Отношение времени MBS-fast к BEM",
    )
    axes(
        left,
        [5, 10, 20, 40, 60, 100, 150, 200],
        [0.1, 1, 10, 100, 10000, 1000000, 100000000, 1e10],
        (4.6, 220),
        (0.054, 1.5e10),
    )
    left.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: format_number(v) if v <= 100 else f"$10^{{{round(math.log10(v))}}}$")
    )
    elapsed_guides(left)
    for name in (AD, II, PO, BEM):
        curve(left, name, fit[name], True)
    ad = next(r for r in reversed(rows) if r["method"] == AD and r["task"] == "tmatrix")
    time_note(
        left,
        [
            (rf"ADDA-CUDA   ·   $x=ka$ от 10 до {ad['ka_max']}", VIOLET),
            (rf"Оценка на падение $\bar I_A \sim x^{{{decimal_power(ad['products_q'])}}}$", VIOLET),
            (rf"Решения без проекции $O(x^{{{decimal_power(5 + ad['products_q'])}}}\log x)$", VIOLET),
        ],
    )
    for name in (II, AD, PO, BEM):
        curve(left, name, matrix[name])
    left.plot([200], [progress], marker="D", mfc="white", mec=TEAL, mew=1.45, ms=6.4, zorder=5)
    left.annotate(
        "IITM ≈ 95 мин",
        (200, progress),
        (-12, 10),
        ha="right",
        textcoords="offset points",
        color=TEAL,
        size=9,
        weight="bold",
    )
    ratio = {k: v / matrix[BEM][k] for k, v in matrix[PO].items() if k >= 20}
    axes(
        right,
        [20, 50, 80, 110, 140, 170, 200],
        [0.6, 0.8, 1, 1.5, 2, 3, 4],
        (15, 205),
        (0.53, 4.4),
        False,
    )
    right.axhline(1, color=SOFT, lw=1.1)
    lower = max(k for k in ratio if ratio[k] > 1)
    upper = min(k for k in ratio if k > lower and ratio[k] < 1)
    right.axvspan(lower, upper, color="#dfebef", alpha=0.85, lw=0)
    curve(right, PO, ratio)
    right.text(
        0.96, 0.88, "BEM быстрее", color=BLUE, ha="right", weight="bold", transform=right.transAxes
    )
    right.text(
        0.035,
        0.08,
        "MBS-fast быстрее",
        color=ORANGE,
        weight="bold",
        transform=right.transAxes,
    )
    cut = crossing(ratio, lower, upper)
    right.annotate(
        f"$ka$ = {lower}–{upper}",
        (cut, 1),
        (102, 0.77),
        color=NAVY,
        fontsize=10,
        weight="bold",
        arrowprops={"arrowstyle": "->", "color": SOFT, "linewidth": 1},
    )
    fig.text(
        0.072,
        0.018,
        "Ромб IITM — оценка по готовым слоям. Для ADDA число вызовов оценено по одному падению, после 20 показан сценарий при достаточной памяти.",
        size=9.4,
        color=SOFT,
    )
    timing_key(fig, rows, True)
    save(fig, folder, "d6h-tmatrix-methods")


def chart_fixed(folder, fixed, single, rows):
    fig, left, right = layout(
        "Одна ориентация",
        "Падение β = 60°, φ = 15°  ·  две поляризации  ·  181 угол  ·  ADDA-CUDA при 20 диполях на длину волны",
        (BEM, AD),
        "Отношение времени ADDA-CUDA к BEM",
    )
    axes(
        left,
        [1, 2, 5, 10, 20, 40, 60, 100, 200],
        [0.1, 1, 10, 100, 1000, 10000, 100000],
        (0.89, 224),
        (0.06, 9e5),
    )
    left.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: format_number(v) if v <= 100 else f"$10^{{{round(math.log10(v))}}}$")
    )
    ad = next(r for r in rows if r["task"] == "fixed" and r["ka_min"] == 20)
    time_note(
        left,
        [
            (r"ADDA-CUDA   ·   $x=ka$ от 20 до 40", VIOLET),
            (
                rf"$I_A \sim x^{{{decimal_power(ad['products_q'])}}}$  ·  полное время $\sim x^{{{decimal_power(ad['time_p'])}}}$",
                VIOLET,
            ),
            (r"376 → 3 769 применений за падение", SOFT),
        ],
    )
    elapsed_guides(left)
    curve(left, AD, single, True)
    curve(left, AD, fixed[AD])
    curve(left, BEM, fixed[BEM])
    ratio = {k: v / fixed[BEM][k] for k, v in fixed[AD].items()}
    top = max(ratio)
    axes(
        right,
        [1] + list(range(5, top + 1, 5)),
        [
            v
            for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
            if v <= max(ratio.values()) * 1.53
        ],
        (0.4, top + 1),
        (0.9, max(ratio.values()) * 1.6),
        False,
    )
    curve(right, BEM, ratio)
    for k, dx, dy in [(10, -17, 12), (20, -45, 10), (top, -52, 1)]:
        label = f"{ratio[k]:.1f}×".replace(".", ",")
        right.annotate(
            label,
            (k, ratio[k]),
            xytext=(dx, dy),
            textcoords="offset points",
            color=BLUE,
            weight="bold",
            size=10,
        )
    fig.text(
        0.072,
        0.018,
        f"Парные замеры до $ka={top}$. Пунктир показывает экстраполяцию ADDA по размерам 10–35 при достаточной памяти.",
        size=9.4,
        color=SOFT,
    )
    timing_key(fig, rows, False)
    save(fig, folder, "d6h-fixed-methods")


def chart_products(folder, samples, fixed, data):
    """Do not present the timing of a GL solve as a matvec count."""
    fig = plt.figure(figsize=(12.3, 5.55), facecolor="white")
    fig.text(0.071, 0.92, "Что растёт вместе с числом вызовов", color=NAVY, size=17, weight="bold")
    fig.text(
        0.071,
        0.856,
        "Полый столбик SciIce  ·  обе поляризации и проверки невязки  ·  счётчики и полное время показаны отдельно",
        color=SOFT,
        size=10,
    )
    left, right = [fig.add_axes((x, 0.206, 0.406, 0.534)) for x in (0.072, 0.568)]
    axes(
        left,
        [10, 15, 20, 30, 40, 60, 90, 120, 160, 200],
        [80, 100, 150, 200, 300, 500, 1000, 2000, 4000],
        (9, 220),
        (69, 6000),
    )
    axes(right, [5, 10, 15, 20], [0.3, 0.5, 1, 2, 3, 5], (4.5, 20.5), (0.2, 8), False)
    left.set_title("Применений за падение при 60° и 15°", loc="left", pad=9, size=12)
    right.set_title("ADDA-CUDA, секунд на падение", loc="left", pad=9, size=12)
    for task, name in [("fixed", AD), ("fixed-pfft", BEM)]:
        curve(left, name, {k: v for k, v in samples[task].items() if k >= 10})
    left.text(
        0.963,
        0.838,
        "ADDA-CUDA · BCGS2",
        color=VIOLET,
        weight="bold",
        ha="right",
        transform=left.transAxes,
    )
    left.text(
        0.963,
        0.347,
        "BEM · GMRES и pFFT",
        color=BLUE,
        weight="bold",
        ha="right",
        transform=left.transAxes,
    )
    left.annotate("3 769", (40, 3769), (12, -4), textcoords="offset points", size=9.5, color=VIOLET)
    left.annotate(
        "184", (200, 184), (0, -16), textcoords="offset points", size=9.5, color=BLUE, ha="center"
    )
    mean = {int(r["ka"]): float(r["solver_s"]) / int(r["n"]) for r in read(data / "d6h-adda-gl.csv")}
    x = sorted(mean)
    right.plot(
        x, [mean[k] for k in x], color=VIOLET, marker="o", ms=6, lw=2, label="Среднее по входной сетке"
    )
    right.plot(
        x,
        [fixed[AD][k] for k in x],
        color=SOFT,
        marker="s",
        ms=6,
        mfc="white",
        lw=1.5,
        ls="--",
        label="Одно падение при 60° и 15°",
    )
    for k in x:
        right.annotate(
            f"{100 * (mean[k] / fixed[AD][k] - 1):+.1f}%".replace(".", ","),
            (k, mean[k]),
            (-4 if k != 5 else 4, 10),
            ha="right" if k != 5 else "left",
            textcoords="offset points",
            size=9.4,
            color=VIOLET,
        )
    right.legend(loc="upper left", frameon=True, fontsize=9, edgecolor="#c5d6e0", framealpha=0.97)
    fig.text(
        0.072,
        0.048,
        "В Т-матрице измерено время каждого направления. Среднее число применений оценено по одному направлению. Угловые сетки различаются.",
        size=9.3,
        color=SOFT,
    )
    save(fig, folder, "d6h-operator-counts")


def doubling_panel(ax, curves, *, size=9):
    """Fixed reference powers share (1,1) and have no fitted coefficients."""
    x = np.geomspace(1, 2, 100)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set(xlim=(0.986, 2.218), ylim=(0.85, 175))
    ax.set_xticks([1, 1.1, 1.25, 1.5, 1.75, 2], labels=["1", "1,1", "1,25", "1,5", "1,75", "2"])
    levels = 2 ** np.arange(8)
    ax.set_yticks(levels, labels=[f"{t}×" for t in levels])
    ax.minorticks_off()
    ax.grid(which="major", color="#d9e3ec", lw=0.58)
    ax.tick_params(labelsize=size)
    ax.set_axisbelow(True)
    for p in range(2, 8):
        limit = p in (2, 4, 6)
        ax.plot(x, x**p, ls="--" if limit else ":", lw=1.0, color="#7d8794", zorder=1)
        ax.text(
            2.025, 2**p, rf"$r^{{{p}}}$", fontsize=size + 0.5, color="#455a6b", ha="left", va="center"
        )
    for title, points, origin, color, marker, projection in curves:
        ratio = {k / origin: t / points[origin] for k, t in points.items() if origin <= k <= 2 * origin}
        ordered = sorted(ratio)
        ax.plot(
            ordered,
            [ratio[v] for v in ordered],
            color=color,
            lw=1.9,
            marker=marker,
            label=f"{title}  ·  {origin}–{2 * origin}",
            ms=4.8,
            mec="white",
            mew=0.55,
        )
        if projection is not None:
            v = ordered[-1]
            val = projection / points[origin]
            ax.plot([v, 2], [ratio[v], val], color=color, lw=1.5, ls="--")
            ax.plot(2, val, color=color, marker=marker, mfc="white", ms=6, mew=1.25)
    ax.set_xlabel(r"Рост размера $r=x/x_0$", size=size + 1)
    ax.legend(
        loc="upper left",
        fontsize=size - 0.35,
        edgecolor="#b5c5d3",
        frameon=True,
        framealpha=0.97,
        labelspacing=0.24,
        handlelength=1.7,
        borderpad=0.42,
    )


def doubling_curves(matrix, fixed, progress):
    return [
        [
            (BEM, matrix[BEM], 100, BLUE, "o", None),
            (PO, matrix[PO], 100, ORANGE, "s", None),
            (II, matrix[II], 100, TEAL, "D", progress),
            (AD, matrix[AD], 10, VIOLET, "^", None),
        ],
        [
            ("BEM · LU", fixed[BEM], 40, BLUE, "o", None),
            ("BEM · GMRES", fixed[BEM], 100, TEAL, "D", None),
            (AD, fixed[AD], 10, "#bb7641", "s", None),
            (AD, fixed[AD], 20, VIOLET, "^", None),
        ],
    ]


def chart_doubling(folder, matrix, fixed, progress):
    f = plt.figure(figsize=(12.3, 6.18), facecolor="white")
    f.text(
        0.071,
        0.928,
        "Во сколько раз растёт время при удвоении размера",
        size=17.4,
        color=NAVY,
        weight="bold",
    )
    f.text(
        0.071,
        0.871,
        "У каждой кривой своё начало $x_0$. Серые линии $r^2,\\,\\ldots,\\,r^7$ заданы точно и проходят через одну точку. Время делится на время при $x_0$.",
        size=10,
        color=SOFT,
    )
    for u, title, curves in zip(
        (0.073, 0.552),
        ("Полная Т-матрица", "Одна ориентация"),
        doubling_curves(matrix, fixed, progress),
    ):
        ax = f.add_axes([u, 0.277, 0.42, 0.481])
        ax.set_title(title, loc="left", pad=9, size=12)
        doubling_panel(ax, curves)
    f.text(
        0.071,
        0.147,
        r"При $r=2$    ·    $r^2$ → 4×       $r^3$ → 8×       $r^4$ → 16×       $r^5$ → 32×       $r^6$ → 64×       $r^7$ → 128×",
        size=11,
        color=NAVY,
        weight="bold",
    )
    f.text(
        0.071,
        0.089,
        r"Явная запись плотной Т-матрицы требует $\Omega(x^4)$ элементов. Для явных поверхностных токов BEM требуется $\Omega(x^2)$ значений.",
        size=10,
        color=SOFT,
    )
    f.text(
        0.071,
        0.041,
        r"Это нижние границы по объёму данных. Пунктир к пустому ромбу IITM показывает оценку по готовым слоям. В легенде указан диапазон $ka$.",
        size=9.6,
        color=SOFT,
    )
    save(f, folder, "d6h-growth-references")


def chart_agreement(folder, data):
    """Use one common IITM order for the size series and a separate order sweep."""
    rows = read(data / "d6h-iitm-agreement.csv")
    f = plt.figure(figsize=(12.3, 5.55), facecolor="white")
    f.text(0.071, 0.921, "Согласие BEM и IITM", size=17.5, weight="bold", color=NAVY)
    f.text(
        0.071,
        0.865,
        "Максимум по 16 элементам и 181 углу в процентах от местного $M_{11}$ BEM",
        size=10,
        color=SOFT,
    )
    panels = [
        f.add_axes((0.072, 0.19, 0.42, 0.55)),
        f.add_axes((0.556, 0.19, 0.42, 0.55)),
    ]
    xt = [[1, 2, 3, 5, 7, 10, 15, 20], [48, 64, 80, 104, 128, 160, 192]]
    labels = [("hollow", "Полый, μ = 0,8", ORANGE), ("solid", "Сплошной", TEAL)]
    handles = [
        Line2D([], [], color=col, lw=2.2, marker="o", ms=4, label=name) for _, name, col in labels
    ]
    handles += [
        Line2D([], [], color=SOFT, ls=style, lw=1.7, label=label)
        for style, label in [("-", "среднее"), ("--", "одно падение")]
    ]
    f.legend(
        handles=handles,
        ncol=4,
        loc="upper right",
        bbox_to_anchor=(0.981, 0.978),
        fontsize=9.2,
        frameon=True,
        edgecolor="#c5d6e0",
        framealpha=1.0,
        columnspacing=1.1,
        handletextpad=0.45,
    )
    for i, ax in enumerate(panels):
        axes(ax, xt[i], [0.1, 0.3, 1, 3, 10, 30, 100], [(0.9, 22), (43, 199)][i], (0.07, 155), i == 0)
        ax.axhline(1, lw=0.95, color=SOFT)
        for tag, _, col in labels:
            points = {}
            for r in rows:
                if r["shape"] != tag:
                    continue
                degree, size = int(r["L"]), int(r["ka"])
                if i == 0 and degree == 64:
                    points[size] = r
                if i == 1 and size == 20:
                    if degree == 72 and (r["engine"] != "densegpu" or r["nr"] != "538"):
                        continue
                    if degree == 128 and r["nt"] != "768":
                        continue
                    points[degree] = r
            xx = sorted(points)
            for mode in ("fixed", "mean"):
                yy = [float(points[k][mode + "_peak_pct"]) for k in xx]
                ax.plot(
                    xx,
                    yy,
                    color=col,
                    marker="o",
                    ms=4.5,
                    mew=0.7,
                    mec="white",
                    ls="-" if mode == "mean" else "--",
                    lw=2 if mode == "mean" else 1.45,
                )
    panels[0].set_title("По размеру при $L=64$ у IITM", size=12, pad=9, loc="left")
    panels[1].set_title("Уточнение IITM при $ka=20$", size=12, pad=9, loc="left")
    panels[1].set_xlabel("Порядок сферических волн $L$", labelpad=5)
    f.text(
        0.072,
        0.037,
        "Уровень 1% показан горизонтальной линией. Справа вместе с порядком уточняется квадратура IITM.",
        size=9.4,
        color=SOFT,
    )
    save(f, folder, "d6h-iitm-agreement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/benchmarks"))
    parser.add_argument("--out", type=Path, default=Path("doc/figures"))
    parser.add_argument("--csv", type=Path, help="optional joined table with separate scenario columns")
    parser.add_argument("--scaling", type=Path, help="work bounds, timing exponents and fit errors")
    args = parser.parse_args()
    matrix, fixed, order = measurements(args.data)
    fit, single = models(matrix, fixed, order)
    progress = progress_estimates(args.data)[1][120]
    if args.csv:
        table(args.csv, matrix, fixed, order, fit, single, progress)
    samples = operator_samples(args.data)
    rows = scaling_rows(matrix, fixed, samples)
    if args.scaling:
        scaling_table(args.scaling, rows)
    chart_matrix(args.out, matrix, fit, progress, rows)
    chart_fixed(args.out, fixed, single, rows)
    chart_products(args.out, samples, fixed, args.data)
    chart_doubling(args.out, matrix, fixed, progress)
    chart_agreement(args.out, args.data)


if __name__ == "__main__":
    main()
