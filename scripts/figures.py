"""Reproducible plots for the Russian method guide."""

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

from .cases import ASPECT

NAVY = "#173554"
BLUE = "#2162a1"
ORANGE = "#c45d20"
TEAL = "#087c79"
LIGHT = "#d4e5e9"
STYLE = {
    "font.size": 10,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": NAVY,
    "axes.edgecolor": NAVY,
    "axes.titleweight": "bold",
    "axes.titlecolor": NAVY,
    "text.color": NAVY,
    "ytick.color": NAVY,
    "xtick.color": NAVY,
    "lines.linewidth": 1.45,
    "pdf.fonttype": 42,
}
plt.rcParams.update(STYLE)


def elapsed_guides(ax, label_x=1.008, size=8.6):
    """Add clock landmarks only to visible parts of a seconds axis."""
    low, high = ax.get_ylim()
    for seconds, label in ((60, "1 мин"), (3600, "1 час"), (86400, "1 день"), (604800, "1 неделя")):
        if low < seconds < high:
            ax.axhline(seconds, color="#586b7a", lw=1.0, ls=(0, (1.1, 2.1)), zorder=1.6)
            ax.text(label_x, seconds, label, fontsize=size, color="#41566b",
                    ha="left", va="center", transform=ax.get_yaxis_transform(),
                    bbox={"fc": "white", "ec": "none", "alpha": .94, "pad": .5})


def save(fig, folder, name):
    folder.mkdir(exist_ok=True, parents=True)
    for ext in ["png", "pdf"]:
        fig.savefig(
            folder / f"{name}.{ext}", dpi=210, facecolor="white", bbox_inches="tight", pad_inches=0.05
        )
    plt.close(fig)


def mesh_plot(folder, run):
    # Read actual positions and normals from the native plane-wave check.
    with (run / "traces.bin").open("rb") as f:
        n, probes = map(int, np.fromfile(f, "<u8", 2))
        f.seek(16 + probes * 6 * 8)
        cloud = np.fromfile(f, "<f8", 13 * n).reshape(n, 13)
    x, y, z = cloud[:, :3].T
    nx, ny, nz = cloud[:, 9:12].T
    side = ny == -1
    cap = nz == 1
    w = 2 * abs(y[side][0])
    h = w * ASPECT
    r = w / np.sqrt(3)
    phi = np.arange(6) * np.pi / 3
    verts = np.array([r * np.cos(phi), r * np.sin(phi)]).T
    fig, ax = plt.subplots(1, 3, figsize=(10.0, 3.8), gridspec_kw={"width_ratios": [1.25, 1.08, 1.35]})
    for a in ax:
        a.set_aspect("equal")
        a.axis("off")
    norm = np.array([1.0, -0.24])

    def proj(v, t):
        return np.column_stack((v @ norm, 0.35 * (0.24 * v[:, 0] + v[:, 1]) + t))

    top = proj(verts, h / 2)
    bottom = proj(verts, -h / 2)
    for j in (2, 1, 0, 3, 5, 4):
        k = (j + 1) % 6
        points = [top[j], top[k], bottom[k], bottom[j]]
        if j == 4:
            color = "#c8e7e5"
        else:
            color = "#e8f1f5" if j == 5 else "#b8ccda"
        ax[0].add_patch(Polygon(points, facecolor=color, ec=NAVY, lw=1))
    ax[0].add_patch(Polygon(top, facecolor="#f4fbfc", ec=NAVY, lw=1))
    ax[0].add_patch(
        Polygon(
            [top[4], top[5], proj(np.zeros((1, 2)), h / 2)[0]], facecolor="#fad2b7", ec=ORANGE, lw=1
        )
    )
    ax[0].annotate(
        "",
        xy=(-r - 13, top[3, 1]),
        xytext=(-r - 13, bottom[3, 1]),
        arrowprops=dict(arrowstyle="<->", color=NAVY),
    )
    ax[0].text(-r - 18, 0, "H", va="center", ha="right", weight="bold")
    ax[0].text(0, -h / 2 - 41, "6 боковых граней  +  2 торца", ha="center", fontsize=9)
    ax[0].text(3, h / 2 + 39, "Призма", ha="center", weight="bold", fontsize=12)
    ax[0].set_xlim(-108, 88)
    ax[0].set_ylim(-145, 148)
    a = ax[1]
    a.add_patch(Rectangle((-r / 2, -h / 2), r, h, ec=NAVY, fc="none", lw=1))
    a.add_patch(Rectangle((0, 0), r / 2, h / 2, fc="#d8efed", ec="none"))
    a.scatter(x[side], z[side], s=0.7, lw=0, c=np.where((x[side] > 0) & (z[side] > 0), TEAL, "#7894a4"))
    a.plot([0, 0], [-h / 2, h / 2], lw=0.8, color=NAVY)
    a.plot([-r / 2, r / 2], [0, 0], lw=0.8, color=NAVY)
    a.text(0, h / 2 + 17, "Боковая грань", ha="center", weight="bold", fontsize=11)
    a.text(0, -h / 2 - 19, f"32 × 86 = {sum(side)} узла", ha="center", fontsize=9)
    a.set_xlim(-72, 72)
    a.set_ylim(-122, 127)
    a = ax[2]
    a.add_patch(Polygon(verts, fc="none", ec=NAVY, lw=1))
    ok = cap & (y < 0) & (x > 0) & (x < -y / np.sqrt(3))
    a.add_patch(Polygon([[0, 0], verts[5], [0, -w / 2]], fc="#fde2d0", ec=ORANGE, lw=0.8))
    a.scatter(x[cap], y[cap], s=0.7, lw=0, c=np.where(ok[cap], ORANGE, "#63859b"))
    for X, Y in verts:
        a.plot([0, X], [0, Y], lw=0.9, c=NAVY)
    a.text(0, 77, "Торец", ha="center", weight="bold", fontsize=11)
    a.text(0, -80, f"6 × 578 = {sum(cap)} узлов", ha="center", fontsize=9)
    a.set_xlim(-76, 76)
    a.set_ylim(-94, 94)
    fig.subplots_adjust(wspace=0.05, left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, folder, "mesh")


def grid(ax):
    ax.grid(axis="y", lw=0.7, color=LIGHT)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, pad=4)


def convergence_plot(folder, data):
    import csv
    from .report import read

    with (data / "rows.csv").open() as f:
        rows = list(csv.DictReader(f))
    _, curves = read(data)
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.55), gridspec_kw=dict(width_ratios=[1, 1.3]))
    a = ax[0]
    grid(a)
    for name, color, marker, degree in [
        ("Весь блок", TEAL, "o", 1),
        ("Строки l = 90", ORANGE, "s", 90),
        ("Строки l = 10", BLUE, "^", 10),
    ]:
        points = {}
        for d in rows:
            l, r, t = map(int, (d["L"], d["nr"], d["nt"]))
            if int(d.get("ka", 80)) != 80 or int(d["l"]) != degree:
                continue
            if (l <= 242 and (r, t) != (256, 768)) or (l >= 264 and t < 4 * l):
                continue
            if t == 1536 and l == 320:
                continue
            points[l] = float(d["relative_rows" if degree != 1 else "common_error"]) * 100
        x, y = np.array(sorted(points.items())).T
        a.plot(x, y, label=name, c=color, marker=marker, ms=4, lw=1.6)
    a.set_title("T-матрица, блок s0p0", pad=10, fontsize=12)
    a.set_ylabel("Разность по норме Фробениуса, %")
    a.set_xlabel("Порядок L в IITM")
    a.set_xticks([147, 184, 224, 264, 320] + ([384] if x.max() >= 384 else []))
    a.set_xlim(140, max(328, x.max() + 6))
    a.set_ylim(0, None)
    a.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=NAVY)
    a = ax[1]
    grid(a)
    theta = np.linspace(0, 180, 1801)
    for k, color, title, ls in [
        ("iitm80", ORANGE, "IITM, L = 147", "-"),
        ("iitm80_L242", BLUE, "IITM, L = 242", "--"),
        ("iitm80_L320fine", "#6e508e", "IITM, L = 320", "-"),
        ("dense80", TEAL, "Нюстрём, 46 848 узлов", ":"),
    ]:
        if k not in curves:
            continue
        y = curves[k]
        a.plot(
            theta, y[:, 5] / y[:, 0], ls=ls, c=color, lw=1.65 if k != "dense80" else 2.4, label=title
        )
    a.set_title("Область обратного рассеяния", pad=10, fontsize=12)
    a.set_xlim(135, 180)
    a.set_xticks([135, 145, 155, 165, 175, 180])
    a.set_xlabel("Угол рассеяния, градусы")
    a.set_ylabel(r"$M_{44}/M_{11}$")
    v = np.hstack(
        [curves[k][1350:, 5] / curves[k][1350:, 0] for k in ("iitm80", "iitm80_L242", "dense80")]
    )
    delta = v.max() - v.min()
    a.set_ylim(v.min() - 0.08 * delta, v.max() + 0.43 * delta)
    a.legend(
        frameon=False, fontsize=8.5, ncol=2, columnspacing=0.8, loc="upper center", labelcolor=NAVY
    )
    fig.subplots_adjust(left=0.085, right=0.995, wspace=0.31, bottom=0.19, top=0.88)
    save(fig, folder, "convergence")


def speed_plot(folder, data, series):
    from .report import timings

    rows = [r for r in timings(data) if r["series"] == series]
    if not rows:
        raise ValueError(f"no timing series {series}")
    fig, axes = plt.subplots(1, len(rows), figsize=(10, 2.4), squeeze=False)
    for i, r in enumerate(rows):
        a = axes[0, i]
        values = [r[x + "_wall_s"] for x in ("iitm", "surface", "angular")]
        a.barh([2, 1, 0], values, height=0.55, color=[ORANGE, TEAL, BLUE])
        a.set_yticks([2, 1, 0], ["IITM", "Нюстрём", "Без записи T"])
        a.set_title(f"ka = {r['ka']}", fontsize=12)
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        a.set_xlabel("Секунды")
        a.set_xlim(0, 1.26 * max(values))
        a.grid(axis="x", lw=0.7, color=LIGHT)
        a.set_axisbelow(True)
        for h, x in enumerate(values):
            a.text(
                x + max(values) * 0.025,
                2 - h,
                f"{x:.2f}".replace(".", ","),
                va="center",
                weight="bold",
                fontsize=10,
            )
    fig.subplots_adjust(wspace=0.48)
    save(fig, folder, "speed")


def grid_plot(folder, data):
    from .report import read

    cases, curves = read(data)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for k, a in zip((80, 100), ax):
        trial = curves[f"fast{k}"]
        refkey = (
            ("precise80y" if "precise80y" in curves else "precise80x") if k == 80 else "precise100x"
        )
        if refkey not in curves:
            refkey = f"dense{k}"
        ref = curves[refkey]
        for c, title, color in [
            (0, r"$M_{11}$", TEAL),
            (2, r"$M_{22}$", BLUE),
            (5, r"$M_{44}$", ORANGE),
        ]:
            theta = np.linspace(0, 180, 1801)
            y = 100 * (trial[:, c] - ref[:, c]) / ref[:, 0]
            a.plot(theta, y, c=color, label=title, lw=1.25)
        grid(a)
        a.axhline(0, color=NAVY, lw=0.55)
        a.set_title(
            f"ka = {k}    ·    {cases[refkey]['params']['points']:,} узлов для сверки".replace(
                ",", " "
            ),
            fontsize=11,
        )
        a.set_xlim(0, 180)
        a.set_xticks([0, 30, 60, 90, 120, 150, 180])
        a.set_xlabel("Угол рассеяния, градусы")
        a.set_ylabel(r"$100\,\Delta M_{ij}/M_{11}^{\rm ref}$, %")
        a.legend(
            frameon=False, loc="upper left", ncol=3, fontsize=9, columnspacing=1.0, labelcolor=NAVY
        )
    fig.subplots_adjust(wspace=0.32)
    save(fig, folder, "grid")


def resource_plot(folder, data):
    from .report import scaling

    measured = [
        v
        for v in scaling(data)
        if v["series"] in {"scale", "scale_split", "scale_stream", "scale_block", "scale_limit"}
        and v["preset"] == "fast"
        and v["step"] == 2.30
    ]
    measured.sort(key=lambda r: r["ka"])
    points = np.array([v["ka"] for v in measured])
    times = np.array([v["wall_s"] for v in measured])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.0))
    for a in ax:
        grid(a)
        a.set_yscale("log")
        a.set_xlim(74, points[-1] + 8)
        a.set_xticks(np.arange(80, points[-1] + 1, 40))
        a.set_xlabel(r"Размер $ka$")
        a.tick_params(which="minor", left=False)
    ax[0].plot(points, times, color=BLUE, marker="o", ms=5)
    ax[0].set_title("Время с усреднением, с")
    yt = [v for v in [3, 10, 30, 100, 300, 1000, 3000, 10000, 30000] if v < max(times) * 1.5]
    ax[0].set_yticks(yt, labels=[str(v) for v in yt])
    ax[0].set_ylim(2, max(times) * 2)
    ax[1].set_title("Занятая память, ГиБ")
    for field, name, color, marker in [
        ("gpu_gib", "Видеокарта", TEAL, "s"),
        ("rss_gib", "ОЗУ процесса", ORANGE, "o"),
    ]:
        ax[1].plot(points, [v[field] for v in measured], color=color, marker=marker, ms=4.5, label=name)
    yt = [0.5, 1, 2, 4, 8, 16, 32, 64]
    ax[1].set_yticks(yt, labels=["0,5"] + [str(v) for v in yt[1:]])
    ax[1].set_ylim(0.43, 68)
    ax[1].legend(frameon=False, loc="upper left", labelcolor=NAVY, fontsize=9)
    fig.subplots_adjust(wspace=0.24)
    save(fig, folder, "resources")


def polarization_plot(folder, data):
    """Signed changes, binned by degree. Each map sums to ΔM44/M11."""
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
    from .report import read

    _, curves = read(data)
    colors = LinearSegmentedColormap.from_list(
        "contribution", ["#a33712", "#e7a572", "#fbfcfd", "#85c9ca", "#005757"], N=257
    )
    norm = SymLogNorm(linthresh=0.005, vmin=-0.5, vmax=0.5)
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.4), sharey=True)
    for k, peak, offset in [(80, 1508, 0), (100, 1546, 2)]:
        with np.load(data / f"modes{k}_pair.npz", allow_pickle=False) as archive:
            coef = archive["data"]
            names = archive["labels"].tolist()
        n, l = np.indices(coef.shape[:2])
        bins = np.arange(31) / 20
        indices = np.maximum(0, ((n - 1) * 20) // k), np.maximum(0, ((l - 1) * 20) // k)
        for j, angle in enumerate([peak, 1800]):
            ax = axes[offset + j]
            component = coef[:, :, names.index(f"M44_{j}")]
            z = 100.0 * component / curves[f"modes{k}"][angle, 0]
            matrix = np.zeros((30, 30))
            np.add.at(matrix, indices, z)
            actual = 100.0 * (curves[f"fast{k}"][angle, 5] - curves[f"modes{k}"][angle, 5])
            np.testing.assert_allclose(matrix.sum(), actual / curves[f"modes{k}"][angle, 0], atol=4e-5)
            mesh = ax.pcolormesh(bins, bins, matrix, cmap=colors, norm=norm, rasterized=True)
            ax.set_aspect("equal")
            ax.set_title(f"ka = {k} · {angle / 10:g}°".replace(".", ","), fontsize=11, pad=9)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_ticks([0, 0.5, 1, 1.5], labels=["0", "0,5", "1", "1,5"])
            ax.tick_params(length=2.5, labelsize=9)
            ax.set_xlabel(r"Вход $l/(ka)$")
            if offset + j == 0:
                ax.set_ylabel(r"Выход $n/(ka)$")
            ax.text(
                0.05,
                1.30,
                f"{matrix.sum():+.2f} %".replace(".", ","),
                fontsize=10,
                color=NAVY,
                weight="bold",
                bbox=dict(facecolor="white", alpha=0.92, edgecolor="none", pad=2),
            )
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.31, top=0.93, wspace=0.14)
    bar = fig.colorbar(
        mesh,
        cax=fig.add_axes((0.20, 0.135, 0.63, 0.039)),
        orientation="horizontal",
        extend="both",
        ticks=[-0.5, -0.05, -0.005, 0, 0.005, 0.05, 0.5],
    )
    bar.set_ticklabels(["−0,5", "−0,05", "−0,005", "0", "0,005", "0,05", "0,5"])
    bar.ax.tick_params(labelsize=9, length=3)
    bar.ax.set_xlabel(r"Вклад группы в $100\,\Delta M_{44}/M_{11}^{\rm IITM}$")
    save(fig, folder, "polarization")


def d6h_resources(folder, series):
    """Distinguish local measured exponents from the operation count of dense LU."""
    from matplotlib.ticker import FixedLocator, LogFormatterMathtext, LogLocator, NullFormatter

    with series.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    def power(task, field):
        samples = sorted((int(r["ka"]), float(r[field])) for r in rows
                         if r["task"] == task and r["profile"] == "block-lu"
                         and 100 <= int(r["ka"]) <= 200)
        if [k for k, _ in samples] != [100, 120, 150, 175, 200]:
            raise ValueError("D6h fit requires the five block-LU measurements at ka=100…200")
        k, values = np.asarray(samples).T
        exponent = np.polyfit(np.log(k / 100), np.log(values), 1)[0]
        return r"$(ka)^{" + f"{exponent:.2f}".replace(".", "{,}") + "}$"

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.subplots_adjust(hspace=.55, wspace=.21, top=.79, bottom=.18, left=.08, right=.97)
    fig.text(.08, .97, "Полый столбик SciIce   ·   μ = 0,8", fontsize=16, weight="bold", va="top")
    fig.text(.08, .92, "Ryzen 9 7950X   +   RTX 3090 Ti     /     standard     /     FP32", va="top")
    fig.text(.97, .899, "Обе оси логарифмические", ha="right", fontsize=10)
    fields = [("wall_s", "Полное время, с"), ("rss_gib", "ОЗУ, ГиБ"),
              ("vram_gib", "Видеопамять, ГиБ"), ("ssd_peak_gib", "Место на SSD, ГиБ")]
    x = sorted({int(row["ka"]) for row in rows})
    for ax, (field, title) in zip(axes.flat, fields):
        ax.set_title(title, fontsize=13, loc="left", pad=27)
        ax.set(xscale="log", yscale="log", xlim=(x[0] / 1.06, x[-1] * 1.06))
        if field in ("wall_s", "ssd_peak_gib"):
            ax.text(0, 1.045, r"Замеры $100\leq ka\leq 200$", transform=ax.transAxes)
            ax.text(.41, 1.045, r"$\propto$ " + power("tmatrix", field),
                    transform=ax.transAxes, color=BLUE, fontsize=11)
            fixed = r"$\propto$ " + power("fixed", field) if field == "wall_s" else "≈ 1,07 МиБ"
            ax.text(.74, 1.045, fixed, transform=ax.transAxes, color=ORANGE, fontsize=11)
        else:
            note = (r"При $ka=200$ в ОЗУ перенесено 16,26 ГиБ блоков LU"
                    if field == "rss_gib" else "Объём кэша LU ограничен памятью карты")
            ax.text(0, 1.045, note, transform=ax.transAxes)
        for task, label, color, marker in [
            ("tmatrix", "T-матрица с записью", BLUE, "o"),
            ("fixed", "Одна ориентация", ORANGE, "s"),
        ]:
            samples = sorted((int(r["ka"]), float(r[field])) for r in rows
                             if r["task"] == task and float(r[field]) > 0)
            ax.plot(*zip(*samples), label=label, color=color, marker=marker, markersize=5,
                    markeredgewidth=.7, markeredgecolor="white", linewidth=2)
        ax.set_axisbelow(True)
        ax.grid(which="major", color=LIGHT, linewidth=.8)
        ax.grid(axis="y", which="minor", color=LIGHT, linewidth=.55, alpha=.55)
        ax.xaxis.set_major_locator(FixedLocator([n for n in (10, 20, 40, 60, 100, 150, 200, 250, 300)
                                                if n in x]))
        ax.xaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_major_locator(LogLocator(numticks=10))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.yaxis.set_minor_locator(LogLocator(subs=(2, 5), numticks=30))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="minor", length=0)
        ax.margins(y=.10)
    elapsed_guides(axes[0, 0], label_x=.024)
    for ax in axes[1]:
        ax.set_xlabel("Размерный параметр $ka$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.98, .986), frameon=False, fontsize=11, ncol=2)
    fig.text(.08, .055, r"Неизвестные   $N = O((ka)^2)$", fontsize=11)
    fig.text(.36, .055, r"Плотная LU-факторизация   $O(N^3) = O((ka)^6)$", fontsize=11)
    fig.text(.735, .055, r"Хранение факторов   $O((ka)^4)$", fontsize=11)
    save(fig, folder, "d6h-resources")


def d6h_krylov(folder, series):
    """Compare two complete fixed-incidence calls on identical panel grids."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    with series.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = {int(r["ka"]): r for r in rows if r["variant"] == "default"}
    # Show the measured low-memory configuration separately from the default.
    for r in rows:
        if r["variant"] == "compact-tensor" and int(r["ka"]) == 300:
            selected[300] = r
    sizes = np.array(sorted(selected))

    def values(field):
        return np.array([float(selected[k][field]) for k in sizes])

    def number(x, _=None):
        return f"{x:g}".replace(".", ",")

    fig, grid = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.subplots_adjust(left=.085, right=.97, top=.79, bottom=.158, wspace=.25, hspace=.51)
    fig.text(.085, .943, "Одна ориентация полого столбика", fontsize=19, weight="bold")
    fig.text(.085, .898, "SciIce   ·   μ = 0,8   ·   n = 1,3116   ·   λ = 0,532 мкм   ·   падение 60° и 15°"
             "   ·   две поляризации   ·   1 801 угол", fontsize=10)
    legend = dict(frameon=True, edgecolor="#afc6ce", facecolor="white", framealpha=1, fontsize=9)
    for a in grid.flat:
        a.set(xscale="log", yscale="log", xlim=(sizes[0] / 1.055, sizes[-1] * 1.065))
        a.grid(which="major", color=LIGHT, lw=.7)
        a.set_axisbelow(True)
        ticks = [k for k in sizes if k != 90 or 80 not in sizes or 100 not in sizes]
        a.xaxis.set_major_locator(FixedLocator(ticks))
        a.xaxis.set_major_formatter(FuncFormatter(number))
        a.yaxis.set_major_formatter(FuncFormatter(number))
        a.xaxis.set_minor_locator(NullLocator())
        a.yaxis.set_minor_locator(NullLocator())
        a.tick_params(labelsize=9)
    for a, key, title in ((grid[0, 0], "wall_s", "Полное время, с"),
                          (grid[1, 0], "vram_gib", "Пик видеопамяти, ГиБ"),
                          (grid[1, 1], "rss_gib", "Пик оперативной памяти, ГиБ")):
        a.set_title(title, fontsize=13, loc="left", pad=10)
        for field, name, color, marker in (("lu_" + key, "LU", BLUE, "s"),
                                            (key, "GMRES + pFFT", TEAL, "o")):
            y = values(field)
            end = len(sizes) - int(sizes[-1] == 300 and field == key)
            a.plot(sizes[:end], y[:end], color=color, marker=marker, ms=5, label=name)
            if end < len(sizes):
                a.plot(sizes[end:], y[end:], color=color, marker="D", ms=6, ls="none")
        a.margins(y=.10)
        if key != "wall_s":
            a.set_yticks([.3, .5, 1, 2, 5, 10, 20, 40])
            a.set_ylim(.22, 52)
    elapsed_guides(grid[0, 0], label_x=.024)
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.98, .986), ncol=2, **legend)
    error = grid[0, 1]
    error.set_title("Расхождение с LU, % от местного $M_{11}$", fontsize=13, loc="left", pad=10)
    for field, name, color, marker in (("max_pct", "Максимум по углам и элементам", ORANGE, "o"),
                                       ("m11_back_pct", r"$M_{11}(180°)$", NAVY, "s")):
        end = len(sizes) - int(sizes[-1] == 300)
        y = values(field)
        error.plot(sizes[:end], y[:end], color=color, marker=marker, ms=5, label=name)
        if end < len(sizes):
            error.plot(sizes[end:], y[end:], color=color, marker="D", ms=6, ls="none")
    error.set_ylim(min(.0002, min(values("m11_back_pct")) * .65), max(2, 1.4*max(values("max_pct"))))
    error.set_yticks([.001, .01, .1, 1.])
    error.legend(loc="upper left", **legend)
    for a in grid[1]:
        a.set_xlabel("Размерный параметр $ka$")
    last = sizes[-1]
    summary = "     ·     ".join(f"ka = {k}     {float(selected[k]['speedup']):.2f}×".replace(".", ",")
                                for k in sizes if k >= 200)
    fig.text(.085, .068, "Отношение времени LU к GMRES      " + summary, weight="bold", fontsize=11)
    note = "    Ромб при ka = 300 обозначает режим compact-tensor." if last == 300 else ""
    fig.text(.085, .027, "RTX 3090 Ti   ·   standard   ·   обе оси логарифмические."
             "    Сравнение на общей сетке." + note, fontsize=9.5)
    save(fig, folder, "d6h-fixed-krylov")


def d6h_adda(folder, series):
    """Whole calls for an identical scattering plane, plus the small-size crossover."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    with series.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {key: np.array([float(r[key]) for r in rows]) for key in
            ("ka", "bem_auto_s", "bem_cuda_s", "adda_s", "adda_matvecs", "bem_cuda_q25_s", "bem_cuda_q75_s",
             "adda_q25_s", "adda_q75_s", "adda_over_cuda")}
    size = data["ka"]
    mask = (size >= 10) & (size <= 35)
    zoom = (size >= 8) & (size <= 10)

    def decimal(x, digits=2):
        return f"{x:.{digits}f}".replace(".", ",")

    def tick(x, _):
        return f"{x:g}".replace(".", ",")

    fig = plt.figure(figsize=(12, 8.5))
    fig.text(.072, .94, "BEM и ADDA-CUDA при одном направлении падения", weight="bold", fontsize=19)
    fig.text(.072, .893, "Полый столбик SciIce   ·   μ = 0,8   ·   n = 1,3116   ·   λ = 0,532 мкм"
             "   ·   падение 60° и 15°   ·   обе поляризации   ·   181 угол", fontsize=10)
    main = fig.add_axes([.078, .40, .493, .385])
    near = fig.add_axes([.661, .40, .297, .385])
    main.set(xscale="log", yscale="log", xlim=(.93, size.max()*1.08))
    main.xaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 35]))
    main.xaxis.set_minor_locator(NullLocator())
    main.set_title("Полное время, с", loc="left", fontsize=13, pad=11)
    near.set_title("Сравнение на GPU, с", loc="left", fontsize=13, pad=11)
    near.set(xticks=size[zoom], xlim=(7.72, 10.28))
    for ax in (main, near):
        ax.set_axisbelow(True)
        ax.grid(which="major", color=LIGHT, lw=.7)
        ax.set_xlabel("Размерный параметр $ka$")
        ax.xaxis.set_major_formatter(FuncFormatter(tick))
        ax.yaxis.set_major_formatter(FuncFormatter(tick))

    methods = [("adda", "ADDA-CUDA", ORANGE, "s"), ("bem_cuda", "BEM на GPU", BLUE, "o"),
               ("bem_auto", "BEM с автовыбором", TEAL, "^")]
    for key, label, color, marker in methods:
        vals = data[key + "_s"]
        slope = np.polyfit(np.log(size[mask]), np.log(vals[mask]), 1)[0]
        # At ka >= 25 auto and explicit CUDA are two samples of the same solver.
        use = (size <= 25) if key == "bem_auto" else np.ones(len(size), bool)
        main.plot(size[use], vals[use], marker=marker, ms=4, color=color,
                  label=f"{label}    p = {decimal(slope)}")
        if key == "bem_auto":
            continue
        err = np.abs(vals - np.stack((data[key + "_q25_s"], data[key + "_q75_s"])))
        near.errorbar(size[zoom], vals[zoom], yerr=err[:, zoom], capsize=4, color=color,
                      marker=marker, ms=6, label=label)
    for ax, pos in ((main, "upper left"), (near, "upper left")):
        ax.legend(loc=pos, frameon=True, edgecolor="#afc6ce", facecolor="white", framealpha=1,
                  fontsize=9, borderpad=.7)
    calls = np.polyfit(np.log(size[mask]), np.log(data["adda_matvecs"][mask]), 1)[0]
    q = decimal(calls).replace(",", "{,}")
    work = decimal(3 + calls).replace(",", "{,}")
    main.text(.036, .58, "ADDA-CUDA   ·   $x=ka$ от 10 до 35", fontsize=9.4, weight="bold",
              color=ORANGE, transform=main.transAxes)
    main.text(.036, .48, rf"$I_A \sim x^{{{q}}}$    ·    работа $O(x^{{{work}}}\log x)$",
              fontsize=10, color=ORANGE, transform=main.transAxes)
    main.text(.036, .38, r"BEM   ·   плотное LU   $O(x^6)$", fontsize=9.6,
              color=BLUE, transform=main.transAxes)
    elapsed_guides(main, label_x=.592)
    near.margins(y=.16)
    fig.text(.072, .292, "Отношение времени ADDA-CUDA к времени BEM на GPU", fontsize=12, weight="bold")
    highlight = np.flatnonzero(mask & (size % 5 == 0))
    for index, x in zip(highlight, np.linspace(.075, .889, len(highlight))):
        fig.text(x, .247, f"ka = {int(size[index])}", fontsize=9.5)
        fig.text(x, .198, decimal(data["adda_over_cuda"][index]) + "×", weight="bold", fontsize=14)
    fig.text(.072, .132, "BEM   ·   standard, с 25 работает на GPU."
             "     ADDA-CUDA   ·   BCGS2, FP32, 20 диполей на λ.     $I_A$ учитывает вызовы за обе поляризации.", fontsize=9.5)
    fig.text(.072, .09, "Слева обе шкалы логарифмические. Степень p получена из времени при 10 ≤ ka ≤ 35."
             " Справа медиана и центральные 50 % девяти запусков.", fontsize=9.5)
    fig.text(.072, .048, "Ryzen 9 7950X   ·   RTX 3090 Ti   ·   Включены подготовка, решение и запись."
             " Файл формы ADDA подготовлен заранее. Точность сеток различается.", fontsize=9.5)
    save(fig, folder, "d6h-fixed-adda")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--out", type=Path, default=Path("doc/figures"))
    parser.add_argument("--data", type=Path, default=Path("results/surface"))
    parser.add_argument("--series", default="idle_v2")
    parser.add_argument("--benchmarks", action="store_true")
    parser.add_argument("--scaling", action="store_true")
    parser.add_argument("--d6h-resources", type=Path, help="CSV of measured T and single-wave runs")
    parser.add_argument("--d6h-krylov", type=Path, help="CSV of fixed D6h GMRES and LU timings")
    parser.add_argument("--d6h-adda", type=Path, help="CSV of fixed D6h and ADDA-CUDA timings")
    parser.add_argument("--polarization", action="store_true")
    args = parser.parse_args()
    if args.benchmarks:
        convergence_plot(args.out, args.data)
        speed_plot(args.out, args.data, args.series)
        grid_plot(args.out, args.data)
    if args.mesh:
        mesh_plot(args.out, args.mesh)
    if args.scaling:
        resource_plot(args.out, args.data)
    if args.d6h_resources:
        d6h_resources(args.out, args.d6h_resources)
    if args.d6h_krylov:
        d6h_krylov(args.out, args.d6h_krylov)
    if args.d6h_adda:
        d6h_adda(args.out, args.d6h_adda)
    if args.polarization:
        polarization_plot(args.out, args.data)


if __name__ == "__main__":
    main()
