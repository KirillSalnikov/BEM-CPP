"""Build the offline Mueller comparison viewer from actual angular data."""

import base64
import json

import numpy as np

from .report import DIRECTORY, read
from .quadrature import interpolate
from .cases import THETA, ELEMENTS

DOC = DIRECTORY.parents[1] / "doc"


def payload(directory=DIRECTORY):
    meta, curves = read(directory)
    pairs = []
    data = {}

    def add(group, title, left, right):
        if left not in curves or right not in curves:
            return
        if meta[left]["ka"] != meta[right]["ka"] or curves[left].shape != curves[right].shape:
            raise ValueError(f"{left} and {right} are incompatible")
        for key in (left, right):
            if key not in data:
                desc = meta[key]
                values = np.ascontiguousarray(curves[key], dtype="<f8")
                data[key] = dict(
                    solver=desc["solver"],
                    parameters=desc["params"],
                    csca=desc.get("csca"),
                    values=base64.b64encode(values.tobytes()).decode("ascii"),
                )
        pairs.append(dict(group=group, title=title, ka=meta[left]["ka"], a=left, b=right))

    ref = np.loadtxt(directory.parent / "reference/mbs_ka80.csv", delimiter=",", skiprows=1)
    with np.load(directory / "curves.npz") as archive:
        curves["pilot80"] = ref[:, 1:]
        meta["pilot80"] = dict(ka=80, solver="mbs", params={})
        curves["sample80"] = interpolate(archive["fast80_lobatto"], ref[:, 0])
        meta["sample80"] = meta["fast80"]
    for k in (80, 100):
        g = f"IITM · ka = {k}"
        add(g, "Быстрая сетка и ускоренный IITM", f"fast{k}", f"iitm{k}")
        add(g, "Одинаковый полный набор мод", f"large_prism{k}", f"large_iitm{k}")
        if k == 80:
            add(g, "Таблица IITM из GitHub", "fast80", "published80")
            for name in ("202", "242", "320", "320fine"):
                b = f"iitm80_L{name}"
                if b not in meta:
                    continue
                args = meta[b]["params"]
                label = f"IITM при L = {args.get('order', args.get('L'))}, Nθ = {args['nt']}"
                add(g, label, "fast80", b)
            add(g, "Влияние Nθ при L = 320", "iitm80_L320", "iitm80_L320fine")
            add(g, "Обе сетки сгущены", "precise80y", "iitm80_L320fine")
        else:
            add(g, "IITM при L = 352, Nθ = 1408", "fast100", "modes100L352")
            add(g, "Обе сетки сгущены", "precise100x", "modes100L352")
        for label in sorted(curves):
            if label.startswith(f"modes{k}L") and label != "modes100L352":
                p = meta[label]["params"]
                add(g, f"IITM при L = {p['order']}, Nθ = {p['nt']}", f"fast{k}", label)
        g = f"Изменение одного параметра IITM · ka = {k}"
        add(g, "Отключение ускорений по слоям", f"ctrl{k}plain", f"iitm{k}")
        add(g, "Больше полярных узлов", f"ctrl{k}polar", f"iitm{k}")
        add(g, "Вдвое больше радиальных слоёв", f"ctrl{k}radial", f"ctrl{k}polar")
        add(
            g,
            "Повышение внутреннего порядка",
            {80: "iitm80_L320fine", 100: "modes100L352"}[k],
            f"ctrl{k}polar",
        )
    for k in (80, 100):
        group = "Усреднение одной T-матрицы"
        add(group, f"ka = {k} · все моды", f"gauss_full{k}", f"large_iitm{k}")
        add(group, f"ka = {k} · сокращённый порядок", f"gauss_iitm{k}", f"iitm{k}")
    for k in (20, 25, 30, 35, 40):
        add("BEM-CPP · готовые таблицы", f"ka = {k} · совпадающий порядок L", f"prism{k}", f"bem{k}")
        for name in sorted(
            (s for s in curves if s.startswith(f"iitm{k}L")),
            key=lambda s: meta[s]["params"]["order"],
        ):
            order = meta[name]["params"]["order"]
            g = f"Контроль с BEM-CPP · ka = {k}"
            add(g, f"IITM при L = {order} и BEM-CPP", name, f"bem{k}")
            add(g, f"Поверхность и IITM при L = {order}", f"prism{k}", name)
    add("MBS-fast · ka = 80", "Пилотная таблица, 65 углов", "sample80", "pilot80")
    for k in (80, 100):
        add(
            "Сгущение поверхности",
            f"ka = {k} · от fast до самой густой сетки",
            f"fast{k}",
            {80: "precise80y", 100: "precise100x"}[k],
        )
    for k in (85, 90, 95, 100, 105, 110, 120, 140, 160, 180, 200, 220, 240, 250, 301):
        add("Сгущение поверхности", f"ka = {k} · fast и standard", f"fast{k}", f"standard{k}")
        add("Сгущение поверхности", f"ka = {k} · проверка меньшего шага", f"fast{k}", f"refine{k}")
    for k in (80, 100):
        add("Угловое усечение", f"ka = {k} · увеличение L и |m|", f"dense{k}", f"extended{k}")
        for t in (1, 3):
            add(
                "Восстановление по взаимности",
                f"ka = {k} · порог 0,{t}",
                f"guard{t}_{k}",
                f"control{k}",
            )
    for step in (240, 245, 250, 270):
        value = f"{step / 100:.2f}".replace(".", ",")
        add("Грубые сетки · ka = 80", f"Шаг {value} и шаг 1,65", f"step{step}", "dense80")
    return dict(
        elements=ELEMENTS,
        pairs=pairs,
        data=data,
        theta=np.round(THETA, 1).tolist(),
        pilot=ref[:, 0].tolist(),
    )


def main():
    raw = json.dumps(payload(), allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    common = (DOC / "resources.template.html").read_text()
    style = common.split("<style>")[1].split("</style>")[0]
    icon = common.split("<header>")[1].split("</svg>")[0] + "</svg>"
    source = (DOC / "accuracy.template.html").read_text()
    if "</" in raw or source.count("__DATA__") != 1:
        raise ValueError("unexpected embedding data")
    out = source.replace("__STYLE__", style).replace("__ICON__", icon).replace("__DATA__", raw)
    (DOC / "accuracy.html").write_text(out)


if __name__ == "__main__":
    main()
