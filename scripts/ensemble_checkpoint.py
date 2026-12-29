"""Restart an interrupted equal-weight ensemble at an atomic member boundary."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from . import facets


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def locked(folder, resume):
    """Serialize member commits and the final reduction, even after a crash."""
    folder.mkdir(exist_ok=True, parents=True)
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"расчёт уже запущен в {folder}") from exc
        if any(folder.iterdir()):
            if not resume or not (folder / "ensemble.json").is_file():
                raise FileExistsError(f"нужен пустой каталог или незаконченный ансамбль, {folder}")
            if (folder / "summary.json").exists():
                raise FileExistsError(f"ансамбль уже рассчитан в {folder}")
            if any(path.is_symlink() for path in folder.iterdir()):
                raise ValueError(f"неожиданная ссылка в {folder}")
        yield
    finally:
        os.close(fd)


def manifest(args, cases, version):
    """Bind the normalized geometry, original files, angular grid, inputs and binaries."""
    binary = facets.solver_binary(
        args.device, getattr(args, "pfft", False), getattr(args, "mlfma", False)
    ).name
    files = [f"build/{binary}", "scripts/facets.py", "scripts/ensemble.py"]
    if getattr(args, "krylov", False):
        files.append("scripts/krylov.py")
    if getattr(args, "mlfma", False):
        files.append("scripts/mlfma.py")
    if args.rqmc:
        import scipy

        files.extend(["scripts/orientation.py", "scripts/quadrature.py", "scripts/bem_cli.py"])
    else:
        files.append("build/compact_so3")
    shapes = []
    streamed = False
    for i, body, options in cases:
        streamed |= bool(options.get("stream_lu") or options.get("auto_stream"))
        settings = {k: v for k, v in options.items() if k not in ("theta", "incident", "euler")}
        if args.rqmc:
            settings["radiation_angles"] = hashlib.sha256(
                np.ascontiguousarray(options["theta"], dtype="<f8").tobytes()
            ).hexdigest()
        corners = np.ascontiguousarray(body.corners, dtype="<f8")
        shapes.append(
            dict(
                shape=args.shapes[i],
                source=body.report["sha256"],
                boundary=hashlib.sha256(corners).hexdigest(),
                settings=settings,
            )
        )
    info = dict(
        version=version,
        programs={p: digest(facets.ROOT / p) for p in files},
        device=args.device,
        threads=args.threads,
        angular_threads=args.so3_threads,
        ka=args.ka,
        theta_deg=args.theta.tolist(),
        particles=shapes,
    )
    if args.rqmc:
        info.update(numpy=np.__version__, scipy=scipy.__version__, direct_angles=args.direct_angles)
    else:
        # A pinned stripe can switch the triangular algorithm. Bind the
        # launch options as well as the solver binary when resuming.
        switches = ["BEM_SO3_TILED", "BEM_SO3_NATIVE_T"]
        if streamed:
            switches.extend("BEM_STREAM_" + name for name in (
                "PIN_GIB", "REGISTER", "PREFETCH", "ASYNC_PIN", "BACK_PREFETCH",
                "GAUSS", "GAUSS_PROJECT", "GAUSS_TRI", "GAUSS_BACK",
            ))
        active = {k: os.environ[k] for k in switches if os.getenv(k) not in (None, "", "0")}
        if active:
            info["numerical_environment"] = active
    return json.dumps(info, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


class Checkpoint:
    def __init__(self, args, cases, version):
        self.base = args.out / "members"
        plan = args.out / "ensemble.json"
        data = manifest(args, cases, version)
        if plan.exists():
            if plan.read_text() != data:
                raise ValueError("изменились параметры ансамбля, формы или сборка")
        else:
            with tempfile.TemporaryDirectory(dir=args.out) as tmp:
                stage = Path(tmp) / plan.name
                stage.write_text(data)
                stage.rename(plan)
        self.base.mkdir(exist_ok=True)
        self.stamp = hashlib.sha256(data.encode()).hexdigest()
        self.done = 0
        for i, _, _ in cases:
            folder = self.base / f"{i:05d}"
            if folder.is_symlink():
                raise ValueError(f"неожиданная ссылка {folder}")
            if folder.exists():
                if i != self.done:
                    raise ValueError(f"пропуск в последовательности частиц перед {folder}")
                self.done += 1

    def checksum(self, folder, i):
        meta = digest(folder / "summary.json")
        array = digest(folder / "mueller.npz")
        return hashlib.sha256(f"{self.stamp} {i} {meta} {array}".encode()).hexdigest()

    def completed(self):
        for i in range(self.done):
            folder = self.base / f"{i:05d}"
            if (folder / "member.sha256").read_text().strip() != self.checksum(folder, i):
                raise ValueError(f"не совпала контрольная сумма частицы {folder}")
            record = json.loads((folder / "summary.json").read_text())
            with np.load(folder / "mueller.npz", allow_pickle=False) as data:
                extra = None
                if "rqmc" in record:
                    extra = dict(replica_means_um2_per_sr=data["replica_means_um2_per_sr"])
                yield (
                    i,
                    facets.Result(
                        record, data["theta_deg"], data["mueller_um2_per_sr"], orientation=extra
                    ),
                )

    def commit(self, i, result):
        target = self.base / f"{i:05d}"
        if target.exists() or i != self.done:
            raise FileExistsError(f"неожиданная позиция частицы {target}")
        with tempfile.TemporaryDirectory(dir=self.base, prefix=".member-") as tmp:
            stage = Path(tmp) / target.name
            facets.save(result, stage, csv=False)
            (stage / "member.sha256").write_text(self.checksum(stage, i) + "\n")
            stage.rename(target)
        self.done += 1
