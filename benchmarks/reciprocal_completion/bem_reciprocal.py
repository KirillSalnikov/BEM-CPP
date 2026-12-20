"""Direct and lossless-reciprocal reduced BEM excitation suites for a real D6h ice prism.

Operator and strict residuals come from BEM-CPP, the modal convention
and SO(3) contraction from MBS-fast. This program never loads a reference T.
"""

import argparse
import hashlib
import json
import os
import resource
import socket
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.fft import dct

from checked_completion import checked
from completion import reconstruct_symmetric_unitary
from energy_probe import probe as energy_audit
from incident_solve import concentrated
from orbit_cache import OrbitCache
from support_check import guarded
from virtual_modes import column_radii

# Permit an explicit checkout location. The usual layout has BEM-CPP and
# MBS-fast alongside each other. No local usernames or machine paths.
here = Path(__file__).resolve()
root = Path(os.environ.get("BEM_ROOT", here.parents[2])).expanduser().resolve()
src = root / "scripts"
po_dir = (
    Path(os.environ.get("MBS_ROOT", root.parent / "MBS-fast")).expanduser().resolve()
    / "experiments"
    / "po_tmatrix"
)
if not (src / "tmatrix_reference.py").is_file():
    sys.exit("Set BEM_ROOT to the BEM-CPP repository root")
sys.path[:0] = [str(po_dir), str(src)]
if (po_dir / "project.py").is_file() and (po_dir / "so3.py").is_file():
    import project as po
    import so3
else:
    po = so3 = None
import tmatrix_reference as br
from build_fmm_tmatrix import receive_into, receive_message
from tmatrix_incident import SeparableFieldCache

th = np.linspace(0, 180, 1801)
C = [11, 12, 21, 22, 33, 34, 43, 44]


def grid(band):
    mu, w = np.polynomial.legendre.leggauss(band)
    phi = np.arange(2 * band) * np.pi / band
    z, q = np.meshgrid(mu, phi, indexing="ij")
    a = np.stack(
        (np.sqrt(1 - z * z) * np.cos(q), np.sqrt(1 - z * z) * np.sin(q), z), axis=-1
    ).reshape(-1, 3)
    weights = np.repeat(w, 2 * band) * np.pi / band
    _, _, et, ep = br.tangent_frame(a)
    return np.ascontiguousarray(np.hstack((a, et, ep))), weights


def sectors(order):
    """Use each D6h irreducible representation once, including m=0."""
    for key, b in order.items():
        s, _ = key
        if s in (1, 2):
            yield key, 0, None, b[:, 2]
            continue
        loc = {tuple(t): i for i, t in enumerate(b)}
        l, m, p = b.T
        for sign in (-1, 1):
            idx = np.flatnonzero((m > 0) | ((m == 0) & (1 - 2 * p == sign)))
            if len(idx) == 0:
                continue
            u = np.zeros((len(b), len(idx)))
            i = np.arange(len(idx))
            u[idx, i] = np.where(m[idx] == 0, 1.0, 2**-0.5)
            f = idx[m[idx] > 0]
            j = i[m[idx] > 0]
            mirrors = np.array([loc[l[q], -m[q], p[q]] for q in f], int)
            u[mirrors, j] = 2**-0.5 * sign * (1 - 2 * p[f])
            yield key, sign, u, p[idx]


def unpack(group, table, transforms):
    result = {k: np.zeros((len(v), len(v)), complex) for k, v in table.items()}
    for key, sign, u, p in transforms:
        v = group[key, sign]
        result[key] += v if u is None else u @ v @ u.T
    return result


def rev_gauge(s, p):
    z = s * p[:, None] * p.conj()
    z[np.diag_indices(len(z))] -= 1
    return 0.5 * z


def ids(L):
    ms = po.modes(L)
    return {(s, h): ms[:, ii].T for s, h, ii in po.groups(ms) if s <= 3}


def calc(L, tt):
    # The eight entries of a mirror-symmetric T have degree <= 2L in cos(theta).
    # DCT-I of this oversampled grid evaluates their full polynomials exactly.
    n = 2 * L + 8
    u = so3.angular_mean(
        po.modes(L), tt, np.linspace(0, 180, n + 1), 0.532, coefficient_bytes=400 << 20
    )
    c = dct(u, axis=0, type=1) / n
    c[[0, -1]] *= 0.5
    assert np.max(abs(c[2 * L + 1 :])) < np.max(abs(c)) * 1.0e-9
    return np.cos(np.deg2rad(th[:, None]) * np.arange(n + 1)) @ c


def counts(k):
    return 2 if k[0] in (1, 2) else 1


def power(b):
    return float(sum(counts(k) * np.vdot(v, v).real for k, v in b.items()))


def sub(a, b):
    return {k: v - b[k] for k, v in a.items()}


def rel(a, b):
    return 100 * np.sqrt(power(sub(a, b)) / power(b))


def meanerr(a, r):
    assert a.shape == r.shape and a.ndim == 2 and a.shape[1] == 8
    th = np.linspace(0, 180, len(a))
    w = np.sin(np.deg2rad(th))
    w[[0, -1]] = 0.0
    m = a[:, 0]
    i = r[:, 0]
    assert np.isfinite(a).all() and (m > 0).all() and (i > 0).all()
    e = (m / i - 1) * 100

    def ldr(a):
        return float((a[-1, 0] - a[-1, 3]) / (a[-1, 0] + a[-1, 3]))

    l = th >= 175
    v = abs(a / m[:, None] - r / i[:, None])
    vbar = np.mean(v, axis=0)
    vmed = np.median(v, axis=0)
    b = abs(a - r)
    maxind = np.argmax(abs(e))
    q = dict(
        d11=100 * (w @ b[:, 0]) / (w @ i),
        Merr=100 * (w @ np.linalg.norm(b, axis=1)) / (w @ np.linalg.norm(r, axis=1)),
        Dpol=vbar[1:].mean(),
        wrms=(w @ v[:, 1:].mean(axis=1)) / w.sum(),
        I0=m[0],
        I90=m[len(m) // 2],
        I180=m[-1],
        front=e[0],
        side=e[len(m) // 2],
        back=e[-1],
        med=np.median(abs(e)),
        dmax=abs(e[maxind]),
        angle=th[maxind],
        cone=100 * (w[l] @ b[l, 0]) / (w[l] @ i[l]),
        cone_mean=abs(e[l]).mean(),
        LDR=ldr(a),
        dLDR=ldr(a) - ldr(r),
        rec12=np.abs((a[:, 1] - a[:, 2]) / m).mean(),
        rec34=np.abs((a[:, 5] + a[:, 6]) / m).mean(),
        defect180=(a[-1, 0] - 2 * a[-1, 3] - a[-1, 7]) / a[-1, 0],
    )
    for j, c in enumerate(C):
        q["D" + str(c)] = vbar[j]
        q["med" + str(c)] = vmed[j]
        q["abs" + str(c)] = 100 * (w @ b[:, j]) / (w @ i)
        q["x180_" + str(c)] = a[-1, j] / m[-1]
    return q


exe = src.parent / "bin/muller_tmatrix_fmm_server"
sec = time.perf_counter
aspect = 1.6495721976846451


def show(*a):
    print(time.strftime("%T"), *a, flush=True)


@contextmanager
def worker(run, x, ref, directions, tol):
    # A stray BEM_* setting can change the shape, quadrature or preconditioner.
    inherited = {k: v for k, v in os.environ.items() if not k.startswith("BEM_")}
    env = dict(
        inherited,
        BEM_MIXED_ITERATIVE_REFINEMENT="1",
        BEM_TMATRIX_D6H_MESH="1",
        BEM_TMATRIX_PRISM_ASPECT=str(aspect),
        BEM_TMATRIX_DUFFY_ORDER="6",
        BEM_TMATRIX_RECYCLE_RANK="0",
    )
    h = hashlib.sha256(exe.read_bytes()).hexdigest()
    with (
        tempfile.TemporaryDirectory(prefix="p-fmm-") as scratch,
        tempfile.TemporaryDirectory(dir=run, prefix=".worker-") as local,
        open(run / "worker.log", "a") as log,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn,
    ):
        sock = str(Path(scratch) / "op.sock")
        data = Path(local) / "directions.bin"
        np.ascontiguousarray(directions).tofile(data)
        cmd = [
            str(exe),
            sock,
            "prism",
            str(ref),
            str(x),
            "1.3116",
            "0",
            str(data),
            str(Path(local) / "op"),
            str(tol),
            "60",
            "450",
        ]
        wall = sec()
        proc = subprocess.Popen(cmd, cwd=src.parent, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            while True:
                if proc.poll() is not None:
                    raise RuntimeError("operator exited: see " + str(log.name))
                try:
                    conn.connect(sock)
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    time.sleep(0.12)
            hello = receive_message(conn)
            if (
                not hello.get("prism_dihedral_mesh")
                or abs(hello["radius"] - 1.4409979067378553) >= 1.0e-6
            ):
                raise RuntimeError(
                    "The D6h mesh or dimensions differ from those required by the basis"
                )
            pts = np.empty((hello["rhs_points"], 3))
            receive_into(conn, pts)
            hello.update(binary_sha256=h, operator_s=sec() - wall)
            (run / "hello.json").write_text(json.dumps(hello, indent=2))
            show("ready", len(pts), hello["radius"], hello["operator_s"])

            def action(b):
                assert b.shape == (2, len(pts) * 6) and b.flags.c_contiguous
                out = np.empty((2, len(directions), 3), complex)
                conn.sendall(struct.pack("=i", 1))
                conn.sendall(memoryview(b).cast("B"))
                status = receive_message(conn)
                receive_into(conn, out)
                res = np.array([status["strict_residual_x"], status["strict_residual_y"]])
                if not (np.isfinite(out).all() and (res >= 0).all() and (res <= tol).all()):
                    (run / "rejected.json").write_text(json.dumps(status, indent=2))
                    raise ArithmeticError("failed strict residual check")
                return out, status

            yield pts, action
            conn.sendall(struct.pack("=i", 0))
            conn.close()
            if proc.wait() != 0:
                raise RuntimeError("worker shutdown")
        finally:
            conn.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait()


class Pack:
    def __init__(self, x, L, g, w, positions, cache_gib, fold_incident=False):
        self.x = x
        self.L = L
        self.g = g
        self.w = w
        self.tbl = ids(L)
        self.trans = list(sectors(self.tbl))
        self.keys = {}
        self.rhs = {}
        self.left = {}
        self.width = len(positions) * 6
        self.fold = OrbitCache(positions) if fold_incident else None
        if self.fold is not None:
            positions = self.fold.reps
            show(
                "C6h nodes",
                len(positions),
                "of",
                self.width // 6,
                "geometry error",
                self.fold.error,
            )
        nlong = len(positions) * 6
        self.compact = nlong
        need = sum(len(p) for key, sign, u, p in self.trans) * nlong * 16
        show("resident regular field GiB", round(need / 2**30, 3))
        avail = (
            int(
                next(
                    z
                    for z in Path("/proc/meminfo").read_text().splitlines()
                    if z.startswith("MemAvailable")
                ).split()[1]
            )
            * 1024
        )
        total = sum(len(p) for key, sign, u, p in self.trans)
        proj = 2 * len(g) * total * 16
        reserve = (
            5 * 2**30
            + proj
            + max(len(v) for v in self.tbl.values()) * len(g) * 16 * 15
            + nlong * 16 * 16
            + (16 * (12 * nlong + 5 * self.width) if self.fold is not None else 0)
        )
        if reserve > avail:
            raise MemoryError("insufficient free RAM for angular projection")
        self.cache = SeparableFieldCache(positions, x)
        self.stream = need > min(avail - reserve, cache_gib * 2**30)
        self.pts = positions
        self.plans = {}
        self.temp = np.empty((len(positions), 6), complex)
        show("streaming", self.stream, "projection GiB", round(proj / 2**30, 4))
        for key, sign, u, p in self.trans:
            modes = self.tbl[key]
            q = (key, sign)
            self.keys[q] = 1j**p
            U = u if u is not None else np.eye(len(modes))
            al, m, pol = modes.T
            if self.fold is not None:
                residue, parity = key
                if not (np.all(m % 6 == residue) and np.all((al + m + pol) % 2 == parity)):
                    raise ValueError("basis does not follow the expected C6h convention")
            modal = [(pp, ll, mm) for ll, mm, pp in modes]
            # Rotate the BEM prism by -pi/6 to the IITM coordinates.
            # A plane-wave integral in regular waves has phase 4pi i^(l-p).
            # Its factor cancels the incoming part of the T basis conversion.
            phase = np.exp(1j * m * np.pi / 6)
            factor = U * phase.conj()[:, None] * (1j**p)[None, :]
            v = br.transverse_harmonic_block(g[:, :3], modal)
            coef = v * (np.repeat(w, 2)[:, None] * (phase * 1j ** (al - pol)).conj())
            self.left[q] = np.ascontiguousarray(
                -2j * x * (((-1j) ** p[:, None] * U.T) @ coef.conj().T)
            )
            self.plans[q] = [
                [(modal[j], vec[j]) for j in np.flatnonzero(vec != 0.0)] for vec in factor.T
            ]
            if not self.stream:
                self.rhs[q] = np.zeros((len(p), nlong), complex)
                for i in range(len(p)):
                    self.add_mode(self.rhs[q][i], q, i, 1.0)
        self.sizes = {k: len(v) for k, v in self.keys.items()}
        self.cache_bytes = need

    def add_mode(self, target, key, index, weight):
        for mode, coef in self.plans[key][index]:
            self.cache.fill(mode, self.temp)
            target += weight * coef * self.temp.ravel()

    def execute(
        self,
        action,
        half,
        cutoff=0.1,
        tolerance=0.01,
        count_tests=2,
        padding=1.0,
        threshold=None,
        adaptive=False,
        audit=0,
        fit="average",
    ):
        begin = sec()
        steps = []
        records = []

        def solve(probes):
            count = max(m.shape[1] for m in probes.values())
            answers = {k: np.empty_like(v) for k, v in probes.items()}
            t0 = sec()
            read = 0.0
            service = 0.0
            proj = 0.0
            nz = {k: [np.flatnonzero(c != 0) for c in u.T] for k, u in probes.items()}
            for i in range(0, count, 2):
                start = sec()
                b = np.zeros((2, self.width), complex)
                scales = {}
                for j in range(min(count - i, 2)):
                    if self.fold is not None:
                        fields = np.zeros((8, self.compact), complex)
                    for k, u in probes.items():
                        if i + j >= u.shape[1]:
                            continue
                        sel = nz[k][i + j]
                        if self.stream:
                            d = np.zeros(self.compact, complex)
                            for a in sel:
                                self.add_mode(d, k, a, u[a, i + j])
                        elif len(sel) == 1 and u[sel[0], i + j] == 1:
                            d = self.rhs[k][sel[0]]
                        elif len(sel) <= 4:
                            d = np.zeros(self.compact, complex)
                            for a in sel:
                                d += u[a, i + j] * self.rhs[k][a]
                        else:
                            d = u[:, i + j] @ self.rhs[k]
                        norm2 = np.vdot(d, d).real if self.fold is None else self.fold.norm2(d)
                        scale = np.sqrt(self.width / norm2)
                        if not np.isfinite(scale):
                            raise ArithmeticError("Zero or non-finite incident field in a sector")
                        if self.fold is None:
                            b[j] += scale * d
                        else:
                            (s, h), _ = k
                            fields[2 * s + h] += scale * d
                        scales[j, k] = scale
                    if self.fold is not None:
                        self.fold.expand(fields, b[j])
                if i + 1 == count:
                    b[1] = b[0]
                read += sec() - start
                start = sec()
                f, info = action(b)
                service += sec() - start
                records.append(info)
                start = sec()
                for j in range(min(count - i, 2)):
                    t = np.stack(
                        [np.einsum("ij,ij->i", self.g[:, z : z + 3], f[j]) for z in (3, 6)], axis=1
                    ).ravel()
                    for k, u in probes.items():
                        if (j, k) not in scales:
                            continue
                        answers[k][:, i + j] = u[:, i + j] + (self.left[k] @ t) / scales[j, k]
                proj += sec() - start
                if i == 0 or (i + 2) % 20 == 0:
                    show("packed", half, i + 2, count, "time", round(sec() - t0, 3))
            steps.append(
                dict(
                    columns=sum(m.shape[1] for m in probes.values()),
                    packed=count,
                    server_pairs=(count + 1) // 2,
                    send=read,
                    solve=service,
                    project=proj,
                )
            )
            return answers

        if half in ("cylinder", "hex"):
            sol, info = concentrated(
                solve,
                self.tbl,
                self.trans,
                column_radii(self.x),
                lossless=True,
                reciprocal=True,
                tolerance=tolerance,
                count=count_tests,
                cut=cutoff,
                model=half,
                threshold=threshold,
                adaptive=adaptive,
                fit=fit,
            )
        elif half == "support":
            modes = {}
            for key, sign, u, p in self.trans:
                v = self.tbl[key]
                modes[key, sign] = v if u is None else v[np.argmax(abs(u), axis=0)]
            sizes = (padding, 1.0, None) if padding < 1 else (padding, None)
            sol, info = guarded(
                solve,
                modes,
                column_radii(self.x),
                tolerance=tolerance,
                cut=cutoff,
                count=count_tests,
                lossless=True,
                reciprocal=True,
                padding=sizes,
                adaptive=adaptive,
                fit=fit,
            )
        elif half == "checked":
            sol, info = checked(
                solve,
                self.sizes,
                tolerance=tolerance,
                cut=cutoff,
                count=count_tests,
                lossless=True,
                reciprocal=True,
                adaptive=adaptive,
            )
        elif half:
            sol, info = reconstruct_symmetric_unitary(
                solve, self.sizes, cutoff, lossless=True, reciprocal=True
            )
        else:
            sol = solve({k: np.eye(n, dtype=complex) for k, n in self.sizes.items()})
            info = {}
        if half and audit:
            # Fresh Gaussian probes after the model is fixed. Include
            # their actual work and wall time in the benchmark.
            weights = {k: (2 if k[0][0] in (1, 2) else 1) for k in sol}
            info["audit"] = energy_audit(solve, sol, weights, p=audit, failure=0.05)
            info["audit"]["scope"] = (
                "conditional on exact linear action; excludes BEM discretization and residual"
            )
        blocks = unpack(
            {k: rev_gauge(v, self.keys[k]) for k, v in sol.items()}, self.tbl, self.trans
        )
        record = dict(
            half=half,
            steps=steps,
            packets=len(records),
            wall=sec() - begin,
            strict=max(max(r["strict_residual_x"], r["strict_residual_y"]) for r in records),
            meta=info,
            records=records,
        )
        return blocks, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ka", type=float, default=6)
    parser.add_argument("--ref", type=int, default=3)
    parser.add_argument(
        "--order", type=int, default=18, help="equal incident and outgoing multipole cutoff"
    )
    parser.add_argument(
        "--band", type=int, default=24, help="Gauss polar nodes, use at least order+2"
    )
    parser.add_argument(
        "--residual", type=float, default=1.0e-5, help="solver relative residual threshold"
    )
    parser.add_argument(
        "--cut", type=float, default=0.1, help="minimal singular value for inference"
    )
    parser.add_argument(
        "--test-tolerance", type=float, default=0.01, help="relative complex field check per sector"
    )
    parser.add_argument("--tests", type=int, default=2)
    parser.add_argument(
        "--fold-incident",
        action="store_true",
        help="cache regular fields on C6h orbits of surface nodes",
    )
    parser.add_argument(
        "--cache-gib", type=float, default=5, help="0 selects streamed right-hand sides"
    )
    parser.add_argument(
        "--mode",
        choices=(
            "direct",
            "paired",
            "checked",
            "support",
            "cylinder",
            "hex",
            "benchmark",
            "compare",
            "contrast",
        ),
        default="checked",
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True, help="a new output directory")
    parser.add_argument("--no-mean", action="store_true", help="skip SO(3) averaging")
    parser.add_argument(
        "--support-padding",
        type=float,
        default=1.0,
        help="evanescent padding in Airy units, only in support or compare",
    )
    parser.add_argument(
        "--surface-cut",
        type=float,
        help="threshold on dimensionless tangential-field Gram eigenvalues; default 0.03 (cylinder), 0.01 (hex)",
    )
    parser.add_argument(
        "--adaptive-cut",
        action="store_true",
        help="also screen singular values using the measured flux and symmetry defects",
    )
    parser.add_argument(
        "--candidate",
        choices=("paired", "checked", "support", "cylinder", "hex"),
        default="checked",
        help="reduced solver for --mode benchmark",
    )
    parser.add_argument(
        "--independent-probes",
        type=int,
        default=0,
        help="extra Gaussian check after each reduced solve, included in total time",
    )
    parser.add_argument(
        "--fit",
        choices=("average", "joint"),
        default="average",
        help="joint: use symmetry during the solve for the unknown block",
    )
    args = parser.parse_args()
    if args.mode != "benchmark" and args.candidate != "checked":
        parser.error("--candidate applies only to --mode benchmark")
    if not 0 <= args.independent_probes <= 128 or (
        args.independent_probes and args.mode == "direct"
    ):
        parser.error("specify 0..128 extra probes for reduced runs")
    task = args.candidate if args.mode == "benchmark" else args.mode
    if args.fit != "average" and task not in ("support", "compare", "cylinder", "hex", "contrast"):
        parser.error("--fit joint needs a support, cylinder or hex scheme")
    if args.adaptive_cut and task in ("direct", "paired"):
        parser.error("adaptive screening requires a guarded reduced solver")
    if args.surface_cut is not None and (
        not 0 < args.surface_cut < 1 or task not in ("cylinder", "hex")
    ):
        parser.error("Use --surface-cut between zero and one with --mode cylinder or hex")
    if task not in ("support", "compare") and args.support_padding != 1:
        parser.error("Use --support-padding with --mode support or compare")
    x, r, L, b = args.ka, args.ref, args.order, args.band
    if not (
        0 < x < 1e4
        and 0 <= r <= 9
        and 4 <= L <= 96
        and L + 2 <= b <= 192
        and 0 < args.residual < 1
        and 0 < args.test_tolerance < 1
        and 0 < args.cut <= 1
        and args.tests >= 1
        and 0 <= args.cache_gib < 1.0e4
        and 0 < args.rounds <= 100
        and 0 <= args.support_padding <= 6
    ):
        parser.error(
            "Invalid parameter or out of demonstration range. Check order, band and tolerances."
        )
    if po is None:
        parser.error("Set MBS_ROOT to the MBS-fast repository root for the angular basis")
    if not exe.is_file():
        parser.error("First build " + str(exe))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = sec()
    g, w = grid(b)
    seq = ["direct", args.candidate] if args.mode == "benchmark" else [args.mode]
    if args.mode == "compare":
        seq = ["direct", "checked", "support"]
    if args.mode == "contrast":
        seq = ["direct", "checked", "cylinder", "hex"]
    samples = {k: [] for k in seq}
    blocks = {}
    stats = dict(
        config=vars(args) | dict(out=str(out)),
        n_real=1.3116,
        aspect=aspect,
        H_over_D_vertex=1 / 0.7,
        wavelength_um=0.532,
        mesh="prism D6h",
    )
    with worker(out, x, r, g[:, :3], args.residual) as (pos, action):
        builder = Pack(x, L, g, w, pos, args.cache_gib, args.fold_incident)
        prep = sec() - t0
        stats.update(
            setup=prep,
            stream=builder.stream,
            nodes=builder.width // 6,
            unique_nodes=builder.compact // 6,
            cache_bytes=builder.cache_bytes if not builder.stream else 0,
            orbit_error=builder.fold.error if builder.fold is not None else None,
        )
        show("setup", round(prep, 3))
        for it in range(args.rounds):
            for mode in seq[:: 1 if it % 2 == 0 else -1]:
                y, log = builder.execute(
                    action,
                    {"direct": False, "paired": True}.get(mode, mode),
                    args.cut,
                    args.test_tolerance,
                    args.tests,
                    args.support_padding,
                    args.surface_cut,
                    args.adaptive_cut,
                    args.independent_probes,
                    args.fit,
                )
                show(mode, it, log["packets"], round(log["wall"], 4), log["strict"])
                (out / f"{mode}{it}.json").write_text(json.dumps(log, indent=2))
                blocks[mode] = y
                samples[mode].append(log["wall"])
        del builder
    stats["times"] = {
        k: dict(median_s=float(np.median(v)), with_setup_s=prep + float(np.median(v)), runs_s=v)
        for k, v in samples.items()
    }
    curves = {}
    for mode, y in blocks.items():
        dest = out if len(seq) == 1 else out / mode
        dest.mkdir(exist_ok=True)
        po.save(dest / "T.npz", po.modes(L), y)
        if not args.no_mean:
            start = sec()
            curves[mode] = calc(L, y)
            stats["times"][mode]["mean_s"] = sec() - start
            np.savetxt(
                dest / "mueller.csv",
                np.column_stack([th, curves[mode]]),
                delimiter=",",
                header="theta_deg," + ",".join(f"M{j}" for j in C),
                comments="",
                fmt="%.15g",
            )
    for name in seq[1:]:
        a = stats["times"]["direct"]
        c = stats["times"][name]
        entry = "comparison" if name == "checked" else name + "_comparison"
        stats[entry] = dict(
            relative_T_pct=rel(blocks[name], blocks["direct"]),
            speed=a["median_s"] / c["median_s"],
            speed_with_setup=a["with_setup_s"] / c["with_setup_s"],
        )
        if curves:
            stats[entry].update(meanerr(curves[name], curves["direct"]))
        if curves:
            stats[entry]["speed_with_setup_and_mean"] = (a["with_setup_s"] + a["mean_s"]) / (
                c["with_setup_s"] + c["mean_s"]
            )
    stats["elapsed_s"] = sec() - t0
    stats["client_maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats["worker_maxrss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    show("finished", out, stats["times"])


if __name__ == "__main__":
    main()
