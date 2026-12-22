"""Randomized, nested SO(3) quadrature and uncertainty across independent scrambles."""

import math
import numpy as np


def member_seed(seed, index):
    """Distinct reproducible scrambles by member index, stable across refinements.

    The first member also reproduces a standalone solve with the input seed.
    """
    if not 0 <= seed < 2**64 or not 0 <= index < 2**64:
        raise ValueError("invalid seed or ensemble member")
    return (seed + 0x9E3779B97F4A7C15 * index) % 2**64


def settings(rqmc, seed=0, skip=0):
    """Check the three counts before allocating directions or a native job."""
    reps, directions, rolls = rqmc
    if not all(type(v) is int for v in (reps, directions, rolls, seed, skip)):
        raise ValueError("integer RQMC sizes and seed required")
    if reps < 4 or directions < 1 or directions & (directions - 1) or not 1 <= rolls <= 100000:
        raise ValueError("RQMC needs >=4 independent replicas, 2^k rays per replica, 1..100000 rolls")
    if reps * directions > 250000 or not 0 <= seed < 2**64 or skip not in (0, directions):
        raise ValueError("RQMC needs <=250000 rays, a uint64 seed and zero or one preceding block")
    return reps, directions, rolls


def grid(rqmc, seed=0, skip=0):
    """Rows are grouped by scramble. The azimuthal rule gets a random origin per ray."""
    from scipy.stats import qmc

    reps, directions, turns = settings(rqmc, seed, skip)
    rays = np.empty((reps, directions, 4))
    for rep in range(reps):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(rep,)))
        net = qmc.Sobol(3, scramble=True, seed=rng)
        if skip:
            net.fast_forward(skip)
        u = net.random_base2(directions.bit_length() - 1)
        rays[rep, :, 0] = np.arccos(1.0 - 2.0 * u[:, 0])
        rays[rep, :, 1] = 2.0 * np.pi * u[:, 1]
        rays[rep, :, 2] = (2.0 * np.pi / turns) * u[:, 2]
    rays[:, :, 3] = 1.0 / (reps * directions)
    return rays.reshape(-1, 4), (2.0 * np.pi / turns) * np.arange(turns)


def angular_integrals(samples, theta, critical):
    """Integrate M11 at each scramble before estimating the scatter in Csca and g."""
    if len(theta) < 17 or len(theta) % 2 == 0:
        return None
    if not np.allclose(theta, np.linspace(0.0, 180.0, len(theta)), rtol=0.0, atol=1e-12):
        return None

    def integral(y):
        # Clenshaw-Curtis in cos(theta). Only even Chebyshev modes have
        # nonzero integral and both endpoint coefficients carry half weight.
        n = y.shape[-1] - 1
        a = np.fft.rfft(np.concatenate((y, y[:, -2:0:-1]), axis=1), axis=1).real / n
        a[:, [0, -1]] *= 0.5
        return 4.0 * np.pi * (a[:, ::2] / (1.0 - np.arange(0, n + 1, 2) ** 2)).sum(axis=1)

    m = samples[:, :, 0, 0]
    cos = np.cos(np.deg2rad(theta))
    csca = integral(m)
    coarse = integral(m[:, ::2]).mean()
    se = float(csca.std(ddof=1) / math.sqrt(len(m)))
    result = dict(
        quadrature="Clenshaw-Curtis in cos(theta)",
        theta_count=len(theta),
        coarse_theta_count=len(theta[::2]),
        csca_um2=float(csca.mean()),
        csca_se_um2=se,
        csca_halfwidth95_um2=critical * se,
        csca_minus_coarse_um2=float(csca.mean() - coarse),
    )
    # g is a ratio of integrals of the mean. Retain the correlation
    # between numerator and denominator when omitting whole scrambles.
    den = csca.sum() - csca
    if (den > 0.0).all():
        moment = integral(m * cos)
        g = float(moment.sum() / csca.sum())
        omit = (moment.sum() - moment) / den
        g_se = float(omit.std(ddof=0) * math.sqrt(len(m) - 1))
        result.update(g=g, g_se=g_se, g_halfwidth95=critical * g_se)
        if coarse > 0.0:
            result["g_minus_coarse"] = float(g - integral(m[:, ::2] * cos[::2]).mean() / coarse)
    if not all(math.isfinite(v) for v in result.values() if isinstance(v, float)):
        raise ArithmeticError("nonfinite angular integral")
    return result


def estimate(samples, theta):
    """Pointwise SE of the mean and approximate 95% Student intervals.

    For multiple shapes, samples[r] must be the full weighted mean at scramble r.
    Neither individual rolls, individual shapes nor correlated Sobol nodes are replicas.
    """
    from scipy.stats import t

    x = np.asarray(samples, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if (
        x.ndim != 4
        or len(x) < 4
        or x.shape[1:] != (len(theta), 4, 4)
        or theta.ndim != 1
        or not len(theta)
    ):
        raise ValueError("expected >=4 replicate Mueller arrays with one 4x4 matrix per angle")
    if not np.isfinite(theta).all() or not np.isfinite(x).all() or (x[..., 0, 0] < 0).any():
        raise ValueError("nonfinite quadrature or negative intensity")
    reps = len(x)
    mean = x.mean(axis=0)
    se = x.std(axis=0, ddof=1) / math.sqrt(reps)
    critical = float(t.ppf(0.975, reps - 1))
    half = critical * se
    if not np.isfinite(half).all() or not np.isfinite(mean).all():
        raise ArithmeticError("overflow in orientation statistics")
    info = dict(
        replicas=reps,
        confidence=0.95,
        pointwise=True,
        student_t=critical,
        source="orientation only",
        simultaneous=False,
    )
    moments = angular_integrals(x, theta, critical)
    if moments is not None:
        info["angular_integrals"] = moments
    scale = mean[:, 0, 0]
    positive = scale > 0
    info["zero_intensity_angles"] = int(np.count_nonzero(~positive))
    if positive.any():
        relative = np.full_like(half, -1.0)
        relative[positive] = 100.0 * half[positive] / scale[positive, None, None]
        h, i, j = np.unravel_index(relative.argmax(), relative.shape)
        info.update(
            max_halfwidth95_percent_m11=float(relative[h, i, j]),
            theta_deg=float(theta[h]),
            element=f"M{i + 1}{j + 1}",
        )
    idx = np.flatnonzero(theta == 180.0)
    if len(idx):
        h = idx[0]
        info["m11_back_se_um2_per_sr"] = float(se[h, 0, 0])
        info["m11_back_halfwidth95_um2_per_sr"] = float(half[h, 0, 0])
        # Delete an entire scramble, keeping covariance between M11 and M22.
        v = x[:, h, (0, 1), (0, 1)]
        omit = v.sum(axis=0) - v
        den = omit[:, 0] + omit[:, 1]
        if (den > 0).all():
            leave = (omit[:, 0] - omit[:, 1]) / den
            ldr_se = float(leave.std(ddof=0) * math.sqrt(reps - 1))
            info.update(
                ldr_method="delete-one-replica jackknife",
                ldr_se_pp=100 * ldr_se,
                ldr_halfwidth95_pp=100 * critical * ldr_se,
            )
    arrays = dict(replica_means_um2_per_sr=x, standard_error_um2_per_sr=se, halfwidth95_um2_per_sr=half)
    return mean, info, arrays


def interpolate_replicas(samples, theta):
    """Cosine interpolation before forming errors. Input samples include both poles."""
    from .quadrature import interpolate

    x = np.asarray(samples, dtype=float)
    reps, n = x.shape[:2]
    restored = np.empty((reps, len(theta), 4, 4))
    # Share the same interpolation weights among every entry and replicate.
    v = x.transpose(1, 0, 2, 3).reshape(n, reps * 16).T
    for start in range(0, len(theta), 512):
        sl = slice(start, start + 512)
        vals = interpolate(v, theta[sl])
        restored[:, sl] = vals.reshape(-1, reps, 4, 4).transpose(1, 0, 2, 3)
    return restored


def attach(result, samples):
    """Recompute all moments after any angular interpolation of individual replicas."""
    mean, info, arrays = estimate(samples, result.theta)
    result.matrix = mean
    result.orientation.update(arrays)
    result.report["orientation_error"] = info


def paired(first, reference, theta):
    """Pointwise uncertainty of the *signed* difference under common scrambles."""
    from scipy.stats import t

    a, b = np.asarray(first), np.asarray(reference)
    theta = np.asarray(theta)
    count = len(a)
    if a.shape != b.shape or a.shape != (count, len(theta), 4, 4) or count < 4:
        raise ValueError("unmatched orientation replicas")
    den = b.mean(axis=0)[:, :1, :1]
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not (den > 0).all():
        raise ValueError("invalid paired reference")
    critical = float(t.ppf(0.975, count - 1))
    se = (a - b).std(axis=0, ddof=1) / math.sqrt(count)
    relative = 100.0 * critical * se / den
    j, u, v = np.unravel_index(relative.argmax(), relative.shape)
    stats = dict(
        replicas=count,
        pointwise=True,
        simultaneous=False,
        confidence=0.95,
        quantity="signed difference of ensemble means",
        max_halfwidth95_percent_m11=float(relative[j, u, v]),
        element=f"M{u + 1}{v + 1}",
        theta_deg=float(theta[j]),
        per_element_halfwidth95_percent_m11=relative.max(axis=0).tolist(),
    )
    back = np.flatnonzero(theta == 180.0)
    if len(back):
        j = back[0]
        stats["m11_back_halfwidth95_percent"] = float(relative[j, 0, 0])

        def leave_out(x):
            z = x[:, j, (0, 1), (0, 1)]
            keep = z.sum(axis=0) - z
            norm = keep[:, 0] + keep[:, 1]
            if (norm > 0).all():
                return (keep[:, 0] - keep[:, 1]) / norm

        ldr, baseline = leave_out(a), leave_out(b)
        if ldr is not None and baseline is not None:
            err = float((ldr - baseline).std(ddof=0) * math.sqrt(count - 1))
            stats["ldr_halfwidth95_pp"] = 100 * critical * err
    return stats
