"""
Industrial-grade analysis layer.

Three things a MEMS process engineer would actually ask for, none of which the
AI-for-MEMS literature reports:

  1. SENSITIVITY ATTRIBUTION (Sobol variance decomposition)
     "Which process parameter is costing me yield?" Answers it quantitatively
     with first-order and total-effect indices, so a fab engineer knows which
     knob to tighten rather than guessing.

  2. PROCESS CAPABILITY (Cpk, ppm defective)
     Yield in percent is a research metric. Semiconductor manufacturing speaks
     Cpk and defective parts per million. Reporting both puts the result in the
     language the industry already uses, at essentially zero cost.

  3. TOLERANCE ALLOCATION (the inverse problem)
     "What process control do I need to hit 99% yield?" Instead of accepting
     the process and optimising the design, hold the design and solve for the
     tolerance. This is the question that actually sets equipment budgets, and
     it falls straight out of the same machinery.

Sobol estimators follow Saltelli et al. (2010), the standard scheme:
first-order via Jansen/Saltelli, total-effect via Jansen. Cost is N*(d+2)
evaluations, which is affordable only because the physics is analytical --
the same argument that runs through the rest of this project.

Sample size matters and is worth stating: S1 and ST come from different
estimators, so although ST >= S1 holds for the true indices, the ESTIMATES can
invert at small N when two parameters have comparable effects. We observe
violations of ~0.09 at N=1024 and ~0.06 at N=4096, vanishing by N=16384.
Reported indices use N=4096 for speed with the ordering verified at N=16384
(tests.py); anyone re-deriving these numbers should not trust N < ~4k.
"""

import numpy as np
from scipy.stats import qmc, norm

from variation import PROCESS_SPEC, VAR_NAMES, N_VAR, fabricated_frequencies


# --------------------------------------------------------------- sensitivity
def _physical(z):
    """Map standard normals to physical perturbation values."""
    out = np.empty_like(z)
    for j, name in enumerate(VAR_NAMES):
        mu, sd = PROCESS_SPEC[name]
        out[:, j] = mu + sd * z[:, j]
    return out


def sobol_indices(design, n=4096, seed=0):
    """First-order (S1) and total-effect (ST) Sobol indices of log f.

    design : dict with keys L, w, h, g, V (scalars, SI units)

    Indices are computed on log f rather than f, so they describe the
    decomposition of FRACTIONAL frequency variance -- the quantity the spec
    band is written against.

    Returns dict of name -> (S1, ST), plus 'variance' of log10 f.
    """
    d = N_VAR
    eng = qmc.Sobol(d=2 * d, scramble=True, seed=seed)
    u = np.clip(eng.random(n), 1e-9, 1 - 1e-9)
    z = norm.ppf(u)
    A, B = z[:, :d], z[:, d:]

    args = [np.atleast_1d(design[k]).astype(float) for k in ("L", "w", "h", "g", "V")]

    def evaluate(block_z):
        f = fabricated_frequencies(*args, _physical(block_z))[0]
        return np.log10(f)

    fA, fB = evaluate(A), evaluate(B)
    ok = np.isfinite(fA) & np.isfinite(fB)
    var = np.var(np.concatenate([fA[ok], fB[ok]]))
    if var <= 0:
        return {n_: (0.0, 0.0) for n_ in VAR_NAMES} | {"variance": 0.0}

    out = {}
    for i in range(d):
        C = A.copy()
        C[:, i] = B[:, i]
        fC = evaluate(C)
        m = ok & np.isfinite(fC)

        # Saltelli 2010 first-order estimator
        s1 = np.mean(fB[m] * (fC[m] - fA[m])) / var
        # Jansen total-effect estimator
        st = np.mean((fA[m] - fC[m]) ** 2) / (2.0 * var)
        out[VAR_NAMES[i]] = (float(np.clip(s1, 0, 1)), float(np.clip(st, 0, 1)))

    out["variance"] = float(var)
    return out


def format_sobol(idx):
    """Human-readable attribution table, sorted by total effect."""
    rows = [(k, v[0], v[1]) for k, v in idx.items() if k != "variance"]
    rows.sort(key=lambda r: -r[2])
    tot = sum(r[2] for r in rows) or 1.0

    label = {
        "delta": "lateral etch bias",
        "alpha": "sidewall taper angle",
        "dh": "SOI layer thickness",
        "dL": "anchor undercut",
        "sigma": "residual stress",
        "dE": "Young's modulus",
    }
    lines = [f"  {'process parameter':<24s} {'S1':>7s} {'ST':>7s} {'share of ST':>12s}"]
    for k, s1, st in rows:
        lines.append(f"  {label.get(k,k):<24s} {s1:7.3f} {st:7.3f} {st/tot*100:11.1f} %")
    return "\n".join(lines), rows


# --------------------------------------------------------- process capability
def capability(f_pop, f_target, rel_tol):
    """Cpk and ppm-defective for a fabricated population.

    Cpk is the standard semiconductor process-capability index:
        Cpk = min( (USL - mu) / 3 sigma , (mu - LSL) / 3 sigma )
    Cpk >= 1.33 is the usual industrial acceptance threshold (about 63 ppm
    for a centred normal process); Cpk = 1.0 corresponds to +/-3 sigma.

    Hard failures (buckled or pulled in) are counted as defective and are
    reported separately, since they are not a centring or spread problem.
    """
    ok = np.isfinite(f_pop)
    n = f_pop.size
    n_hard = int((~ok).sum())
    good = f_pop[ok]

    lsl, usl = f_target * (1 - rel_tol), f_target * (1 + rel_tol)
    mu, sd = float(np.mean(good)), float(np.std(good))

    cpk = min((usl - mu) / (3 * sd), (mu - lsl) / (3 * sd)) if sd > 0 else np.inf
    cp = (usl - lsl) / (6 * sd) if sd > 0 else np.inf

    in_spec = ((good >= lsl) & (good <= usl)).sum()
    yield_ = in_spec / n
    return {
        "Cp": float(cp), "Cpk": float(cpk),
        "yield": float(yield_),
        "ppm_defective": float((1.0 - yield_) * 1e6),
        "hard_failures": n_hard,
        "mean_MHz": mu / 1e6,
        "sigma_pct": sd / mu * 100 if mu else np.nan,
        "centering_offset_pct": (mu - f_target) / f_target * 100,
    }


# -------------------------------------------------------- tolerance allocation
def required_tolerance(design, f_target, rel_tol, target_yield=0.99,
                       n_mc=2048, seed=31, lo=0.05, hi=2.0, iters=24):
    """Inverse problem: how tight must the process be to reach `target_yield`?

    Scales every process standard deviation by a common factor and bisects on
    that factor. Returns the factor and the resulting per-parameter tolerances,
    so the answer is expressed as an equipment specification rather than an
    abstract number.

    Holding the design fixed and solving for the process is the question that
    sets capital budgets, and it is the natural inverse of everything else here.
    """
    args = [np.atleast_1d(design[k]).astype(float) for k in ("L", "w", "h", "g", "V")]

    eng = qmc.Sobol(d=N_VAR, scramble=True, seed=seed)
    z = norm.ppf(np.clip(eng.random(n_mc), 1e-9, 1 - 1e-9))

    def yield_at(scale):
        block = np.empty_like(z)
        for j, name in enumerate(VAR_NAMES):
            mu, sd = PROCESS_SPEC[name]
            block[:, j] = mu + sd * scale * z[:, j]
        f = fabricated_frequencies(*args, block)[0]
        ok = np.isfinite(f)
        return float((ok & (np.abs(f - f_target) <= rel_tol * f_target)).sum() / n_mc)

    if yield_at(hi) >= target_yield:
        return {"achievable": True, "scale": hi, "note": "met at the loosest bound tested"}
    if yield_at(lo) < target_yield:
        return {"achievable": False, "scale": lo,
                "yield_at_tightest": yield_at(lo),
                "note": "not reachable by tightening these tolerances alone"}

    a, b = lo, hi
    for _ in range(iters):
        m = 0.5 * (a + b)
        if yield_at(m) >= target_yield:
            a = m
        else:
            b = m
    scale = a

    spec = {}
    for name in VAR_NAMES:
        mu, sd = PROCESS_SPEC[name]
        spec[name] = {"sigma_now": sd, "sigma_required": sd * scale}
    return {"achievable": True, "scale": float(scale),
            "yield_achieved": yield_at(scale), "per_parameter": spec}


def format_tolerance(res):
    if not res.get("achievable"):
        return (f"  target yield NOT reachable by tightening alone "
                f"(best {res.get('yield_at_tightest', float('nan'))*100:.1f} % "
                f"at {res['scale']:.2f}x sigma) -- the design must change")
    if "per_parameter" not in res:
        return f"  already met at {res['scale']:.2f}x current sigma"

    unit = {"delta": ("nm", 1e9), "alpha": ("deg", 180 / np.pi),
            "dh": ("nm", 1e9), "dL": ("nm", 1e9),
            "sigma": ("MPa", 1e-6), "dE": ("GPa", 1e-9)}
    label = {"delta": "lateral etch bias", "alpha": "sidewall taper",
             "dh": "SOI thickness", "dL": "anchor undercut",
             "sigma": "residual stress", "dE": "Young's modulus"}
    lines = [f"  process must tighten to {res['scale']:.2f}x current sigma "
             f"(gives {res['yield_achieved']*100:.1f} % yield)",
             f"  {'parameter':<22s} {'now':>12s} {'required':>12s}"]
    for k, v in res["per_parameter"].items():
        u, s = unit[k]
        lines.append(f"  {label[k]:<22s} {v['sigma_now']*s:9.2f} {u:<3s}"
                     f"{v['sigma_required']*s:9.2f} {u}")
    return "\n".join(lines)


# ------------------------------------------------------ assumption robustness
def assumption_robustness(designs, f_target, rel_tol, n_mc=1024, seed=4242,
                          scales=(0.5, 1.0, 2.0)):
    """Does the ranking survive if the process assumptions are wrong?

    The Sobol attribution shows residual stress dominates the frequency
    variance -- and residual stress is also the least well justified row in
    PROCESS_SPEC. That combination is exactly what a reviewer should attack.

    So: scale each parameter's sigma in turn, recompute the yield of every
    candidate design, and check whether the ORDERING changes. A conclusion that
    survives a 2x error in every assumption independently is worth far more
    than one that depends on the table being right.

    designs : dict of label -> dict(L, w, h, g, V)
    Returns a list of rows, one per (parameter, scale).
    """
    import copy
    from scipy.stats import qmc as _qmc, norm as _norm

    eng = _qmc.Sobol(d=N_VAR, scramble=True, seed=seed)
    z = _norm.ppf(np.clip(eng.random(n_mc), 1e-9, 1 - 1e-9))
    base = dict(PROCESS_SPEC)

    def yields_under(spec):
        block = np.empty_like(z)
        for j, name in enumerate(VAR_NAMES):
            mu, sd = spec[name]
            block[:, j] = mu + sd * z[:, j]
        out = {}
        for label, d in designs.items():
            args = [np.atleast_1d(d[k]).astype(float) for k in ("L", "w", "h", "g", "V")]
            f = fabricated_frequencies(*args, block)[0]
            ok = np.isfinite(f)
            out[label] = float((ok & (np.abs(f - f_target) <= rel_tol * f_target)).sum() / n_mc)
        return out

    rows = []
    for pname in VAR_NAMES:
        for sc in scales:
            if sc == 1.0 and pname != VAR_NAMES[0]:
                continue
            spec = copy.deepcopy(base)
            mu, sd = spec[pname]
            spec[pname] = (mu, sd * sc)
            y = yields_under(spec)
            best = max(y, key=y.get)
            rows.append({"parameter": "baseline" if sc == 1.0 else pname,
                         "scale": sc, **{k: v for k, v in y.items()},
                         "winner": best})
    return rows


# ------------------------------------------------- centring vs sensitivity
def decompose_yield(mean_f, rel_spread, f_target, rel_tol):
    """Split a design's yield loss into a centring part and a sensitivity part.

    A nominal-geometry surrogate fails in two distinct ways: its process centre
    sits off target, because it never modelled systematic etch bias, and its
    chosen design is over-sensitive to dimensional error. The first is the easy
    failure -- any designer corrects it after one silicon run, which is exactly
    what the bias-compensated baseline does.

    Reporting the split matters. Quoting only the headline gap invites the fair
    objection that the baseline made a mistake nobody repeats; showing that most
    of the gap survives after centring is what makes the comparison credible.

    Returns the yield the same design would achieve if its mean sat exactly on
    target, keeping its spread. Gaussian, which is adequate here because the
    fabricated populations are close to normal away from hard failures.
    """
    from scipy.stats import norm
    if rel_spread <= 0:
        return 1.0
    z = rel_tol / rel_spread
    return float(norm.cdf(z) - norm.cdf(-z))
