"""
Dataset generation: Sobol design sampling + QMC process variation.

Three levels of design-time prediction are evaluated for every design, so the
comparison in the report is against a *steelmanned* baseline rather than a
naive one:

  L1  nominal          physics at the drawn (mask) dimensions.
                       This is what the published surrogate literature learns.
  L2  bias-compensated physics at the MEAN as-fabricated dimensions. Standard
                       industrial practice -- the designer knows the mean etch
                       bias and taper and offsets the mask accordingly. Gets
                       the centre right, but is still blind to spread.
  L3  full MC          the actual distribution over the fabricated population.
                       Ground truth. This is what our surrogate predicts.

The headline result is that L3 beats L2, not merely that L3 beats L1. L1 alone
would be an easy target and a reviewer would say so.
"""

import numpy as np
import pandas as pd
from scipy.stats import qmc

from physics import f0 as f_nominal, resonator, SI_E
from variation import PROCESS_SPEC, variation_block, fabricated_frequencies, summarise

# ---------------------------------------------------------------- design space
# log-uniform for the geometric variables (they span decades and f0 ~ w / L^2
# is multiplicative, so log space conditions the surrogate far better),
# linear for the bias voltage.
DESIGN_BOX = {
    "L": (100e-6, 500e-6, "log"),
    "w": (2.0e-6,  12e-6, "log"),
    "h": (15e-6,   35e-6, "log"),
    "g": (1.0e-6,  4.0e-6, "log"),
    "V": (5.0,     60.0,  "lin"),
}
DESIGN_NAMES = list(DESIGN_BOX.keys())

MAX_ASPECT_RATIO = 30.0     # DRIE trench aspect ratio limit, h / g
F_TARGET = 1.0e6            # Hz
# Spec band on the as-fabricated, UNTRIMMED frequency. Trimmed MEMS timing
# references reach ppm, but only with active compensation; +/-1.5 % is a
# realistic untrimmed spec for a filter or sensor reference. This is an
# explicit assumption -- report.py sweeps it as a robustness check.
REL_TOL = 0.015


def sample_designs(n, seed=0):
    """Sobol sample of nominal (mask) designs. n should be a power of two."""
    if n & (n - 1) != 0:
        raise ValueError(f"n should be a power of two for balanced Sobol, got {n}")
    engine = qmc.Sobol(d=len(DESIGN_NAMES), scramble=True, seed=seed)
    u = engine.random(n)

    cols = {}
    for j, name in enumerate(DESIGN_NAMES):
        lo, hi, scale = DESIGN_BOX[name]
        if scale == "log":
            cols[name] = np.exp(np.log(lo) + u[:, j] * (np.log(hi) - np.log(lo)))
        else:
            cols[name] = lo + u[:, j] * (hi - lo)
    return pd.DataFrame(cols)


def manufacturable(df):
    """DRIE aspect-ratio feasibility of the drawn geometry."""
    return (df["h"] / df["g"]) <= MAX_ASPECT_RATIO


def mean_fabricated(L, w, h, g):
    """Deterministic MEAN as-fabricated geometry -- the L2 baseline's view.

    Applies the mean etch bias and mean sidewall taper, but no spread.
    """
    mu_delta = PROCESS_SPEC["delta"][0]
    mu_alpha = PROCESS_SPEC["alpha"][0]
    mu_dh = PROCESS_SPEC["dh"][0]
    mu_dL = PROCESS_SPEC["dL"][0]

    h_m = h + mu_dh
    w_m = w - 2.0 * mu_delta - h_m * np.tan(mu_alpha)
    g_m = g + 2.0 * mu_delta
    L_m = L + mu_dL
    return L_m, w_m, h_m, g_m


def focused_designs(n_keep, seed=1, f_target=F_TARGET, window=0.10,
                    oversample=32):
    """Importance sample the design space toward the specification-relevant band.

    A uniform Sobol sweep of the whole box spends ~95% of its budget on designs
    nowhere near the target frequency, leaving the contended region -- where
    design decisions are actually made -- badly under-resolved.

    Because the nominal frequency is closed-form and free, we can screen a much
    larger Sobol pool at negligible cost and keep only designs within `window`
    of target. The screen uses NOMINAL frequency only, so it leaks no
    information about variation, spread, or yield into the training set.
    """
    pool_n = 1
    while pool_n < n_keep * oversample:
        pool_n *= 2
    df = sample_designs(pool_n, seed=seed)
    df = df[manufacturable(df)].reset_index(drop=True)

    L, w, h, g, V = (df[c].to_numpy() for c in DESIGN_NAMES)
    f = f_nominal(L, w, h, g, V)
    keep = np.isfinite(f) & (np.abs(f - f_target) / f_target < window)
    return df[keep].head(n_keep).reset_index(drop=True)


def build(n_designs=16384, n_mc=64, seed=0, f_target=F_TARGET, rel_tol=REL_TOL,
          n_focus=8192):
    """Generate the full dataset. Returns a DataFrame, one row per design.

    Two strata: a uniform Sobol sweep for global coverage, plus an importance-
    sampled batch concentrated near the target frequency. The `stratum` column
    records which is which so a reviewer can evaluate on either.
    """
    df = sample_designs(n_designs, seed=seed)
    df = df[manufacturable(df)].reset_index(drop=True)
    df["stratum"] = "uniform"

    if n_focus:
        df_f = focused_designs(n_focus, seed=seed + 101, f_target=f_target)
        df_f["stratum"] = "focused"
        df = pd.concat([df, df_f], ignore_index=True)

    L = df["L"].to_numpy()
    w = df["w"].to_numpy()
    h = df["h"].to_numpy()
    g = df["g"].to_numpy()
    V = df["V"].to_numpy()

    # ---- L1: nominal, at the drawn dimensions
    df["f_nominal"] = f_nominal(L, w, h, g, V)

    # ---- L2: bias-compensated, at the mean fabricated dimensions
    L_m, w_m, h_m, g_m = mean_fabricated(L, w, h, g)
    df["f_biascomp"] = f_nominal(L_m, w_m, h_m, g_m, V)

    # ---- L3: full Monte Carlo over the fabricated population
    block = variation_block(n_mc, seed=seed + 1)
    f_pop = fabricated_frequencies(L, w, h, g, V, block)
    log_mean, log_std, yld = summarise(f_pop, f_target, rel_tol)

    df["log_mean"] = log_mean
    df["log_std"] = log_std
    df["yield"] = yld
    df["f_mc_mean"] = 10.0 ** log_mean
    # fractional spread, converting a base-10 log std to a relative sigma
    df["rel_spread"] = log_std * np.log(10.0)
    df["n_failed"] = np.isnan(f_pop).sum(axis=1)

    df["V_pullin"] = resonator(L, w, h, g, V)["V_pullin"]
    df["pullin_margin"] = df["V"] / df["V_pullin"]

    df = df[np.isfinite(df["log_mean"]) & np.isfinite(df["f_nominal"])].reset_index(drop=True)
    return df


def surrogate_targets(df):
    """The three quantities the variation-aware surrogate predicts.

    Target 0 is a RESIDUAL, not an absolute frequency: the surrogate learns
    the variation-induced shift

        delta = log10(mean fabricated f) - log10(nominal f)

    rather than the frequency itself. The closed-form nominal frequency is
    free, so subtracting it costs nothing and removes a three-decade dynamic
    range from the regression target, leaving a small smooth quantity of
    order 1e-2. This is delta / residual learning against a physics prior and
    it is worth about an order of magnitude in accuracy.

    Target 1 is the log spread. Target 2 is yield through a logit, so the
    regression target is unbounded; the clip keeps 0 and 1 finite.
    """
    y = np.clip(df["yield"].to_numpy(), 1e-3, 1 - 1e-3)
    return np.column_stack([
        df["log_mean"].to_numpy() - np.log10(df["f_nominal"].to_numpy()),
        np.log10(np.clip(df["log_std"].to_numpy(), 1e-9, None)),
        np.log(y / (1.0 - y)),
    ])


def physics_prior(df):
    """log10 of the closed-form nominal frequency -- the residual's baseline."""
    return np.log10(df["f_nominal"].to_numpy())


def design_matrix(df):
    """Surrogate inputs: log geometry + linear voltage."""
    return np.column_stack([
        np.log10(df["L"].to_numpy()),
        np.log10(df["w"].to_numpy()),
        np.log10(df["h"].to_numpy()),
        np.log10(df["g"].to_numpy()),
        df["V"].to_numpy(),
    ])


if __name__ == "__main__":
    import time
    t0 = time.time()
    df = build(n_designs=16384, n_mc=64, seed=0)
    dt = time.time() - t0

    n_eval = len(df) * 64
    print(f"designs kept        : {len(df):,} of 16,384 (aspect-ratio feasible)")
    print(f"physics evaluations : {n_eval:,}")
    print(f"wall clock          : {dt:.2f} s  ({n_eval/dt:,.0f} evals/s)")

    near = df[np.abs(df["f_nominal"] - F_TARGET) / F_TARGET < 0.02]
    print(f"\ndesigns within 2% of {F_TARGET/1e6:.1f} MHz nominal : {len(near):,}")
    if len(near):
        print(f"  yield range across those designs : "
              f"{near['yield'].min()*100:.1f}% .. {near['yield'].max()*100:.1f}%")
        print(f"  rel. spread range                : "
              f"{near['rel_spread'].min()*100:.2f}% .. {near['rel_spread'].max()*100:.2f}%")
    print(f"\noverall yield: mean {df['yield'].mean()*100:.2f}%, "
          f"max {df['yield'].max()*100:.1f}%, "
          f"non-zero for {(df['yield']>0).mean()*100:.1f}% of designs")
