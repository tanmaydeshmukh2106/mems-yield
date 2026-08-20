"""
Design selection: three methods, one honest evaluation.

  M1  nominal            pick the design whose NOMINAL frequency hits target.
                         What a literature surrogate optimises.
  M2  bias-compensated   pick the design whose MEAN AS-FABRICATED frequency
                         hits target. Standard industrial practice: the
                         designer offsets the mask for known etch bias.
                         Centred correctly, but blind to sensitivity.
  M3  yield-aware (ours) pick the design with the highest PREDICTED YIELD
                         from the variation-aware surrogate.

All three are then scored by the same referee: a fresh Monte Carlo with a
DIFFERENT random seed and a much larger sample count than the one used for
training. Re-using the training variation block would let a critic say the
result is an artefact of those particular noise draws, and they would be right.

A note on what the cheap physics buys us: because a forward evaluation costs
microseconds, we can verify the surrogate-guided design choice against an
exhaustive Monte Carlo over the whole candidate pool. A pipeline built on FEM
cannot do this at any budget. The reduced-order model is not only a
concession to time -- it is what makes the verification possible.
"""

import numpy as np
import pandas as pd

from physics import f0 as f_nominal
from dataset import (DESIGN_BOX, DESIGN_NAMES, F_TARGET, REL_TOL,
                     manufacturable, mean_fabricated, sample_designs)
from variation import variation_block, fabricated_frequencies, summarise


def candidate_pool(n=131072, seed=99):
    """A fresh Sobol pool to search over -- disjoint from the training seed."""
    df = sample_designs(n, seed=seed)
    df = df[manufacturable(df)].reset_index(drop=True)

    L, w, h, g, V = (df[c].to_numpy() for c in DESIGN_NAMES)
    df["f_nominal"] = f_nominal(L, w, h, g, V)

    L_m, w_m, h_m, g_m = mean_fabricated(L, w, h, g)
    df["f_biascomp"] = f_nominal(L_m, w_m, h_m, g_m, V)

    return df[np.isfinite(df["f_nominal"]) & np.isfinite(df["f_biascomp"])].reset_index(drop=True)


def pick_nominal(pool, f_target=F_TARGET):
    """M1: closest nominal frequency to target."""
    return int(np.argmin(np.abs(pool["f_nominal"].to_numpy() - f_target)))


def pick_biascomp(pool, f_target=F_TARGET):
    """M2: closest mean-as-fabricated frequency to target."""
    return int(np.argmin(np.abs(pool["f_biascomp"].to_numpy() - f_target)))


def pick_yield_aware(pool, surrogate, design_matrix_fn):
    """M3a: highest predicted yield -- pure surrogate argmax, no verification."""
    X = design_matrix_fn(pool)
    return int(np.argmax(surrogate.predict_yield(X)))


def pick_yield_aware_verified(pool, surrogate, design_matrix_fn, top_k=64,
                              n_mc=256, seed=555, f_target=F_TARGET,
                              rel_tol=REL_TOL):
    """M3: screen with the surrogate, verify the shortlist with exact Monte Carlo.

    This is how the surrogate would actually be used, and it is also the only
    fair comparison: M1 and M2 select by an EXACT physics criterion, so
    scoring M3 on a single noisy surrogate argmax handicaps it for reasons
    that have nothing to do with the formulation.

    The surrogate reduces 10^5 candidates to a shortlist of `top_k`; exact MC
    then costs top_k * n_mc evaluations, which is negligible. Without the
    surrogate the same search would need len(pool) * n_mc.
    """
    X = design_matrix_fn(pool)
    y_hat = surrogate.predict_yield(X)
    short = np.argsort(y_hat)[::-1][:top_k]

    sub = pool.iloc[short]
    L, w, h, g, V = (sub[c].to_numpy() for c in DESIGN_NAMES)
    block = variation_block(n_mc, seed=seed)
    f_pop = fabricated_frequencies(L, w, h, g, V, block)
    _, _, y = summarise(f_pop, f_target, rel_tol)

    return int(short[int(np.argmax(y))]), {
        "screened": len(pool), "shortlist": top_k,
        "evals_used": top_k * n_mc,
        "evals_without_surrogate": len(pool) * n_mc,
    }


def pick_yield_lcb(pool, surrogate, design_matrix_fn, q_logit, top_k=64,
                   n_mc=256, seed=556, f_target=F_TARGET, rel_tol=REL_TOL):
    """M4: shortlist by a conformal LOWER CONFIDENCE BOUND on yield.

    Selecting by a point estimate is subject to the optimiser's curse: over
    10^5 candidates, argmax preferentially picks designs where the surrogate
    happens to be OPTIMISTIC, so the winner's predicted yield is biased high
    and its realised yield disappoints.

    Ranking by pred_logit - q instead, where q is the conformal quantile
    calibrated on held-out data, penalises exactly that optimism. The
    calibrated uncertainty stops being a table in the results section and
    becomes the thing that chooses the design.
    """
    X = design_matrix_fn(pool)
    logit_hat = surrogate.predict(X)[:, 2]
    lcb = 1.0 / (1.0 + np.exp(-np.clip(logit_hat - q_logit, -40, 40)))
    short = np.argsort(lcb)[::-1][:top_k]

    sub = pool.iloc[short]
    L, w, h, g, V = (sub[c].to_numpy() for c in DESIGN_NAMES)
    block = variation_block(n_mc, seed=seed)
    f_pop = fabricated_frequencies(L, w, h, g, V, block)
    _, _, y = summarise(f_pop, f_target, rel_tol)
    return int(short[int(np.argmax(y))])


def optimiser_curse(pool, surrogate, design_matrix_fn, ref_yield, top_k=64):
    """Quantify the optimism gap: predicted yield of the argmax vs realised.

    Reported for the point-estimate shortlist, since that is the selection rule
    the curse applies to.
    """
    X = design_matrix_fn(pool)
    y_hat = surrogate.predict_yield(X)
    top = np.argsort(y_hat)[::-1][:top_k]
    return {
        "predicted_best": float(y_hat[top[0]]),
        "predicted_mean_top_k": float(np.mean(y_hat[top])),
        "realised": float(ref_yield),
    }


def referee(pool, indices, n_mc=1024, seed=12345,
            f_target=F_TARGET, rel_tol=REL_TOL):
    """Ground-truth Monte Carlo scoring on a held-out variation block.

    n_mc is 16x the training block and the seed is different, so no method
    can be scored on the noise draws it was fitted to.
    """
    sub = pool.iloc[list(indices)]
    L, w, h, g, V = (sub[c].to_numpy() for c in DESIGN_NAMES)

    block = variation_block(n_mc, seed=seed)
    f_pop = fabricated_frequencies(L, w, h, g, V, block)
    log_mean, log_std, yld = summarise(f_pop, f_target, rel_tol)

    return {
        "f_pop": f_pop,
        "mean_f": 10.0 ** log_mean,
        "rel_spread": log_std * np.log(10.0),
        "yield": yld,
        "n_failed": np.isnan(f_pop).sum(axis=1),
    }


def exhaustive_best_yield(pool, n_mc=64, seed=777, f_target=F_TARGET,
                          rel_tol=REL_TOL, chunk=4096):
    """Brute-force Monte Carlo over the entire candidate pool.

    Only affordable because the physics is analytical. Used to check how close
    the surrogate-guided choice lands to the true optimum -- a verification
    step an FEM-based pipeline cannot perform.
    """
    block = variation_block(n_mc, seed=seed)
    L, w, h, g, V = (pool[c].to_numpy() for c in DESIGN_NAMES)

    best_y = np.empty(len(pool))
    for s in range(0, len(pool), chunk):
        e = min(s + chunk, len(pool))
        f_pop = fabricated_frequencies(L[s:e], w[s:e], h[s:e], g[s:e], V[s:e], block)
        _, _, y = summarise(f_pop, f_target, rel_tol)
        best_y[s:e] = y
    return best_y


def comparison_table(pool, picks, ref):
    """Assemble the headline comparison as a DataFrame."""
    rows = []
    for k, (label, idx) in enumerate(picks.items()):
        d = pool.iloc[idx]
        rows.append({
            "method": label,
            "L_um": d["L"] * 1e6,
            "w_um": d["w"] * 1e6,
            "h_um": d["h"] * 1e6,
            "g_um": d["g"] * 1e6,
            "V": d["V"],
            "f_nominal_MHz": d["f_nominal"] / 1e6,
            "f_fab_mean_MHz": ref["mean_f"][k] / 1e6,
            "rel_spread_pct": ref["rel_spread"][k] * 100.0,
            "yield_pct": ref["yield"][k] * 100.0,
            "n_failed": int(ref["n_failed"][k]),
        })
    return pd.DataFrame(rows)
