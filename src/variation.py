"""
Process-variation model for SOI / DRIE-fabricated MEMS resonators.

Every distribution below is a *stated modelling assumption*, not a measurement.
The sigma values are order-of-magnitude figures typical of SOI-MEMS foundry
processes and are collected in PROCESS_SPEC so a reviewer can see and change
them in one place. If a mentor can supply real wafer-level metrology, replace
this table -- it is the single highest-value substitution in the project.

Perturbations modelled
----------------------
delta   lateral etch bias per sidewall (m). Couples beam width and gap with
        opposite sign: the beam narrows by 2*delta while the gap widens by
        2*delta. This correlation is physical and is the dominant term.
alpha   sidewall taper angle from vertical (rad). Produces a trapezoidal
        cross-section; we use the mid-height width as the effective width,
        so w_eff loses h*tan(alpha).
dh      SOI device-layer thickness deviation (m). Note f0 for in-plane
        vibration is independent of h directly, but h enters through the
        sidewall-taper width loss and the electrostatic area.
dL      effective length change from anchor undercut (m). Release etch
        undercuts the anchors, effectively lengthening the beam.
sigma   residual axial stress (Pa).
dE      Young's modulus deviation (Pa) from crystal-orientation misalignment.

Simplification to state in the report: each fabricated copy is drawn
independently. A real wafer has correlated (systematic) and independent
(random) components; treating all variation as independent is conservative
for within-wafer spread and optimistic for lot-to-lot spread.
"""

import numpy as np
from scipy.stats import qmc, norm

from physics import SI_E, resonator

# name -> (mean, std). Units are SI.
PROCESS_SPEC = {
    "delta":  (50e-9,   15e-9),      # lateral etch bias per sidewall, m
    "alpha":  (np.deg2rad(0.30), np.deg2rad(0.15)),   # sidewall taper, rad
    "dh":     (0.0,     0.25e-6),    # SOI thickness deviation, m
    "dL":     (0.5e-6,  0.30e-6),    # anchor undercut -> effective length, m
    "sigma":  (0.0,     10e6),       # residual axial stress, Pa
    "dE":     (0.0,     1.5e9),      # Young's modulus deviation, Pa
}
VAR_NAMES = list(PROCESS_SPEC.keys())
N_VAR = len(VAR_NAMES)


def variation_block(n_mc, seed=0):
    """Common-random-number block of QMC process perturbations.

    Returns an (n_mc, N_VAR) array of *physical* perturbation values, drawn
    once and reused for every candidate design. Sharing the block across
    designs cancels most of the sampling noise in design-to-design
    differences, which is exactly the quantity the optimiser acts on.

    Sobol points are mapped to normals by the inverse CDF. n_mc should be a
    power of two so the Sobol sequence is balanced.
    """
    if n_mc & (n_mc - 1) != 0:
        raise ValueError(f"n_mc should be a power of two for balanced Sobol, got {n_mc}")

    engine = qmc.Sobol(d=N_VAR, scramble=True, seed=seed)
    u = engine.random(n_mc)
    u = np.clip(u, 1e-9, 1 - 1e-9)
    z = norm.ppf(u)

    block = np.empty_like(z)
    for j, name in enumerate(VAR_NAMES):
        mu, sd = PROCESS_SPEC[name]
        block[:, j] = mu + sd * z[:, j]
    return block


def apply_variation(L, w, h, g, V, block):
    """Map nominal design(s) + perturbation block to as-fabricated parameters.

    L, w, h, g, V : (n_design,) arrays of nominal values
    block         : (n_mc, N_VAR) from variation_block()

    Returns arrays of shape (n_design, n_mc).
    """
    L = np.asarray(L, float)[:, None]
    w = np.asarray(w, float)[:, None]
    h = np.asarray(h, float)[:, None]
    g = np.asarray(g, float)[:, None]
    V = np.asarray(V, float)[:, None]

    delta = block[None, :, 0]
    alpha = block[None, :, 1]
    dh    = block[None, :, 2]
    dL    = block[None, :, 3]
    sig   = block[None, :, 4]
    dE    = block[None, :, 5]

    h_f = h + dh
    # etch bias narrows the beam and widens the gap by the same 2*delta
    w_f = w - 2.0 * delta - h_f * np.tan(alpha)     # taper -> mid-height width
    g_f = g + 2.0 * delta
    L_f = L + dL
    E_f = SI_E + dE

    return L_f, w_f, h_f, g_f, np.broadcast_to(V, L_f.shape), sig, E_f


def fabricated_frequencies(L, w, h, g, V, block):
    """Frequencies of the as-fabricated population. Shape (n_design, n_mc).

    NaN entries mark copies that buckled or pulled in -- these are hard
    failures and count against yield.
    """
    L_f, w_f, h_f, g_f, V_f, sig, E_f = apply_variation(L, w, h, g, V, block)
    # guard against pathological draws that would invert the geometry
    bad = (w_f <= 0.1e-6) | (g_f <= 0.1e-6)
    out = resonator(L_f, w_f, h_f, g_f, V_f, sigma=sig, E=E_f)
    f = out["f"]
    return np.where(bad, np.nan, f)


def summarise(f_pop, f_target, rel_tol):
    """Collapse a fabricated population into the three surrogate targets.

    f_pop : (n_design, n_mc) as-fabricated frequencies, NaN = hard failure
    Returns (log_mean, log_std, yield_) each of shape (n_design,).

    yield_ counts a copy as good only if it survived AND landed inside the
    frequency spec band, so hard failures are penalised correctly.
    """
    ok = np.isfinite(f_pop)
    logf = np.where(ok, np.log10(np.where(ok, f_pop, 1.0)), np.nan)

    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            # rows where every copy died are handled explicitly below
            warnings.simplefilter("ignore", RuntimeWarning)
            log_mean = np.nanmean(logf, axis=1)
            log_std = np.nanstd(logf, axis=1)

    in_spec = ok & (np.abs(f_pop - f_target) <= rel_tol * f_target)
    yield_ = in_spec.sum(axis=1) / f_pop.shape[1]

    # a design where every copy died has no meaningful centre
    dead = ~ok.any(axis=1)
    log_mean = np.where(dead, np.nan, log_mean)
    log_std = np.where(dead, np.nan, log_std)
    return log_mean, log_std, yield_


if __name__ == "__main__":
    from physics import f0 as f_nominal

    block = variation_block(64, seed=0)
    print(f"variation block {block.shape}, columns = {VAR_NAMES}")

    # two designs that hit ~1 MHz nominally by different routes
    L = np.array([188e-6, 292e-6])
    w = np.array([4.0e-6, 9.6e-6])
    h = np.array([25e-6, 25e-6])
    g = np.array([2e-6, 2e-6])
    V = np.array([20.0, 20.0])

    print("\nnominal f0 (kHz):", np.round(f_nominal(L, w, h, g, V) / 1e3, 2))

    f_pop = fabricated_frequencies(L, w, h, g, V, block)
    lm, ls, y = summarise(f_pop, f_target=1.0e6, rel_tol=0.005)
    for i in range(2):
        print(f"  design {i}: mean {10**lm[i]/1e3:8.2f} kHz  "
              f"spread {ls[i]*np.log(10)*100:5.2f} %  yield {y[i]*100:5.1f} %")
