"""
Select the 40 geometries for the COMSOL anchoring study, and score the result.

Run this NOW, before any licence arrives -- it costs ten minutes and it means
that when a COMSOL session does open up, the parameter table is already sitting
on disk and the session is spent solving instead of setting up.

    python src/comsol_points.py                 # writes comsol_points.csv
    python src/comsol_points.py --compare fem.csv   # scores the returned FEM data

Budget is deliberately tiny (40 runs), so the points are chosen adaptively
rather than uniformly: half space-filling for coverage, half concentrated where
the reduced-order model is most likely to break down. This is the one place in
the project where evaluations are genuinely scarce, so it is the one place
adaptive sampling earns its keep.

Where Euler-Bernoulli is expected to fail:
  - low slenderness L/w      -> shear deformation and rotary inertia matter
  - thick device layers      -> stronger 3D behaviour, anchor compliance
  - large residual stress    -> the linearised axial correction degrades
  - operation near pull-in   -> the lumped electrostatic model degrades

In COMSOL: Parametric Sweep -> sweep type "Specified combinations" -> load the
parameter values from this CSV. Do NOT type forty rows by hand.

Run order inside the session: complete the pure eigenfrequency sweep for all 40
points FIRST -- that validates the mechanical core and is robust. Only then add
Electromechanics for a subset. Moving-mesh electromechanics is fragile and slow,
and letting it consume the session is how people leave with nothing.
"""

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from physics import resonator, f_euler, SI_E, SI_RHO
from dataset import DESIGN_NAMES, sample_designs, manufacturable

N_POINTS = 40
HERE = pathlib.Path(__file__).parent.parent


def difficulty(df):
    """Heuristic score: where do we most doubt the reduced-order model?

    Each term is normalised to roughly [0, 1] so no single effect dominates.
    """
    L, w, h, g, V = (df[c].to_numpy() for c in DESIGN_NAMES)
    out = resonator(L, w, h, g, V)

    slenderness = L / w                          # low  -> Euler-Bernoulli suspect
    s_shear = np.clip(60.0 / slenderness, 0, 1)
    s_thick = np.clip((h - 15e-6) / 20e-6, 0, 1)
    s_pullin = np.clip(V / np.maximum(out["V_pullin"], 1e-12), 0, 1)
    s_aspect = np.clip((h / g) / 30.0, 0, 1)

    return s_shear + s_thick + 1.5 * s_pullin + s_aspect


def _maximin(X, n, seed=0):
    """Greedy maximin subset selection in standardised coordinates."""
    Z = (X - X.mean(0)) / np.where(X.std(0) < 1e-12, 1.0, X.std(0))
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(Z)))]
    d = np.linalg.norm(Z - Z[chosen[0]], axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(Z - Z[i], axis=1))
    return np.array(chosen)


def select(n=N_POINTS, seed=7):
    df = sample_designs(8192, seed=seed)
    df = df[manufacturable(df)].reset_index(drop=True)
    out = resonator(*[df[c].to_numpy() for c in DESIGN_NAMES])
    df = df[out["valid"]].reset_index(drop=True)

    n_cover = n // 2
    n_hard = n - n_cover

    X = np.column_stack([np.log10(df[c].to_numpy()) if c != "V" else df[c].to_numpy()
                         for c in DESIGN_NAMES])
    idx_cover = _maximin(X, n_cover, seed=seed)

    score = difficulty(df)
    order = np.argsort(score)[::-1]
    idx_hard = [i for i in order if i not in set(idx_cover)][:n_hard]

    sel = df.iloc[list(idx_cover) + list(idx_hard)].reset_index(drop=True)
    sel["role"] = ["coverage"] * n_cover + ["stress-test"] * n_hard
    sel["id"] = np.arange(len(sel))

    L, w, h, g, V = (sel[c].to_numpy() for c in DESIGN_NAMES)
    sel["f_euler_Hz"] = f_euler(L, w, h)
    sel["f_analytical_Hz"] = resonator(L, w, h, g, V)["f"]
    sel["difficulty"] = difficulty(sel)

    # COMSOL prefers plain micrometre / volt columns in the parameter table
    table = pd.DataFrame({
        "id": sel["id"],
        "L_um": L * 1e6, "w_um": w * 1e6, "h_um": h * 1e6,
        "g_um": g * 1e6, "V_dc": V,
        "sigma_res_MPa": 0.0,
        "E_GPa": SI_E / 1e9, "rho_kgm3": SI_RHO,
        "role": sel["role"],
        "f_analytical_Hz": sel["f_analytical_Hz"],
        "f_euler_Hz": sel["f_euler_Hz"],
    })
    return table


def compare(points_csv, fem_csv):
    """Join the FEM results back on id and report the anchoring error.

    fem_csv must contain columns `id` and `f_fem_Hz`.

    The correction is fitted on the coverage points and reported on the
    stress-test points, so the quoted residual error is held out. Fitting and
    reporting on all forty would be the mistake a reviewer looks for first.
    """
    pts = pd.read_csv(points_csv)
    fem = pd.read_csv(fem_csv)
    df = pts.merge(fem[["id", "f_fem_Hz"]], on="id", how="inner")
    if df.empty:
        raise SystemExit("no matching ids between the two files")

    df["rel_err_pct"] = (df["f_analytical_Hz"] - df["f_fem_Hz"]) / df["f_fem_Hz"] * 100

    print(f"anchoring set: {len(df)} points\n")
    for role, sub in df.groupby("role"):
        print(f"  {role:<12s} n={len(sub):3d}   "
              f"median |err| {sub['rel_err_pct'].abs().median():6.3f} %   "
              f"p95 {sub['rel_err_pct'].abs().quantile(0.95):6.3f} %   "
              f"bias {sub['rel_err_pct'].mean():+6.3f} %")

    fit = df[df["role"] == "coverage"]
    hold = df[df["role"] == "stress-test"]
    if len(fit) and len(hold):
        # single multiplicative correction, fitted on coverage points only
        k = float(np.mean(fit["f_fem_Hz"] / fit["f_analytical_Hz"]))
        raw = hold["rel_err_pct"].abs().median()
        corr = ((hold["f_analytical_Hz"] * k - hold["f_fem_Hz"])
                / hold["f_fem_Hz"] * 100).abs().median()
        print(f"\n  multiplicative correction k = {k:.5f}  (fitted on coverage points)")
        print(f"  held-out median |err|: {raw:.3f} %  ->  {corr:.3f} % after correction")

    df.to_csv(HERE / "results" / "comsol_anchoring.csv", index=False)
    print(f"\n  written: results/comsol_anchoring.csv")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--compare", metavar="FEM_CSV",
                   help="CSV with columns id,f_fem_Hz returned from COMSOL")
    p.add_argument("--points", default=str(HERE / "comsol_points.csv"))
    a = p.parse_args()

    if a.compare:
        compare(a.points, a.compare)
    else:
        t = select()
        t.to_csv(a.points, index=False)
        print(f"wrote {len(t)} points -> {a.points}\n")
        print(t[["id", "role", "L_um", "w_um", "h_um", "g_um", "V_dc",
                 "f_analytical_Hz"]].to_string(
            index=False, float_format=lambda v: f"{v:9.3f}"))
        print("\nLoad this file into COMSOL: Parametric Sweep -> "
              "sweep type 'Specified combinations' -> load values from file.")
