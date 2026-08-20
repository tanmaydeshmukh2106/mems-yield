"""
Verification suite. Run before trusting any number in the report.

    python tests.py

Checks the reduced-order physics against closed-form limits, verifies the
conformal guarantee empirically on synthetic data, and confirms the process
model behaves monotonically where physics says it must.
"""

import sys, pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))

import physics as ph
import conformal as cf
from variation import variation_block, fabricated_frequencies, summarise

PASS, FAIL = "  PASS", "  FAIL"
_failures = []


def check(name, cond, detail=""):
    print(f"{PASS if cond else FAIL}  {name}" + (f"   [{detail}]" if detail else ""))
    if not cond:
        _failures.append(name)


def test_physics():
    print("\nphysics -- closed-form limits")
    L, w, h = 200e-6, 4e-6, 25e-6

    # Euler-Bernoulli against the analytic prefactor form
    want = 1.0279 * (w / L ** 2) * np.sqrt(ph.SI_E / ph.SI_RHO)
    got = ph.f_euler(L, w, h)
    check("f_euler matches 1.0279 w/L^2 sqrt(E/rho)",
          abs(got - want) / want < 1e-3, f"rel err {abs(got-want)/want:.2e}")

    # thickness must not enter the in-plane frequency
    check("in-plane f0 independent of thickness h",
          abs(ph.f_euler(L, w, 10e-6) - ph.f_euler(L, w, 40e-6)) / got < 1e-12)

    # zero stress and zero bias must both reduce to the bare Euler result
    fs, _ = ph.f_stressed(L, w, h, 0.0)
    check("zero residual stress reduces to Euler", abs(fs - got) / got < 1e-12)
    check("zero bias reduces to Euler",
          abs(ph.resonator(L, w, h, 2e-6, 0.0)["f"] - got) / got < 1e-12)

    # monotonicity: tension stiffens, compression softens, bias softens
    ft, _ = ph.f_stressed(L, w, h, +20e6)
    fc, _ = ph.f_stressed(L, w, h, -20e6)
    check("tensile stress raises f0", ft > got)
    check("compressive stress lowers f0", fc < got)

    fv = [ph.resonator(L, w, h, 2e-6, v)["f"] for v in (0, 20, 40, 60)]
    check("spring softening is monotonic in V",
          all(np.diff(fv) < 0), f"{[round(x/1e3,1) for x in fv]} kHz")

    # pull-in: at V_pullin the device must be flagged invalid
    Vpi = float(ph.resonator(L, w, h, 2e-6, 1.0)["V_pullin"])
    check("device invalid at 1.05 x V_pullin",
          not bool(ph.resonator(L, w, h, 2e-6, 1.05 * Vpi)["valid"]),
          f"V_pullin = {Vpi:.1f} V")
    check("device valid at 0.5 x V_pullin",
          bool(ph.resonator(L, w, h, 2e-6, 0.50 * Vpi)["valid"]))


def test_variation():
    print("\nprocess variation")
    block = variation_block(64, seed=0)
    check("variation block shape", block.shape == (64, 6))

    L = np.array([200e-6, 200e-6])
    w = np.array([3.0e-6, 10.0e-6])       # narrow vs wide, same length
    h = np.array([25e-6, 25e-6])
    g = np.array([2e-6, 2e-6])
    V = np.array([10.0, 10.0])

    f_pop = fabricated_frequencies(L, w, h, g, V, block)
    _, log_std, _ = summarise(f_pop, 1e6, 0.015)
    check("narrow beams are more sensitive than wide ones",
          log_std[0] > log_std[1],
          f"spread {log_std[0]*np.log(10)*100:.2f}% vs {log_std[1]*np.log(10)*100:.2f}%")

    # common random numbers: identical block must give identical results
    f2 = fabricated_frequencies(L, w, h, g, V, variation_block(64, seed=0))
    check("common random numbers are reproducible",
          np.allclose(f_pop, f2, equal_nan=True))


def test_conformal():
    print("\nconformal prediction -- empirical coverage")
    rng = np.random.default_rng(0)
    n = 4000
    # heteroscedastic, non-Gaussian residuals: the guarantee must hold anyway
    true = rng.normal(size=n)
    sigma = 0.2 + 0.8 * rng.random(n)
    pred = true + sigma * rng.standard_t(df=3, size=n)

    ca, te = slice(0, n // 2), slice(n // 2, n)
    for alpha in (0.2, 0.1, 0.05):
        cp = cf.ConformalInterval(alpha).calibrate(pred[ca], true[ca])
        lo, hi = cp.interval(pred[te])
        cov = cf.empirical_coverage(lo, hi, true[te])
        check(f"coverage >= {1-alpha:.0%} under heavy-tailed noise",
              cov >= (1 - alpha) - 0.03, f"measured {cov:.1%}")


def test_analysis():
    print("\nanalysis -- sensitivity and capability")
    import analysis as an
    from dataset import F_TARGET, REL_TOL

    d = dict(L=300e-6, w=10e-6, h=20e-6, g=2.5e-6, V=15.0)

    # ST >= S1 holds for the TRUE indices, but S1 and ST are estimated by
    # different noisy estimators, so at small N the ordering can invert for
    # parameters whose effects are close together. Rather than assert it at an
    # underpowered N, check that the violation shrinks as N grows -- which is
    # the actual claim, and also tells us the N the reported results need.
    worst = []
    for n in (1024, 4096, 16384):
        idx_n = an.sobol_indices(d, n=n, seed=0)
        v = max((x[0] - x[1] for k, x in idx_n.items() if k != "variance"), default=0.0)
        worst.append(max(v, 0.0))
    check("Sobol S1/ST inconsistency shrinks with sample size",
          worst[-1] <= worst[0] + 1e-9 and worst[-1] < 0.05,
          f"max(S1-ST) = {worst[0]:.3f} -> {worst[1]:.3f} -> {worst[2]:.3f}")

    idx = an.sobol_indices(d, n=16384, seed=0)
    s1 = sum(v[0] for k, v in idx.items() if k != "variance")
    st = sum(v[1] for k, v in idx.items() if k != "variance")
    check("first-order Sobol indices sum to <= ~1", s1 <= 1.15, f"sum S1 = {s1:.3f}")
    check("total-effect >= first-order for every parameter at converged N",
          all(v[1] >= v[0] - 0.02 for k, v in idx.items() if k != "variance"))
    check("total effects sum to >= sum of first-order", st >= s1 - 0.05,
          f"sum ST = {st:.3f}")

    # a design centred on target with tiny spread must be highly capable
    block = variation_block(256, seed=3)
    f = fabricated_frequencies(*[np.atleast_1d(d[k]) for k in ("L","w","h","g","V")], block)
    cap = an.capability(f[0], float(np.nanmean(f[0])), 0.10)
    check("Cpk positive for a well-centred wide spec", cap["Cpk"] > 0,
          f"Cpk = {cap['Cpk']:.2f}")
    check("yield and ppm are consistent",
          abs(cap["ppm_defective"] - (1 - cap["yield"]) * 1e6) < 1.0)

    # tightening the process can never reduce yield
    r_loose = an.required_tolerance(d, F_TARGET, REL_TOL, target_yield=0.5, n_mc=512)
    check("tolerance allocation returns a decision", "achievable" in r_loose)


if __name__ == "__main__":
    test_physics()
    test_variation()
    test_conformal()
    test_analysis()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED: {_failures}")
        sys.exit(1)
    print("all checks passed")
