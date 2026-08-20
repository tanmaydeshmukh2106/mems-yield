"""
Reduced-order physics for a clamped-clamped, in-plane flexural MEMS resonator.

Geometry convention
-------------------
    L : beam length              (m)  along the beam axis
    w : beam width               (m)  in-plane -- this is the vibration direction
    h : beam thickness           (m)  out-of-plane == SOI device-layer thickness
    g : capacitive gap           (m)  beam sidewall to drive electrode
    V : DC bias                  (V)
    sigma : residual axial stress (Pa) tensile positive

The beam vibrates in-plane (bending about the out-of-plane axis), which is the
standard configuration for SOI beam/comb resonators.

Model chain -- each term is kept separable so the COMSOL anchoring study can
attribute discrepancy to a specific physical effect:

    1. Euler-Bernoulli clamped-clamped fundamental mode
    2. axial residual-stress correction
    3. electrostatic spring softening, evaluated at the *statically deflected*
       equilibrium point rather than at the undeflected position

Documented simplifications (state these in the report):
    - Euler-Bernoulli: no shear deformation, no rotary inertia. Over-predicts
      frequency for low aspect ratio; expected to be the dominant discrepancy
      against 3D FEM, together with anchor compliance.
    - Rigid anchors. Real anchors are compliant and lower f0 by ~1-3%.
    - Lumped 1-DOF electrostatics with a uniform full-length electrode; no
      mode-shape overlap integral.
    - Isotropic E. Silicon is orthotropic; E is taken as the <110> value.

All functions are fully vectorised over numpy arrays.
"""

import numpy as np

EPS0 = 8.8541878128e-12          # vacuum permittivity, F/m
BETA1 = 4.730040744862704        # first root of cos(x)cosh(x) = 1
MEFF_FACTOR = 0.3965             # m_eff / m_total, c-c fundamental, midpoint normalisation
STRESS_COEFF = 0.2952            # 12 * 0.0246, see axial-load correction below
PULLIN_LAMBDA = 4.0 / 27.0       # static pull-in threshold in normalised load

# Single-crystal silicon, <110> in-plane direction on a (100) wafer
SI_E = 169.0e9                   # Pa
SI_RHO = 2330.0                  # kg/m^3


def f_euler(L, w, h, E=SI_E, rho=SI_RHO):
    """Fundamental in-plane flexural frequency of a clamped-clamped beam (Hz).

    f0 = (beta1^2 / 2 pi L^2) * sqrt(E I / rho A),  I = h w^3 / 12,  A = w h
       = 1.0279 * (w / L^2) * sqrt(E / rho)
    """
    I = h * w ** 3 / 12.0
    A = w * h
    return (BETA1 ** 2 / (2.0 * np.pi * L ** 2)) * np.sqrt(E * I / (rho * A))


def f_stressed(L, w, h, sigma, E=SI_E, rho=SI_RHO):
    """Euler-Bernoulli frequency with an axial residual-stress correction.

    For a clamped-clamped beam under axial force N = sigma * A:

        f = f0 * sqrt(1 + 0.0246 * N L^2 / (E I))
          = f0 * sqrt(1 + 0.2952 * (sigma / E) * (L / w)^2)

    Compressive stress below the Euler buckling load reduces f; at or beyond it
    the radicand goes non-positive and the design is flagged buckled.
    """
    f0 = f_euler(L, w, h, E=E, rho=rho)
    radicand = 1.0 + STRESS_COEFF * (sigma / E) * (L / w) ** 2
    buckled = radicand <= 0.0
    return f0 * np.sqrt(np.clip(radicand, 1e-12, None)), buckled


def _solve_static_deflection(lam, n_iter=40):
    """Smallest root u = x/g of u (1 - u)^2 = lam, by damped Newton from u = 0.

    lam is the normalised electrostatic load; static pull-in is at lam = 4/27,
    where the root reaches u = 1/3 and the Jacobian vanishes. We clip strictly
    below that so the iteration stays well conditioned; callers must mask out
    lam >= 4/27 separately.
    """
    u = np.zeros_like(lam)
    u_max = 1.0 / 3.0 - 1e-6
    for _ in range(n_iter):
        one_minus_u = 1.0 - u
        F = u * one_minus_u ** 2 - lam
        dF = one_minus_u ** 2 - 2.0 * u * one_minus_u
        dF = np.where(np.abs(dF) < 1e-12, 1e-12, dF)
        u = np.clip(u - F / dF, 0.0, u_max)
    return u


def resonator(L, w, h, g, V, sigma=0.0, E=SI_E, rho=SI_RHO):
    """Full reduced-order model.

    Returns
    -------
    dict with keys
        f        : biased resonant frequency (Hz); nan where the device fails
        f_mech   : mechanical (unbiased) frequency including residual stress (Hz)
        V_pullin : static pull-in voltage (V)
        valid    : boolean mask -- False if buckled or pulled in
    """
    L, w, h, g, V, sigma = np.broadcast_arrays(
        *[np.asarray(a, dtype=float) for a in (L, w, h, g, V, sigma)]
    )

    f_mech, buckled = f_stressed(L, w, h, sigma, E=E, rho=rho)

    m_eff = MEFF_FACTOR * rho * L * w * h
    k_m = m_eff * (2.0 * np.pi * f_mech) ** 2
    A_elec = L * h                                   # sidewall area facing the electrode

    # normalised electrostatic load
    lam = EPS0 * A_elec * V ** 2 / (2.0 * k_m * g ** 3)
    pulled_in = lam >= PULLIN_LAMBDA

    u = _solve_static_deflection(np.clip(lam, 0.0, PULLIN_LAMBDA - 1e-9))

    # softened stiffness at the deflected equilibrium:
    #   k_eff / k_m = 1 - 2 lam / (1 - u)^3
    # (as V -> 0 this reduces to the textbook 1 - eps0 A V^2 / (k_m g^3))
    k_ratio = 1.0 - 2.0 * lam / (1.0 - u) ** 3
    k_ratio = np.clip(k_ratio, 0.0, 1.0)

    f = f_mech * np.sqrt(k_ratio)

    V_pullin = np.sqrt(8.0 * k_m * g ** 3 / (27.0 * EPS0 * A_elec))

    valid = ~(buckled | pulled_in) & np.isfinite(f) & (f > 0)
    f = np.where(valid, f, np.nan)

    return {"f": f, "f_mech": f_mech, "V_pullin": V_pullin, "valid": valid}


def f0(L, w, h, g, V, sigma=0.0, E=SI_E, rho=SI_RHO):
    """Convenience wrapper returning only the biased frequency (nan where invalid)."""
    return resonator(L, w, h, g, V, sigma=sigma, E=E, rho=rho)["f"]


if __name__ == "__main__":
    # Unit checks against closed-form limits -- these run in the test suite too.
    L, w, h = 200e-6, 4e-6, 25e-6

    f_analytic = 1.0279 * (w / L ** 2) * np.sqrt(SI_E / SI_RHO)
    f_code = f_euler(L, w, h)
    print(f"Euler-Bernoulli   : {f_code/1e3:9.3f} kHz "
          f"(closed form {f_analytic/1e3:.3f} kHz, "
          f"rel. err {abs(f_code-f_analytic)/f_analytic:.2e})")

    fs, _ = f_stressed(L, w, h, 0.0)
    print(f"Zero stress       : {fs/1e3:9.3f} kHz  (must equal the above)")

    r0 = resonator(L, w, h, 2e-6, 0.0)
    print(f"Zero bias         : {r0['f']/1e3:9.3f} kHz  (must equal the above)")

    r = resonator(L, w, h, 2e-6, 20.0)
    print(f"20 V bias         : {r['f']/1e3:9.3f} kHz  "
          f"(softened, V_pullin = {r['V_pullin']:.1f} V)")

    fs_t, _ = f_stressed(L, w, h, 10e6)
    print(f"+10 MPa tensile   : {fs_t/1e3:9.3f} kHz  (must be higher)")
