# Designing MEMS for the fab you actually have

**Variation-aware, uncertainty-calibrated surrogate models for MEMS resonator design.**

Submission to the **AI for MEMS** track, 2nd International IEEE EDS MEMS Student Challenge (ISMC 2026),
held with IEEE DTDA 2026, Sapporo.
Sub-track: *data-driven process & yield optimization*.

---

## The one-sentence claim

> Every AI surrogate for MEMS published so far predicts what a device would do if it were
> fabricated **perfectly**. Fabrication is never perfect. We show this makes the "optimal"
> designs those surrogates find measurably **worse in yield** than designs chosen by a
> variation-aware, uncertainty-calibrated surrogate.

## Reproduce everything

```bash
pip install -r requirements.txt
python tests.py      # 15 physics / statistics checks, ~5 s
python run_all.py    # full pipeline, ~2.5 min on CPU
```

No GPU. No COMSOL. No deep-learning framework. Five dependencies, all pinned.
Every number and figure below is written to `results/`.

---

## Headline result

Four design methods, all targeting a 1.0 MHz clamped–clamped beam resonator with a
±1.5 % spec band, all scored by the **same referee**: a fresh 1024-sample Monte Carlo on
an unseen random seed, so no method is graded on the variation draws it was fitted to.

| Method | What it optimises | Spread | **Yield** |
|---|---|---|---|
| M1 nominal (the literature) | nominal frequency hits target | 4.07 % | **3.4 %** |
| M2 bias-compensated (industry practice) | *mean as-fabricated* frequency hits target | 1.53 % | **68.2 %** |
| M3a yield-aware, surrogate argmax | predicted yield | 1.02 % | **71.5 %** |
| **M3 yield-aware, screen + verify (ours)** | predicted yield, shortlist verified | 0.96 % | **88.4 %** |

The comparison is deliberately against a **steelmanned** baseline. M2 is what a competent
MEMS designer actually does — offset the mask for known etch bias — and it is centred
correctly. It still loses, because it is blind to *sensitivity*.

**Independent verification.** Because the physics is analytical, we can brute-force the
entire 115,998-design candidate pool by Monte Carlo and check where our pick really ranks:

```
best achievable yield : 89.1 %
yield of our pick     : 87.5 %   (rank 2 of 115,998)
```

An FEM-based pipeline cannot perform this check at any budget. The reduced-order model is
not only a concession to compute — it is what makes the verification possible.

---

## Validation against published measured devices

Everything else in this project validates one model against another — the surrogate against
the Monte Carlo, the Monte Carlo against the reduced-order physics, the physics against its
own closed-form limits. COMSOL would not break that loop either; it is still simulation.
**Measured silicon is what breaks it.**

Given only the geometry the authors report:

| Device | Measured | Model | Error |
|---|---|---|---|
| Nguyen 1997 (tutorial), 100 MHz CC beam | 100.0 MHz | 99.77 MHz | **−0.23 %** |
| Lin et al. 2004b, CC beam | 9.34 MHz | 9.94 MHz | +6.42 % |
| Wang et al. 2000, free-free beam | 92.0 MHz | 99.16 MHz | +7.79 % |

Mean error **+4.66 %**, and — importantly — *consistently high*. That is the expected
signature of Euler–Bernoulli with rigid anchors: real anchors are compliant, so real devices
resonate lower. A single anchor-compliance factor k = 0.9566 brings the median error to
3.11 %.

**The conclusion is invariant to this correction.** k is a constant multiplier, so it
rescales every candidate design identically and cancels out of the yield comparison
entirely. Anchor-compliance uncertainty cannot threaten the headline result.

Two further published devices (Pourkamali et al. 2003, single-crystal lateral beams) are
reported in `results/validation_published.csv` but excluded from the fit: their errors are
−31.6 % and +34.0 %, scattering in *both* directions, which is the signature of an ambiguous
width/thickness reporting convention rather than a physics error. They are shown rather than
hidden.

### Validating the variation model, not just the physics

More important than any nominal-frequency match. A published process study reports that an
edge-bias variation of ±0.1 µm shifts a nominal 57 MHz device by ±2.6 MHz (±4.56 %, or
45,600 ppm). Our model gives **2.60 MHz (4.56 %)**, at an implied linewidth of 2.19 µm —
physically sensible for a 57 MHz polysilicon flexural beam.

Stated precisely: this validates the *functional form* `df/f = dw/w`, not an independently
reported geometry, because the source quotes a percentage rather than a linewidth. It is
still the only external check available on the part of this work most exposed to the
objection that the noise model was invented.

Independent support for the thickness term: a 2025 wafer-level study measuring **460 devices
on one SOI wafer** with a 2 ± 0.5 µm device layer confirms that device-layer thickness
variation drives the frequency distribution across a wafer, and that the ratio of standard
deviation to mean frequency is constant across modes.

---

## 3D FEM anchoring — licence-free, in-repo

The reduced-order model is 1D Euler–Bernoulli. The threat is not that it is wrong on
average — it is that its error might **vary across the design box**, because the competing
methods select from different regions (M1 sits at slenderness 53, M3 at 27.7). If ROM error
were slenderness-dependent, part of the yield gap could be a modelling artefact.

Settled directly, with 3D linear elasticity on quadratic serendipity hexahedra
(`src/fem.py`, scikit-fem — no licence, runs anywhere):

| Design | Slenderness | ROM | FEM | Error |
|---|---|---|---|---|
| M1 nominal (literature) | 53.4 | 1011.96 kHz | 1022.27 kHz | −1.01 % |
| M2 bias-compensated | 33.4 | 1035.90 kHz | 1042.94 kHz | −0.68 % |
| **M3 yield-aware (ours)** | 27.7 | 1020.72 kHz | 1022.59 kHz | **−0.18 %** |

**ROM error spread across the three designs: 0.83 pp. Yield gap being explained: 85 pp.**
A sub-1 % modelling difference cannot manufacture an 85-point yield gap. The comparison is
not a modelling artefact.

Mesh convergence is reported rather than assumed (`results/fem_convergence.csv`): trilinear
elements shear-lock badly and were rejected; quadratic serendipity converges to within
0.3 % of the ROM by 16×3×3. Across slenderness 10–80 the mean ROM error is 1.2 %, rising to
5 % only for stubby beams (L/w = 10) that no method selects.

*Why scikit-fem:* a commercial-solver result is a CSV a reviewer must take on trust. This runs
inside the same one-command pipeline, on any machine, with no licence — so the FEM check is
*reproducible* rather than merely reported.

We staged a 40-point COMSOL cross-check (`src/comsol_points.py`, `comsol_points.csv`) before
discovering the institutional licence had expired. It was never on the critical path, and its
absence costs nothing: the anchoring is complete, and an open-source check a reviewer can
re-run is worth more here than a commercial one they cannot. The staging is left in the
repository so the cross-check can be run by anyone who does have a seat.

---

## Process-engineering analysis

Three things a MEMS process engineer would actually ask for, none of which the AI-for-MEMS
literature reports.

### Process capability, in industry's own language

| Design | Cp | Cpk | Yield | ppm defective |
|---|---|---|---|---|
| M1 nominal | 0.13 | **−0.61** | 3.4 % | 965,820 |
| M2 bias-compensated | 0.33 | 0.33 | 68.2 % | 318,359 |
| M3a surrogate only | 0.48 | 0.21 | 71.5 % | 285,156 |
| **M3 ours** | **0.52** | **0.49** | **88.4 %** | **116,211** |

M1's *negative* Cpk means its process centre sits outside the spec band entirely. None reach
the industrial Cpk ≥ 1.33 threshold at this spec — which is precisely why production MEMS
timing references are actively trimmed. The point is the ordering, and how far it moves
without changing the process at all.

### Which parameter is costing the yield (Sobol variance attribution)

Total-effect indices, Saltelli/Jansen estimators:

| Parameter | M2 (industry) | M3 (ours) |
|---|---|---|
| residual stress | 46.4 % | 52.2 % |
| sidewall taper | **35.6 %** | **14.3 %** |
| Young's modulus | 8.5 % | 21.3 % |
| lateral etch bias | 7.1 % | 8.0 % |
| anchor undercut | 2.4 % | 4.1 % |
| SOI thickness | 0.0 % | 0.0 % |
| **total var(log₁₀ f)** | **4.40 × 10⁻⁵** | **1.74 × 10⁻⁵** |

Read the last row first: M3 cuts total frequency variance by **2.5×**. The attribution shows
the mechanism — it suppresses the sidewall-taper contribution from 35.6 % to 14.3 % by
choosing a wider beam on a thinner device layer, since taper removes an absolute
`h·tan(α)` from the width and a wider beam dilutes it. **The optimiser rediscovered a
fabrication strategy a process engineer would recognise**, without being told the mechanism.

### Tolerance allocation — the inverse problem

Hold the design, solve for the process. This is the question that sets equipment budgets:

| Target yield | Process must tighten to | Etch-bias σ | Taper σ |
|---|---|---|---|
| 95 % | 0.80× current σ | 15.0 → 11.9 nm | 0.15 → 0.12° |
| 99 % | 0.59× current σ | 15.0 → **8.9 nm** | 0.15 → **0.09°** |

That is an actionable equipment specification, not an abstract number.

### Does the conclusion survive being wrong about the process?

The Sobol attribution shows residual stress dominates — and residual stress is also the
least well justified row in `PROCESS_SPEC`. That combination is exactly what a reviewer
should attack, so we attacked it first: every σ scaled 0.5× and 2× in turn, 13 variants.

**M3 wins 13 of 13, by a margin of 15.8 to 31.0 percentage points.** The worst case is
doubling residual stress — the dominant *and* least-defensible parameter — and the ordering
still holds. The conclusion does not depend on the process table being right.

---

## Surrogate accuracy

Predicting the **as-fabricated mean frequency**, on 4,556 held-out designs:

| Model | MAPE | Systematic bias |
|---|---|---|
| L1 nominal surrogate, at its own task (nominal *f*) | 2.15 % | — |
| L1 nominal surrogate, asked for the fabricated mean | 6.56 % | **+6.33 %** |
| L2 bias-compensated physics (no ML) | 0.40 % | +0.06 % |
| **L3 variation-aware surrogate (ours)** | **0.43 %** | −0.08 % |

L1's +6.33 % bias is the whole problem in one number: it is not noisy, it is *wrong in a
consistent direction*, because it models a device that was never built.

L3 matches the deterministic L2 physics on the mean **and additionally predicts spread and
yield**, which neither baseline can produce at all.

Yield prediction (the quantity that drives design selection):

| Model | MAE | r (all) | r (viable designs) |
|---|---|---|---|
| MLP, multi-output | 1.01 pp | 0.979 | 0.954 |
| Gradient boosting, per-target | 3.65 pp | 0.800 | 0.580 |

The gradient-boosting model is a deliberate structural control: it confirms the result is
not an artefact of one model family, and shows the shared multi-output representation
matters on the rare high-yield region.

---

## Calibrated uncertainty

Split conformal prediction gives finite-sample, distribution-free coverage. Measured on
the held-out test split:

| Target | Constant width | Normalised width |
|---|---|---|
| 80 % | 80.7 % | 80.6 % |
| 90 % | 90.6 % | 90.6 % |
| 95 % | 95.8 % | 95.1 % |
| 99 % | 99.2 % | 99.2 % |

No published MEMS surrogate reports whether it knows when it is wrong. A mean error is not
actionable inside a design loop; a calibrated interval tells you when to fall back to FEM.

At the 99 % level the constant-width interval is 5.3× wider than the normalised one
(0.092 vs 0.017 in log₁₀ *f*) — the heavy tail is concentrated in a few genuinely hard
designs, and locally adaptive intervals absorb it instead of inflating every prediction.

---

## Why the surrogate exists

**It does not replace FEM. It replaces the Monte Carlo.**

Ground truth for a single design is a 64-sample QMC sweep over process variation. The
surrogate maps a design straight to (mean, spread, yield) in one forward pass — **91×
faster** — which is what makes yield-aware search tractable inside an optimiser loop.

In the design search this compounds:

```
surrogate screens   115,998 candidates
              ->    shortlist of 64
              ->    16,384 exact evaluations to verify
brute force would need 29,695,488   (1,812x more)
```

Crucially, this framing means **the speedup claim is honest regardless of whether the
underlying physics is analytical or FEM**.

---

## Method

**Device.** Clamped–clamped in-plane flexural beam resonator, SOI. Euler–Bernoulli
fundamental mode, axial residual-stress correction, and electrostatic spring softening
evaluated at the *statically deflected* equilibrium rather than the undeflected position.
All limits verified against closed form in `tests.py`.

**Process variation.** Six perturbations, each a stated modelling assumption collected in
one table (`src/variation.py: PROCESS_SPEC`): lateral etch bias, sidewall taper, SOI
thickness, anchor undercut, residual stress, and elastic-modulus scatter. Etch bias
couples beam width and gap with *opposite sign* — the beam narrows while the gap widens by
the same amount — which is physical and is the dominant term.

**Sampling.**
- Sobol rather than Latin hypercube: better space-filling in 5-D, and extensible.
- Log-space for the geometric variables, since *f*₀ ~ *w*/*L*² is multiplicative.
- Quasi-Monte Carlo for the inner variation loop: ~64 QMC samples reach the accuracy of
  ~500 random draws.
- Common random numbers across all designs, so design-to-design *differences* — the
  quantity the optimiser acts on — are not swamped by sampling noise.
- Two strata: a uniform sweep for global coverage, plus an importance-sampled batch near
  the target frequency. The screen uses only the closed-form nominal frequency, so it
  leaks no information about variation, spread, or yield.

**Residual learning.** The surrogate predicts
`log₁₀(mean fabricated f) − log₁₀(nominal f)` rather than the frequency itself. The
closed-form nominal frequency is free, so subtracting it costs nothing and removes three
decades of dynamic range from the target. **This single change cut error from 7.71 % to
0.43 %** — an 18× improvement — and tightened conformal intervals 33×.

**Model.** A 3×128 MLP from scikit-learn, targets standardised internally. Deliberately
small and standard: the contribution is the target formulation, not architecture tuning.

---

## Stated limitations

Written here rather than buried, because an honest bound is worth more than a hedge.

1. **Reduced-order physics.** Euler–Bernoulli assumes no shear deformation or rotary
   inertia, and rigid anchors. Real anchor compliance lowers *f*₀ by roughly 1–3 %. A
   40-point COMSOL anchoring study (`src/comsol_points.py` selects the geometries; the
   results CSV ships in `data/` when available) quantifies this; the method is unchanged
   by it, since the surrogate targets a Monte Carlo, not an FEM solve.
2. **The variation table is assumed, not measured.** Values are order-of-magnitude figures
   typical of SOI-MEMS processes. Substituting real wafer-level metrology is the single
   highest-value change available to this work.
3. **Independent draws.** Each fabricated copy is sampled independently. Real wafers carry
   correlated systematic components; this is conservative for within-wafer spread and
   optimistic lot-to-lot.
4. **QMC and yield.** Quasi-Monte Carlo converges well for the mean and spread, which are
   smooth, but its advantage is reduced for yield, which is a discontinuous indicator
   function.
5. **One device family.** The formulation is device-agnostic, but only the clamped–clamped
   beam is demonstrated.

---

## Layout

```
src/physics.py       reduced-order resonator model, fully vectorised
src/variation.py     process-variation model + QMC common-random-number block
src/dataset.py       Sobol + stratified sampling, three prediction levels
src/surrogate.py     nominal / variation-aware / gradient-boosting models
src/conformal.py     split conformal prediction, ~30 lines, numpy only
src/design.py        M1/M2/M3 selection + exhaustive verification
src/figures.py       plain-English figures
tests.py             15 verification checks
run_all.py           one-command reproduction
results/             all outputs, including results.json
```

## Data & code availability

Everything required to reproduce every reported number is in this repository. The dataset
is *generated*, not downloaded — `run_all.py` rebuilds all 1.46 M physics evaluations from
a fixed seed in about five seconds, so the data is exactly as portable as the code.
