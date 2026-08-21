# Variation-Aware, Uncertainty-Calibrated Surrogate Models for MEMS Resonator Design

**ISMC 2026 · Track 2 — AI for MEMS** · sub-track: *data-driven process & yield optimization* (primary); *AI-accelerated surrogate simulation* and *open datasets, benchmarks & tools* (secondary)

**Team** Tanmay Deshmukh, 24BVD0091, Vellore Institute of Technology, Vellore  
**Faculty mentor** Dr. Rajan Kumar Pandey, Professor, Dept. of Micro & Nanoelectronics, SENSE, VIT Vellore — **IEEE Senior Member**, no. 90887906  
**Repository** `github.com/tanmaydeshmukh2106/mems-yield`

---

## 1 · Positioning and contribution

The AI-for-MEMS literature is dominated by one template: sweep a finite-element (FEM) model over
nominal geometry, train a network, report a 10³–10⁵× speedup, optimise with it [1–3]. Every training
point assumes perfect fabrication, so the learned function is *f*(nominal geometry).

Real SOI/DRIE processes introduce etch bias, sidewall taper, thickness tolerance, undercut and
residual stress. Since *f₀ ∝ w/L²*, sub-micron dimensional error becomes percent-level frequency
error. **The failure mode is adverse selection**: an optimiser driven by a nominal surrogate
climbs to the peak of the nominal landscape — also the point of maximum sensitivity to error.


**Relation to existing work.** Variation-aware and yield-aware design is established practice in
analog and photonic IC design [4–6]; conformal prediction for neural surrogates is active in
scientific ML [7,8]. We claim neither as our invention, and we state the gap as a search result
rather than a fact: **we found no application of either to MEMS**. **Our contribution is the
transfer of both into MEMS — where variation is larger and the sim-to-fab gap wider — and the
demonstration that the transfer changes design decisions, not merely accuracy figures.**

| | Contribution |
|:--|:--|
| **C1** | A MEMS surrogate trained on the *distribution* of as-fabricated performance (mean, spread, yield) rather than nominal frequency — to our knowledge the first. It replaces the **Monte Carlo** — the repeated re-simulation used to estimate scatter — not the FEM solve. |
| **C2** | Quantified evidence that nominal-geometry optimisation actively selects worse designs — measured against the strongest version of current industrial practice, not a weak one. |
| **C3** | Calibrated uncertainty on a MEMS surrogate: predictions come with intervals whose hit rate is guaranteed, and the measured rate lands within 0.8 pp of the promise at every level. We found no prior MEMS surrogate reporting it. |
| **C4** | A physics-residual target formulation for MEMS surrogates: **7.71 % → 0.43 %** error, 18×, at zero additional cost. |
| **C5** | A process-engineering layer — Sobol attribution, Cpk/ppm, tolerance allocation — not reported in the AI-for-MEMS surrogate work we surveyed. |

*Basis:* every statement of precedence here is the outcome of an August 2026 literature search,
stated as *to our knowledge* rather than established priority; a negative literature result
cannot be proven and we invite correction. **No quantitative result depends on them.**


## 2 · Methodology

```
   DESIGN SPACE                                    PROCESS SPACE
   L · w · h · g · V                               6 fabrication perturbations
   Sobol, log-scaled, + focus stratum              etch bias · taper · thickness
            │                                      undercut · stress · modulus
            └──────────────────┬───────────────────────────┘
                               ▼
   ┌───────────────────────────────────────────┐
   │ REDUCED-ORDER PHYSICS      ~3×10⁵ eval/s  │  Euler–Bernoulli
   │ src/physics.py                            │  → axial residual stress
   └───────────────────────────┬───────────────┘  → electrostatic softening at
                               ▼                     the deflected equilibrium
   ┌───────────────────────────────────────────┐
   │ QMC MONTE CARLO                           │  64 as-fabricated copies per
   │ src/variation.py                          │  design, common random numbers
   └───────────────────────────┬───────────────┘
                               ▼
        GROUND TRUTH:  mean f · spread · yield     22,773 × 64 = 1.46 M in ≈5 s
                               ▼
   ┌───────────────────────────────────────────┐
   │ SURROGATE                    (C1, C4)     │  → [residual shift, log spread,
   │ src/surrogate.py                          │     logit yield]   91× faster
   └───────────────────────────┬───────────────┘
                               ▼
   ┌───────────────────────────────────────────┐
   │ CONFORMAL CALIBRATION        (C3)         │  distribution-free coverage
   │ src/conformal.py                          │  guarantee
   └───────────────────────────┬───────────────┘
                               ▼
   ┌───────────────────────────────────────────┐
   │ YIELD-AWARE SEARCH           (C2)         │  screen 115,998 → shortlist 64
   │ src/design.py                             │  → exact Monte-Carlo verify
   └───────────────────────────┬───────────────┘
                               ▼
   ┌───────────────────────────────────────────┐
   │ PROCESS ANALYSIS             (C5)         │  Sobol · Cpk/ppm · tolerance
   │ src/analysis.py                           │  allocation
   └───────────────────────────────────────────┘
```

**Device.** Clamped–clamped in-plane flexural beam resonator on SOI. The model chain is kept
separable so any discrepancy can be attributed to a specific physical effect:

1. Euler–Bernoulli fundamental mode, β₁L = 4.730 : `f₀ = 1.0279 (w/L²)·√(E/ρ)`
2. axial residual-stress correction : `f = f₀·√(1 + 0.2952 (σ/E)(L/w)²)`
3. electrostatic spring softening evaluated at the **statically deflected** equilibrium, solving
   `u(1−u)² = λ` by damped Newton, with pull-in at λ = 4/27

Every closed-form limit is unit-tested (`tests.py`, 21 checks): thickness independence for
in-plane vibration, reduction to Euler–Bernoulli at zero stress and zero bias, monotonicity of
stress and bias effects, and pull-in validity bounds.

## 3 · Datasets

**The dataset is generated, not downloaded** — rebuilt from a fixed seed in ≈5 s, so it is
exactly as portable and as auditable as the code.

**Design space.** *L* 100–500 µm, *w* 2–12 µm, *h* 15–35 µm, *g* 1–4 µm, *V* 5–60 V. Designs
violating a DRIE aspect-ratio limit *h/g* ≤ 30 are rejected as unmanufacturable.

**Process space** — every value an explicitly stated assumption in one table
(`src/variation.py: PROCESS_SPEC`):

| Perturbation | Mean | σ |
|:--|--:|--:|
| lateral etch bias, per sidewall | 50 nm | 15 nm |
| sidewall taper angle | 0.30° | 0.15° |
| SOI device-layer thickness | 0 | 250 nm |
| anchor undercut | 500 nm | 300 nm |
| residual axial stress | 0 | 10 MPa |
| Young's modulus | 0 | 1.5 GPa |

Etch bias couples beam width and gap with **opposite sign** — the beam narrows by 2δ while the
gap widens by 2δ. Sidewall taper removes `h·tan α` from the effective mid-height width, coupling
thickness into the width error.

**Sampling decisions**, each for a stated reason: **Sobol** over Latin hypercube (better
space-filling in 5-D, extensible); **log-space** for the geometric variables since *f₀ ∝ w/L²* is
multiplicative; **QMC** for the inner variation loop (~64 quasi-random ≈ ~500 pseudo-random);
**common random numbers** across designs, so design-to-design differences are not swamped by
sampling noise; and **stratified sampling** screened on nominal frequency only, so it leaks no
information about variation, spread or yield.

Result: **1.46 M physics evaluations in ≈5 s** (≈3×10⁵ /s, vectorised NumPy). The equivalent
commercial-FEM sweep at 30 s/solve would take ≈1.4 years — the reduced-order model is a
requirement, not a shortcut.

*Stated simplifications.* Fabricated copies are drawn independently; real wafers carry
correlated systematic components. QMC converges well for mean and spread but its advantage is
reduced for yield, a discontinuous indicator function.

## 4 · Model architecture

Three levels of prediction, so the baseline is the **strongest form of current practice**, not a
weak one built to lose:

- **L1 nominal** — MLP: nominal geometry → nominal *f*. The literature template.
- **L2 bias-compensated** — deterministic physics at the *mean* as-fabricated geometry. Standard
  industrial practice (mask offset for known etch bias). No ML.
- **L3 ours** — MLP: nominal geometry → [residual log-shift, log spread, logit yield].

**Physics-residual learning (C4).** L3 predicts `log₁₀(mean fabricated f) − log₁₀(nominal f)`
rather than the frequency. The closed-form nominal frequency is free, so subtracting it costs
nothing and removes three decades of dynamic range, leaving a smooth target of order 10⁻².

**Inputs** (all models, standardised): log₁₀*L*, log₁₀*w*, log₁₀*h*, log₁₀*g*, *V*. **L3 outputs**
(standardised internally): residual log-shift, log₁₀ spread, logit yield. **Network**: 3 × 128 ReLU
MLP (scikit-learn), Adam, lr 10⁻³, ≤400 epochs, early stopping patience 20 on a 10 % internal split.
**Training**: 13,663 designs, ≈60 s on CPU for all three models. A per-target gradient-boosting
model is trained as a structural control from a different model family. Full hyperparameter,
feature and target tables are in the companion document.

The architecture is deliberately plain so the contribution reads as the **formulation, not
architecture tuning** — no width, depth or learning-rate search was performed. Split 60 / 20 / 20,
disjoint and seeded; the calibration split is never seen during fitting, which is what makes the
conformal coverage guarantee valid rather than merely plausible.

## 5 · Results

*Figures, full tables, mesh convergence and the 13-variant robustness sweep are in the
accompanying* **Results & Validation** *document.*

### 5.1 Surrogate accuracy — 4,556 held-out designs

Predicting the **as-fabricated mean frequency**:

| Model | MAPE | Systematic bias |
|:--|--:|--:|
| L1 at its own task (nominal *f*) | 2.15 % | — |
| L1 asked for the fabricated mean | 6.56 % | **+6.33 %** |
| L2 bias-compensated physics (no ML) | 0.40 % | +0.06 % |
| **L3 ours** | **0.43 %** | −0.08 % |

L1's +6.33 % is the whole problem in one number: not noise, but a consistent *directional*
error, because it models a device that was never built. L3 matches deterministic L2 physics on
the mean **and additionally predicts spread and yield**, which neither baseline produces at all.

Yield prediction: MLP MAE 1.01 pp, r = 0.979 (0.954 on viable designs); gradient boosting
3.65 pp, r = 0.800 — confirming the result is not an artefact of one model family.

### 5.2 Calibrated uncertainty (C3)

Split conformal prediction turns a point prediction into an interval with a *guaranteed* hit
rate, assuming nothing about the model, the errors, or their distribution. If it promises 90 %,
then 90 % of true values should land inside — and they do:

| Target | Measured (constant width) | Measured (normalised) |
|--:|--:|--:|
| 80 % | 80.7 % | 80.6 % |
| 90 % | 90.6 % | 90.6 % |
| 95 % | 95.8 % | 95.1 % |
| 99 % | 99.2 % | 99.2 % |

At 99 % the constant-width interval is 5.3× wider than the normalised one: the heavy tail is
concentrated in a few genuinely hard designs, and locally adaptive intervals absorb it rather
than inflating every prediction.

### 5.3 Design selection — the headline (C2)

Four methods, scored by the same referee: a fresh 1024-sample Monte Carlo on an **unseen seed**.

| Method | Fab. mean | Spread | Cpk | **Yield** | ppm def. |
|:--|--:|--:|--:|--:|--:|
| M1 nominal — *literature* | 0.916 MHz | 4.07 % | −0.61 | **3.4 %** | 965,820 |
| M2 bias-compensated — *industry* | 1.000 MHz | 1.53 % | 0.33 | **68.2 %** | 318,359 |
| M3a yield-aware, surrogate only | 1.009 MHz | 1.02 % | 0.21 | 71.5 % | 285,156 |
| **M3 screen + verify — ours** | 1.001 MHz | **0.96 %** | **0.49** | **88.4 %** | **116,211** |

The surrogate screens 115,998 candidates to a shortlist of 64, verified with 16,384 exact
evaluations — **1,812× fewer** than brute force. Exhaustive Monte Carlo over the full pool
confirms our selection ranks **2nd of 115,998** (87.5 % vs 89.1 % best achievable).

### 5.4 Process-engineering layer (C5)

Sobol attribution shows **M3 carries 2.5× less total frequency variance** (4.40 → 1.74 × 10⁻⁵),
and reveals the mechanism: the sidewall-taper share falls from **35.6 % to 14.3 %**, because taper
removes an absolute `h·tan α` from the width and a wider beam on a thinner layer dilutes it —
*a fabrication strategy the optimiser was never told*. It likewise selects a bias far below
pull-in, where scatter would more than double. Inverting the problem yields an equipment
specification: 99 % yield needs etch-bias σ tightened 15 → 8.9 nm. Full tables in the
*Results & Validation* document.

## 6 · Validation

### 6.1 Calibration against measured silicon

The model is given **only the geometry the original authors report** — no fitting, no tuning:

| Published device | Material | Measured *f* | Our model | Error | In fit |
|:--|:--|--:|--:|--:|:-:|
| Nguyen 1997, 100 MHz clamped–clamped beam | polysilicon | 100.0 MHz | 99.77 MHz | **−0.23 %** | yes |
| Lin et al. 2004, clamped–clamped beam | polysilicon | 9.34 MHz | 9.94 MHz | +6.42 % | yes |
| Wang et al. 2000, free–free beam | polysilicon | 92.0 MHz | 99.16 MHz | +7.79 % | yes |

Mean error over the three unambiguous devices is **+4.66 %**, *consistently high* — the signature
of Euler–Bernoulli with rigid anchors, since real anchors flex and real devices resonate lower. A
single compliance factor k = 0.9566 brings median error to 3.11 %. **The conclusion is invariant
to k**: a constant multiplier rescales every design identically and cancels from the yield
comparison. Two further published devices (Pourkamali 2003, single-crystal lateral beams) miss by +34.0 % and
−31.6 % — *opposite* directions, the signature of an ambiguous width/thickness convention rather
than a physics error. They are excluded from the fit and reported in full in the companion
document and in `results/validation_published.csv`, not dropped.

### 6.2 Calibration of the process-variation model

More important than any frequency match, because the variation model is the part most exposed to
the objection that the noise was invented:

A published process study reports that ±0.1 µm of edge bias shifts a nominal 57 MHz device by
**±2.6 MHz** (4.56 %); our model gives **2.60 MHz** (4.56 %). A separate wafer-level study of 460
devices on one SOI wafer independently supports the thickness term.

Stated precisely: this validates the *functional form* `df/f = dw/w`, not an independent geometry,
since the source quotes a percentage rather than a linewidth.

### 6.3 Cross-check against an independent simulator

The reduced-order model (ROM) — our fast analytical physics — is one-dimensional, so we check it
against a full 3D finite-element solve. The threat is specific: the three methods select designs
from *different regions* of the design box, so a geometry-dependent ROM error could make part of
the yield gap a modelling artefact. Run in-repo with scikit-fem, no commercial solver required:

| Design | Slenderness *L/w* | ROM | 3D FEM | Error |
|:--|--:|--:|--:|--:|
| M1 nominal | 53.4 | 1011.96 kHz | 1022.27 kHz | −1.01 % |
| M2 bias-compensated | 33.4 | 1035.90 kHz | 1042.94 kHz | −0.68 % |
| **M3 ours** | 27.7 | 1020.72 kHz | 1022.59 kHz | **−0.18 %** |

**ROM error spread 0.83 pp against an 85 pp yield gap** — the comparison is not a modelling
artefact. Mesh convergence is reported; trilinear elements shear-locked and were rejected.

### 6.4 Robustness to the process assumptions

Sobol attribution shows residual stress dominates the variance — and it is the least justified row
in the process table. Every σ scaled 0.5× and 2× in turn, 13 variants: **M3 wins 13 of 13**, margin
**15.8–31.0 pp**, the worst case being a doubling of that same dominant parameter. The conclusion
does not depend on the process table being right.

## 7 · Reproducibility

Every number in this report can be checked from scratch in under three minutes on a laptop:
`pip install -r requirements.txt && python run_all.py`. There is no dataset to download and none
to take on trust — it is *generated* from a fixed random seed, so the training data cannot have
been curated to favour the result, and a reviewer re-running obtains the identical 1.46 M samples.
Six pinned dependencies, no GPU, no commercial solver. `tests.py` runs 21 verification checks;
`src/fem.py` reproduces the finite-element anchoring; `notebooks/demo.ipynb` executes the argument
interactively on a free hosted runtime. All randomness is seeded, the candidate pool uses a
different seed from training, and final scoring uses a fresh unseen seed. Every reported number is
emitted to `results/results.json`.

---

**References** — [1] *Microsyst. Nanoeng.* 2026. [2] *Microsyst. Nanoeng.* 2024. [3] *Sens.
Actuators A* 2023. [4] PoBO, chance-constrained yield-aware optimization of photonic ICs.
[5] RobustAnalog, variation-aware analog design via multi-task RL. [6] Distributionally robust
circuit design under variation shifts. [7] Conformal prediction for neural operators, 2026.
[8] UQ of surrogate models using conformal prediction, *MLST*. [9] Bannon, Clark & Nguyen,
*IEEE JSSC* 35(4):512–526, 2000. [10] *J. Sens. Sens. Syst.* 14:89, 2025.
