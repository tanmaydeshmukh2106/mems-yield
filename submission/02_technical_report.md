# Variation-Aware, Uncertainty-Calibrated Surrogate Models for MEMS Resonator Design

Tanmay Deshmukh · 24BVD0091 · Vellore Institute of Technology, Vellore
Mentor: Dr Rajan Kumar Pandey, Professor, Micro & Nanoelectronics, SENSE, VIT Vellore · IEEE Senior Member 90887906
ISMC 2026, Track 2 — AI for MEMS · data-driven process & yield optimization · `github.com/tanmaydeshmukh2106/mems-yield`

The AI-for-MEMS literature follows one template: sweep a finite-element (FEM) model over nominal
geometry, train a network, report a 10³–10⁵× speedup, optimise with it [1–3]. Every training
point in that pipeline assumes perfect fabrication, so what the network learns is
*f*(nominal geometry).

Real SOI and DRIE processes introduce etch bias, sidewall taper, thickness tolerance, undercut
and residual stress. Since *f₀ ∝ w/L²*, sub-micron dimensional error becomes percent-level
frequency error. The failure mode is adverse selection: an optimiser driven by a nominal
surrogate climbs to the peak of the nominal landscape, which is also the point of greatest
sensitivity to error.

Variation-aware and yield-aware design is established practice in analog and photonic IC design
[4–6], and conformal prediction for neural surrogates is active in scientific machine learning
[7,8]. We claim neither as our invention, and we state the gap as a search result rather than a
fact: we found no application of either to MEMS. Our contribution is the transfer, and the
demonstration that it changes design decisions rather than only accuracy figures.

| | Contribution |
|:--|:--|
| C1 | A MEMS surrogate trained on the *distribution* of as-fabricated performance — mean, spread, yield — rather than nominal frequency, to our knowledge the first. It replaces the Monte Carlo, the repeated re-simulation used to estimate scatter, not the FEM solve. |
| C2 | Quantified evidence that nominal-geometry optimisation actively selects worse designs, measured against the strongest version of current industrial practice rather than a weak one. |
| C3 | Calibrated uncertainty on a MEMS surrogate: predictions carry intervals whose hit rate is guaranteed, and the measured rate lands within 0.8 pp of the promise at every level. |
| C4 | A physics-residual target formulation for MEMS surrogates: 7.71 % → 0.43 % error, an 18× gain at no additional cost. |
| C5 | A process-engineering layer — Sobol attribution, Cpk/ppm, tolerance allocation — not reported in the AI-for-MEMS surrogate work we surveyed. |

Every statement of precedence here follows from an August 2026 literature search and is stated as
*to our knowledge*. A negative literature result cannot be proven and we invite correction; no
quantitative result depends on it.

## Methodology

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

The device is a clamped–clamped in-plane flexural beam resonator on SOI. Its model chain is kept
separable so that any discrepancy can be attributed to a specific physical effect: the
Euler–Bernoulli fundamental mode with β₁L = 4.730, giving `f₀ = 1.0279 (w/L²)·√(E/ρ)`; an axial
residual-stress correction `f = f₀·√(1 + 0.2952 (σ/E)(L/w)²)`; and electrostatic spring softening
evaluated at the statically deflected equilibrium, solving `u(1−u)² = λ` by damped Newton with
pull-in at λ = 4/27. Every closed-form limit is unit-tested — thickness independence for in-plane
vibration, reduction to Euler–Bernoulli at zero stress and zero bias, monotonicity of stress and
bias effects, pull-in validity bounds — in 21 checks that ship with the code.

## Datasets

The dataset is generated rather than downloaded, rebuilt from a fixed seed in about five seconds,
which makes it exactly as portable and as auditable as the code itself.

Designs are drawn over *L* 100–500 µm, *w* 2–12 µm, *h* 15–35 µm, *g* 1–4 µm, *V* 5–60 V, with a
DRIE aspect-ratio limit of *h/g* ≤ 30 rejecting the unmanufacturable. Six perturbations model the
process, each an explicitly stated assumption collected in one table:

| Perturbation | Mean | σ |
|:--|--:|--:|
| lateral etch bias, per sidewall | 50 nm | 15 nm |
| sidewall taper angle | 0.30° | 0.15° |
| SOI device-layer thickness | 0 | 250 nm |
| anchor undercut | 500 nm | 300 nm |
| residual axial stress | 0 | 10 MPa |
| Young's modulus | 0 | 1.5 GPa |

Etch bias couples beam width and gap with opposite sign: the beam narrows by 2δ while the gap
widens by the same amount. Sidewall taper removes `h·tan α` from the effective mid-height width,
coupling thickness into the width error.

Sampling choices each have a reason. Sobol rather than Latin hypercube, for better space-filling
in five dimensions and because it extends without regeneration. Log-space for the geometric
variables, since *f₀ ∝ w/L²* is multiplicative. Quasi-Monte-Carlo on the inner variation loop,
where roughly 64 quasi-random samples reach the accuracy of 500 pseudo-random ones. Common random
numbers across designs, so that design-to-design differences, which is what the optimiser acts on,
are not swamped by sampling noise. And a stratified second batch near the target frequency,
screened on nominal frequency alone so that it leaks nothing about variation, spread or yield.

The result is 1.46 M physics evaluations in about five seconds on a laptop CPU. The equivalent
commercial-FEM sweep at 30 s per solve would take roughly 1.4 years, which is why the
reduced-order model is a requirement rather than a shortcut.

## Model architecture

Three levels of prediction are compared, so that the baseline is the strongest form of current
practice rather than one built to lose. L1 is the literature template: an MLP mapping nominal
geometry to nominal *f*. L2 is deterministic physics evaluated at the *mean* as-fabricated
geometry, which is standard industrial practice — offsetting the mask for known etch bias — and
uses no machine learning at all. L3 is ours, mapping nominal geometry to a residual log-shift, a
log spread and a logit yield.

The residual formulation is what carries the accuracy. L3 predicts
`log₁₀(mean fabricated f) − log₁₀(nominal f)` rather than the frequency; since the closed-form
nominal frequency is free, subtracting it costs nothing and removes three decades of dynamic
range, leaving a smooth target of order 10⁻².

Inputs for all models are log₁₀*L*, log₁₀*w*, log₁₀*h*, log₁₀*g* and *V*, standardised. The
network is a 3 × 128 ReLU MLP trained with Adam at lr 10⁻³ for at most 400 epochs, early stopping
with patience 20 on a 10 % internal split; 13,663 training designs, about 60 s on CPU for all
three models. A per-target gradient-boosting model serves as a structural control from a different
family. Full hyperparameter, feature and target tables appear in the companion document. No width,
depth or learning-rate search was performed, deliberately, so that the contribution reads as the
target formulation rather than architecture tuning. The split is 60/20/20, disjoint and seeded,
and the calibration portion is never seen during fitting, which is what makes the conformal
coverage guarantee valid rather than merely plausible.

## Results

Predicting the as-fabricated mean frequency on 4,556 held-out designs:

| Model | MAPE | Systematic bias |
|:--|--:|--:|
| L1 at its own task (nominal *f*) | 2.15 % | — |
| L1 asked for the fabricated mean | 6.56 % | **+6.33 %** |
| L2 bias-compensated physics, no ML | 0.40 % | +0.06 % |
| **L3 ours** | **0.43 %** | −0.08 % |

L1's +6.33 % is the whole problem in one number. It is not noise but a consistent directional
error, because the model describes a device that was never built. L3 matches deterministic L2
physics on the mean and additionally supplies spread and yield, which neither baseline produces at
all. On yield itself the MLP reaches 1.01 pp MAE with r = 0.979, against 3.65 pp and r = 0.800 for
gradient boosting, confirming the result is not an artefact of one model family.

Split conformal prediction turns a point prediction into an interval with a guaranteed hit rate,
assuming nothing about the model, the errors, or their distribution. If it promises 90 %, then
90 % of true values should land inside, and they do:

| Target | Constant width | Normalised width |
|--:|--:|--:|
| 80 % | 80.7 % | 80.6 % |
| 90 % | 90.6 % | 90.6 % |
| 95 % | 95.8 % | 95.1 % |
| 99 % | 99.2 % | 99.2 % |

At the 99 % level the constant-width interval is 5.3× wider than the normalised one, so the heavy
tail sits in a few genuinely hard designs and locally adaptive intervals absorb it rather than
inflating every prediction.

The design comparison itself, with all four methods scored by a fresh 1024-sample Monte Carlo on
an unseen seed:

| Method | Fab. mean | Spread | Cpk | Yield | ppm def. |
|:--|--:|--:|--:|--:|--:|
| M1 nominal, literature | 0.916 MHz | 4.07 % | −0.61 | **3.4 %** | 965,820 |
| M2 bias-compensated, industry | 1.000 MHz | 1.53 % | 0.33 | **68.2 %** | 318,359 |
| M3a yield-aware, surrogate only | 1.009 MHz | 1.02 % | 0.21 | 71.5 % | 285,156 |
| **M3 screen + verify, ours** | 1.001 MHz | **0.96 %** | **0.49** | **88.4 %** | **116,211** |

M1's 3.4 % overstates the case if quoted alone, and we would rather decompose it than be asked
to. Its process centre sits 8.4 % off target, because a nominal surrogate never modelled
systematic etch bias; centred on target with its own spread it would reach 28.8 %. That first
failure is the one industry already corrects, which is precisely what M2 does. **M2 is therefore
the honest comparison, and 20 of the 85 points survive it** — a gap attributable to sensitivity
alone, 1.53 % spread against 0.96 %.

The surrogate screens 115,998 candidates down to 64, verified with 16,384 exact evaluations, or
1,812× fewer than brute force. Scoring the entire pool exhaustively confirms our selection ranks
second of 115,998, at 87.5 % against a best achievable 89.1 %.

Sobol attribution shows M3 carrying 2.5× less total frequency variance, 4.40 → 1.74 × 10⁻⁵, and
reveals the mechanism: the sidewall-taper share falls from 35.6 % to 14.3 %, because taper removes
an absolute `h·tan α` from the width and a wider beam on a thinner layer dilutes it. The method
likewise selects a bias far below pull-in, where scatter would more than double. Neither strategy
was supplied to it. Inverting the problem gives an equipment specification: 99 % yield requires
the process tightened to 0.59× current σ, etch bias 15 → 8.9 nm. Full tables are in the companion
document.

## Validation

Against measured silicon, the model is given only the geometry the original authors report, with
no fitting and no tuning:

| Published device | Measured *f* | Our model | Error | In fit |
|:--|--:|--:|--:|:-:|
| Nguyen 1997, 100 MHz clamped–clamped beam | 100.0 MHz | 99.77 MHz | **−0.23 %** | yes |
| Lin et al. 2004, clamped–clamped beam | 9.34 MHz | 9.94 MHz | +6.42 % | yes |
| Wang et al. 2000, free–free beam | 92.0 MHz | 99.16 MHz | +7.79 % | yes |

Mean error over the three is +4.66 %, consistently high, which is the signature of
Euler–Bernoulli with rigid anchors: real anchors flex, so real devices resonate lower. A single
compliance factor k = 0.9566 brings median error to 3.11 %, and the conclusion is invariant to it,
since a constant multiplier rescales every design identically and cancels from the yield
comparison. Two further published devices, Pourkamali 2003's single-crystal lateral beams, miss by
+34.0 % and −31.6 %, in opposite directions, which is the signature of an ambiguous
width/thickness convention rather than a physics error. They are excluded from the fit and
reported in full rather than dropped.

Against a published process study, more important than any frequency match because the variation
model is the part most exposed to the objection that the noise was invented: a published study
reports ±0.1 µm of edge bias shifting a nominal 57 MHz device by ±2.6 MHz, or 4.56 %; our model
gives 2.60 MHz, 4.56 %. Stated precisely, this validates the functional form `df/f = dw/w` rather
than an independent geometry, since the source quotes a percentage and not a linewidth. A separate
wafer-level study of 460 devices on one SOI wafer supports the thickness term.

Against 3D finite elements, the reduced-order model (ROM) is one-dimensional, so we check it
against a full 3D solve. The threat is specific: the three methods select designs from different
regions of the design box, so a geometry-dependent ROM error could make part of the yield gap a
modelling artefact. Run in-repo with scikit-fem, no commercial solver required:

| Design | Slenderness *L/w* | ROM | 3D FEM | Error |
|:--|--:|--:|--:|--:|
| M1 nominal | 53.4 | 1011.96 kHz | 1022.27 kHz | −1.01 % |
| M2 bias-compensated | 33.4 | 1035.90 kHz | 1042.94 kHz | −0.68 % |
| **M3 ours** | 27.7 | 1020.72 kHz | 1022.59 kHz | **−0.18 %** |

An error spread of 0.83 pp cannot produce an 85 pp yield gap, so the comparison is not a modelling
artefact. Mesh convergence is reported rather than assumed; trilinear elements shear-locked and
were rejected in favour of quadratic serendipity.

Against wrong assumptions, Sobol attribution shows residual stress dominating the variance, and
residual stress is also the least justified row in the process table, which makes it the right
thing to attack first. Scaling every σ by 0.5× and 2× in turn gives thirteen variants; M3 wins all
thirteen by a margin of 15.8 to 31.0 pp, the worst case being a doubling of that same dominant
parameter. The conclusion does not rest on the process table being right.

## Reproducibility

Every number in this report can be checked from scratch in under three minutes on a laptop with
`pip install -r requirements.txt && python run_all.py`. There is no dataset to download and none
to take on trust: it is generated from a fixed random seed, so the training data cannot have been
curated to favour the result, and a reviewer re-running obtains the identical 1.46 M samples. Six
pinned dependencies, no GPU, no commercial solver. `tests.py` runs 21 verification checks,
`src/fem.py` reproduces the finite-element anchoring, and `notebooks/demo.ipynb` executes the
argument interactively on a free hosted runtime. All randomness is seeded, the candidate pool uses
a different seed from training, and final scoring uses a fresh unseen seed. Every reported number
is written to `results/results.json`.

**References** — [1] *Microsyst. Nanoeng.* 2026. [2] *Microsyst. Nanoeng.* 2024. [3] *Sens.
Actuators A* 2023. [4] PoBO, chance-constrained yield-aware optimization of photonic ICs.
[5] RobustAnalog, variation-aware analog design via multi-task RL. [6] Distributionally robust
circuit design under variation shifts. [7] Conformal prediction for neural operators, 2026.
[8] UQ of surrogate models using conformal prediction, *MLST*. [9] Bannon, Clark & Nguyen,
*IEEE JSSC* 35(4):512–526, 2000. [10] *J. Sens. Sens. Syst.* 14:89, 2025.
