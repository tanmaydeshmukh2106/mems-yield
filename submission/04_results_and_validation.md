# Results & Validation

**Designing MEMS for the Fab You Actually Have** — variation-aware, uncertainty-calibrated
surrogate models for MEMS resonator design
**ISMC 2026 · Track 2 — AI for MEMS** · sub-track: *data-driven process & yield optimization* (primary); *AI-accelerated surrogate simulation* and *open datasets, benchmarks & tools* (secondary)

Tanmay Deshmukh, 24BVD0091, Vellore Institute of Technology, Vellore
Mentor: Dr. Rajan Kumar Pandey, Professor, Micro & Nanoelectronics, SENSE, VIT Vellore — **IEEE Senior Member**, no. 90887906
Repository: `github.com/tanmaydeshmukh2106/mems-yield` · Interactive notebook: `notebooks/demo.ipynb`

---

Every figure and number below is emitted by `python run_all.py` (≈60 s on a laptop CPU) into
`results/`, and by `python src/fem.py` (≈2 min) for the finite-element study. A machine-readable
`results/results.json` carries all of it. Nothing here is hand-drawn or hand-tabulated.

**Four terms used throughout, in case they are unfamiliar:**

| Term | What it means here |
|:--|:--|
| **Monte Carlo sweep** | re-simulating one design many times with randomly perturbed dimensions, to see how much its performance scatters |
| **Surrogate** | a small neural network that predicts the outcome of that sweep directly, skipping the simulations |
| **Conformal prediction** | a calibration step that converts a point prediction into an interval with a *guaranteed* hit rate, assuming nothing about the model or the errors |
| **Sobol indices** | a decomposition apportioning the total output scatter among the input parameters — *which* parameter is responsible, and how much |


---

## 1 · Headline result

**Task.** Select a 1 MHz clamped–clamped SOI beam resonator with a ±1.5 % specification band.

**Referee.** All methods scored identically by a fresh 1024-sample Monte Carlo on a **random
seed none of them saw during fitting**, so no method is graded on the variation draws it was
trained against.

| Design method | Nominal *f* | Fab. mean | Spread | Cp | Cpk | **Yield** | ppm defective |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **M1** nominal surrogate — *the literature* | 1.000 MHz | 0.916 MHz | 4.07 % | 0.13 | −0.61 | **3.4 %** | 965,820 |
| **M2** bias-compensated — *industry practice* | 1.036 MHz | 1.000 MHz | 1.53 % | 0.33 | 0.33 | **68.2 %** | 318,359 |
| **M3a** yield-aware, surrogate argmax only | 1.031 MHz | 1.009 MHz | 1.02 % | 0.48 | 0.21 | 71.5 % | 285,156 |
| **M3** yield-aware, screen + verify — **ours** | 1.021 MHz | 1.001 MHz | **0.96 %** | **0.52** | **0.49** | **88.4 %** | **116,211** |

M1's *negative* Cpk means its process centre lies outside the specification band entirely.

**The decisive comparison is M2, not M1.** Offsetting the mask for known etch bias is standard
industrial practice and centres the distribution correctly; it still loses by 20 points, because
it is blind to *sensitivity* rather than to centring. Beating only M1 would be an easy target.

![Headline result](../mems-yield/results/fig1_headline.png)

*Two designs, same target frequency, same process. The bias-compensated industrial design (red)
has fat tails outside the spec band; the yield-aware design (blue) is concentrated inside it.*

**Independent verification by brute force.** Because the physics is analytical, the entire
candidate pool can be scored exhaustively by Monte Carlo — a check no FEM-based pipeline can
perform at any budget:

| | |
|:--|--:|
| candidate pool | 115,998 designs |
| best achievable yield | 89.1 % |
| yield of our selection | 87.5 % |
| **rank of our selection** | **2 of 115,998** |
| evaluations used (screen + verify) | 16,384 |
| evaluations for brute force | 29,695,488 |
| **search efficiency** | **1,812× fewer** |

## 2 · Why nominal targeting is not enough

![Yield landscape](../mems-yield/results/fig2_yield_landscape.png)

*Every design here lands within 3 % of 1 MHz as drawn. Their real-world yields span 0 % to 89 %.
Colour is as-fabricated spread. Hitting the target on paper carries almost no information about
manufacturability — which is precisely what a nominal-geometry surrogate optimises.*

## 3 · Surrogate accuracy — comparison to baselines

Predicting the **as-fabricated mean frequency** on 4,556 held-out designs:

| Model | MAPE | Systematic bias | Predicts spread? | Predicts yield? |
|:--|--:|--:|:-:|:-:|
| L1 at its own task (nominal *f*) | 2.15 % | — | no | no |
| L1 asked for the fabricated mean | 6.56 % | **+6.33 %** | no | no |
| L2 bias-compensated physics (no ML) | 0.40 % | +0.06 % | no | no |
| **L3 variation-aware — ours** | **0.43 %** | −0.08 % | **yes** | **yes** |

L1's **+6.33 % bias** is the problem in one number: not noise, but a consistent *directional*
error, because it models a device that was never built. L3 matches deterministic L2 physics on
the mean **and additionally supplies spread and yield**, which neither baseline produces at all.

**Yield prediction**, the quantity that actually drives design selection:

| Model | MAE | r (all designs) | r (viable designs) |
|:--|--:|--:|--:|
| MLP, multi-output — ours | **1.01 pp** | **0.979** | **0.954** |
| Gradient boosting, per-target — *structural control* | 3.65 pp | 0.800 | 0.580 |

The gradient-boosting model is a deliberate control from a different model family, confirming
the result is not an artefact of one architecture.

![Surrogate accuracy](../mems-yield/results/fig4_surrogate_accuracy.png)

*Predicted versus true yield on held-out designs. The surrogate replaces a 64-sample Monte Carlo
with a single forward pass, 91× faster.*

## 3b · Model architecture and training, in full

Everything needed to reproduce the models exactly. All values are the defaults in
`src/surrogate.py`; no hyperparameter search was performed, deliberately, so that the
contribution reads as the target formulation rather than architecture tuning.

| | L1 nominal *(baseline)* | **L3 variation-aware *(ours)*** | GB control |
|:--|:--|:--|:--|
| Estimator | `MLPRegressor` | `MLPRegressor` | `HistGradientBoostingRegressor` |
| Hidden layers | 128 – 128 – 128 | 128 – 128 – 128 | — (400 boosting iterations) |
| Activation | ReLU | ReLU | — |
| Optimiser | Adam | Adam | gradient boosting, lr 0.08 |
| Learning rate | 10⁻³ | 10⁻³ | 0.08 |
| Max epochs | 400 | 400 | 400 iterations |
| Early stopping | patience 20, 10 % internal validation | patience 20, 10 % internal validation | — |
| Inputs | 5 | 5 | 5 |
| Outputs | 1 | **3** | 3 (one model per target) |
| Input scaling | `StandardScaler` in pipeline | `StandardScaler` in pipeline | none needed (trees) |
| Output scaling | none | standardised internally | none |
| Random seed | 0 | 0 | 0 |

**Input features** (identical for all three models):

| # | Feature | Why this transform |
|--:|:--|:--|
| 1 | log₁₀ *L* (length) | *f₀ ∝ w/L²* is multiplicative, so log space linearises the target |
| 2 | log₁₀ *w* (width) | as above; *w* is also the vibration direction |
| 3 | log₁₀ *h* (device-layer thickness) | enters through sidewall taper and electrostatic area |
| 4 | log₁₀ *g* (capacitive gap) | enters through the electrostatic softening term |
| 5 | *V* (DC bias) | linear — it does not span decades |

**L3 output targets:**

| # | Target | Definition | Why this form |
|--:|:--|:--|:--|
| 1 | residual log-shift | log₁₀(mean fabricated *f*) − log₁₀(nominal *f*) | removes three decades of dynamic range against a free closed-form prior; **error 7.71 % → 0.43 %** |
| 2 | log spread | log₁₀ of the base-10 log standard deviation | keeps a positive quantity unbounded |
| 3 | logit yield | log(*y*/(1−*y*)), *y* clipped to [10⁻³, 1−10⁻³] | yield lives in [0,1]; the logit is unbounded and better conditioned |

**Data split** — 22,773 designs, disjoint and seeded:

| Split | Designs | Purpose |
|:--|--:|:--|
| Train | 13,663 (60 %) | fitting only |
| **Calibration** | 4,554 (20 %) | **conformal quantile only — never seen during fitting** |
| Test | 4,556 (20 %) | all reported metrics |

The train/calibration disjointness is not a stylistic choice: exchangeability between the
calibration and test splits is precisely the assumption that makes the conformal coverage
guarantee hold. Fitting on the calibration split would silently void it.

**Training cost:** ≈60 s on a laptop CPU for all three models. No GPU is used or required.

---

## 4 · Calibrated uncertainty

Split conformal prediction gives finite-sample, distribution-free coverage guarantees — no
assumption about the model, the residual distribution, or the noise.

| Target coverage | Measured (constant width) | Interval width | Measured (normalised) | Interval width |
|--:|--:|--:|--:|--:|
| 80 % | 80.7 % | 0.0026 | 80.6 % | 0.0038 |
| 90 % | 90.6 % | 0.0046 | 90.6 % | 0.0053 |
| 95 % | 95.8 % | 0.0099 | 95.1 % | 0.0072 |
| 99 % | 99.2 % | 0.0919 | 99.2 % | 0.0174 |

*Widths are in log₁₀ f.* At the 99 % level the constant-width interval is **5.3× wider** than the
normalised one: the heavy tail is concentrated in a few genuinely hard designs, and locally
adaptive intervals absorb it rather than inflating every prediction.

![Conformal coverage](../mems-yield/results/fig3_coverage.png)

*Promised versus delivered coverage: if the method promises 90 %, 90.6 % of true values actually
land inside its intervals. We found no prior MEMS surrogate reporting this. It matters because a
mean error tells a designer nothing about any individual prediction, whereas a calibrated
interval says when the surrogate is out of its depth and full FEM is required.*

## 5 · Device calibration against measured silicon

This is the only layer that touches reality. Everything else validates one model against
another. Given **only the geometry the original authors report**, with no fitting:

| Published device | Measured | Our model | Error | Included in fit |
|:--|--:|--:|--:|:-:|
| Nguyen 1997, canonical 100 MHz CC beam | 100.0 MHz | 99.77 MHz | **−0.23 %** | yes |
| Lin et al. 2004, CC beam | 9.34 MHz | 9.94 MHz | +6.42 % | yes |
| Wang et al. 2000, free-free beam | 92.0 MHz | 99.16 MHz | +7.79 % | yes |
| Pourkamali et al. 2003, SCS lateral (long) | 80 kHz | 107 kHz | +34.0 % | **no** |
| Pourkamali et al. 2003, SCS lateral (short) | 3.20 MHz | 2.19 MHz | −31.6 % | **no** |

Mean error across the three unambiguous devices is **+4.66 %**, and — the informative part —
*consistently high*. That is the expected signature of Euler–Bernoulli with rigid anchors: real
anchors are compliant, so real devices resonate lower. A single compliance factor **k = 0.9566**
brings median error to 3.11 %.

> **The conclusion is invariant to k.** A constant multiplier rescales every candidate design
> identically and cancels out of the yield comparison. Anchor-compliance uncertainty cannot
> threaten the headline result.

The two excluded devices miss in **opposite directions** (+34.0 %, −31.6 %) — the signature of an
ambiguous width/thickness reporting convention rather than a physics error. They are reported
here and in `results/validation_published.csv` rather than quietly dropped; a curated validation
set is the first thing a reviewer should probe.

### 5b · Calibrating the variation model itself

More important than any nominal-frequency match, because the process model is the component most
exposed to the objection that the noise was invented.

| | |
|:--|:--|
| Published statement | ±0.1 µm edge bias shifts a nominal 57 MHz device by **±2.6 MHz** (±4.56 %, 45,600 ppm) |
| Our model | **2.60 MHz** (4.56 %) |
| Implied linewidth | 2.19 µm — physically sensible for a 57 MHz polysilicon flexural beam |

**Stated precisely:** this validates the *functional form* `df/f = dw/w`, not an independently
reported geometry, because the source quotes a percentage rather than a linewidth. A 2025
wafer-level study of **460 devices on one SOI wafer** (2 ± 0.5 µm device layer) independently
supports the thickness term.

## 6 · 3D finite-element anchoring

The reduced-order model is 1-D. The threat is not average error — it is that the error might
**vary across the design box**, since the competing methods select from different regions. If so,
part of the yield gap would be a modelling artefact rather than physics.

**Mesh convergence** (L = 300, w = 10, h = 20 µm; Euler–Bernoulli reference 972.71 kHz):

| Mesh | DoF | FEM frequency | vs ROM |
|:--|--:|--:|--:|
| 8 × 2 × 2 | 723 | 981.19 kHz | +0.87 % |
| 12 × 2 × 2 | 1,143 | 977.81 kHz | +0.52 % |
| 16 × 3 × 3 | 2,808 | 973.11 kHz | +0.04 % |
| 20 × 3 × 3 | 3,480 | 971.61 kHz | −0.11 % |

Trilinear hexahedra **shear-locked badly and were rejected**; quadratic serendipity elements
converge to within 0.3 % of the ROM. Both facts are reported, not just the one that flatters.

**The three competing designs** — the geometries whose comparison *is* the headline:

| Design | Slenderness *L/w* | ROM | 3D FEM | Error |
|:--|--:|--:|--:|--:|
| M1 nominal | 53.4 | 1011.96 kHz | 1022.27 kHz | −1.01 % |
| M2 bias-compensated | 33.4 | 1035.90 kHz | 1042.94 kHz | −0.68 % |
| **M3 ours** | 27.7 | 1020.72 kHz | 1022.59 kHz | **−0.18 %** |

> **ROM error spread across the three designs: 0.83 pp. Yield gap being explained: 85 pp.**
> A sub-1 % modelling difference cannot manufacture an 85-point yield gap.

![FEM anchoring](../mems-yield/results/fig8_fem_anchoring.png)

*Reduced-order error against 3D FEM across slenderness. Accurate to ≈0.5 % throughout the region
where all three methods select; error rises only for stubby beams (L/w = 10) that no method
chooses. Runs licence-free via scikit-fem inside the same one-command pipeline.*

## 7 · Robustness to the process assumptions

Sobol attribution shows residual stress dominates the frequency variance — and residual stress is
also the least well justified row in the process table. That combination is exactly what a
reviewer should attack, so it was attacked first: **every σ scaled 0.5× and 2× in turn**.

| Parameter varied | Scale | M1 | M2 | **M3** | Winner |
|:--|--:|--:|--:|--:|:-:|
| *baseline* | 1.0× | 2.64 % | 67.09 % | **89.45 %** | M3 |
| lateral etch bias | 0.5× / 2.0× | 2.25 / 3.42 | 68.65 / 62.21 | **90.04 / 83.98** | M3 |
| sidewall taper | 0.5× / 2.0× | 1.66 / 7.52 | 72.85 / 50.29 | **90.43 / 81.15** | M3 |
| SOI thickness | 0.5× / 2.0× | 2.64 / 2.64 | 67.29 / 66.99 | **89.65 / 89.55** | M3 |
| anchor undercut | 0.5× / 2.0× | 2.73 / 2.64 | 66.60 / 65.04 | **90.33 / 85.94** | M3 |
| residual stress | 0.5× / 2.0× | 0.88 / 8.59 | 78.22 / 49.80 | **95.12 / 65.53** | M3 |
| Young's modulus | 0.5× / 2.0× | 2.64 / 2.93 | 69.43 / 61.52 | **91.89 / 78.12** | M3 |

> **M3 wins 13 of 13 assumption variants**, margin **15.8 – 31.0 percentage points**. The worst
> case is doubling residual stress — the dominant *and* least-defensible parameter — and the
> ordering still holds. **The conclusion does not depend on the process table being right.**

![Tolerance sweep](../mems-yield/results/fig5_tolerance_sweep.png)

*The ordering also holds across every specification band tested, from ±0.5 % to ±3 %. The result
is not an artefact of the chosen spec.*

## 7b · The method avoids the electrostatically fragile regime

A second instance of the same phenomenon as the sidewall-taper result: a robustness strategy
the method was never told about.

Two of the five design variables are electrical — DC bias *V* and capacitive gap *g* — and the
model solves the electrostatic softening at the *statically deflected* equilibrium, with
**pull-in** (the electromechanical snap-in instability) as a hard failure. Pull-in is an active
constraint: it rejects **10.1 %** of all sampled designs as unbuildable.

| Design | *V* | *V*<sub>pull-in</sub> | *V*/*V*<sub>pi</sub> | Electrostatic frequency shift |
|:--|--:|--:|--:|--:|
| M1 nominal | 35.8 V | 129.6 V | 0.28 | −1.175 % |
| M2 bias-compensated | 5.9 V | 224.0 V | 0.03 | −0.010 % |
| **M3 ours** | 16.9 V | 763.6 V | **0.02** | **−0.007 %** |

Every selected design sits far below pull-in. That is not an accident of the design space —
operating near pull-in is a yield killer, and the method found this without being told:

| Bias on the M3 geometry | Fabricated spread |
|:--|--:|
| 16.9 V (the value chosen) | **0.955 %** |
| 687 V (90 % of pull-in) | **2.487 %** |

Driving the same geometry close to pull-in **more than doubles** the scatter, because the
electrostatic force depends on the gap, which is itself uncertain. The yield-aware method
therefore selects a low-bias operating point — the electromechanical analogue of its choice of a
wider beam on a thinner device layer.

## 8 · Process-engineering outputs

### Which parameter is costing the yield

Sobol total-effect indices (Saltelli/Jansen estimators, N = 4096):

| Parameter | M2 (industry) | M3 (ours) |
|:--|--:|--:|
| residual stress | 46.4 % | 52.2 % |
| **sidewall taper** | **35.6 %** | **14.3 %** |
| Young's modulus | 8.5 % | 21.3 % |
| lateral etch bias | 7.1 % | 8.0 % |
| anchor undercut | 2.4 % | 4.1 % |
| SOI thickness | 0.0 % | 0.0 % |
| **total variance, var(log₁₀ f)** | **4.40 × 10⁻⁵** | **1.74 × 10⁻⁵** |

![Sensitivity attribution](../mems-yield/results/fig6_sensitivity.png)

*Read total bar length first: the yield-aware design carries **2.5× less** total frequency
variance. The composition shows the mechanism — the sidewall-taper contribution collapses from
0.82 to 0.13 %², because taper removes an absolute `h·tan α` from the width and a wider beam on a
thinner device layer dilutes it.*

> **The optimiser rediscovered a fabrication strategy a process engineer would recognise, without
> being told the mechanism.**

### Process capability, in industry's own language

![Process capability](../mems-yield/results/fig7_capability.png)

*Cpk against the Cpk ≥ 1.33 industrial acceptance threshold. No design reaches it at this
specification band — which is precisely why production MEMS timing references are actively
trimmed. The claim here is about **ordering**, and how far it moves without changing the process
at all.*

### Tolerance allocation — the inverse problem

Hold the design fixed, solve for the process. This is the question that sets equipment budgets:

| Parameter | Current σ | Required for 95 % yield | Required for 99 % yield |
|:--|--:|--:|--:|
| lateral etch bias | 15.0 nm | 11.9 nm | **8.9 nm** |
| sidewall taper | 0.15° | 0.12° | **0.09°** |
| SOI thickness | 250 nm | 199 nm | 148 nm |
| anchor undercut | 300 nm | 239 nm | 177 nm |
| residual stress | 10.0 MPa | 7.95 MPa | 5.91 MPa |
| Young's modulus | 1.50 GPa | 1.19 GPa | 0.89 GPa |
| **overall scale factor** | 1.00× | **0.80×** | **0.59×** |

An actionable equipment specification, not an abstract number.

## 9 · Verification suite and negative results

`python tests.py` — **21 checks, all passing**: closed-form physics limits (Euler–Bernoulli
prefactor, thickness independence for in-plane vibration, reduction at zero stress and zero
bias), monotonicity of stress and bias effects, pull-in validity bounds, common-random-number
reproducibility, conformal coverage under heavy-tailed (Student-*t*, ν = 3) noise, and Sobol
estimator convergence.

**Reported negative result.** A conformal *lower-confidence-bound* selection rule was
implemented and tested to counter the optimiser's curse. **It changes nothing at any α.** The
reason is structural: a constant conformal quantile shifts every logit equally and therefore
cannot move an argmax, and the heteroscedastic variant does not reorder either, because
low-spread designs are both high-yield and easy to predict. Reported as a negative ablation
rather than presented as a contribution.

**Sobol sample-size caveat.** S1 and ST come from different estimators, so although ST ≥ S1 holds
for the true indices, the *estimates* can invert at small N. We observe violations of ~0.09 at
N = 1024 and ~0.06 at N = 4096, vanishing by N = 16384. Documented in `src/analysis.py` and
verified in `tests.py`.

---

## Reproducing everything above

```bash
git clone https://github.com/tanmaydeshmukh2106/mems-yield
cd mems-yield
pip install -r requirements.txt

python tests.py      # 21 verification checks      ~30 s
python run_all.py    # all results and figures     ~60 s
python src/fem.py    # 3D FEM anchoring study      ~2 min
```

Six pinned dependencies. No GPU, no deep-learning framework, no commercial solver, no licence of
any kind.

The dataset is **generated, not downloaded** — 1.46 M physics evaluations rebuilt from a fixed
random seed in five seconds. That is a stronger guarantee than publishing a data file: there is
no curated set of samples that could have been selected to favour the result, and every reviewer
who re-runs gets bit-identical data. An interactive Colab notebook
(`notebooks/demo.ipynb`) executes the full argument end to end without installing anything.
