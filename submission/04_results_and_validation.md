# Results and Validation

Variation-aware, uncertainty-calibrated surrogate models for MEMS resonator design
Tanmay Deshmukh · 24BVD0091 · Vellore Institute of Technology · Mentor: Dr Rajan Kumar Pandey, IEEE Senior Member 90887906
ISMC 2026, Track 2 — AI for MEMS · `github.com/tanmaydeshmukh2106/mems-yield`

Everything below is emitted by `python run_all.py` (about 60 s on a laptop CPU) into `results/`,
and by `python src/fem.py` for the finite-element study. A machine-readable `results/results.json`
carries all of it. Nothing here is hand-drawn or hand-tabulated.

## The headline

The task is to select a 1 MHz clamped–clamped SOI beam resonator with a ±1.5 % specification
band. Every method is scored by the same referee, a fresh 1024-sample Monte Carlo on a random
seed none of them saw during fitting, so no method is graded on the variation draws it was
trained against.

| Design method | Fab. mean | Spread | Cp | Cpk | Yield | ppm defective |
|:--|--:|--:|--:|--:|--:|--:|
| M1 nominal surrogate, the literature | 0.916 MHz | 4.07 % | 0.13 | −0.61 | **3.4 %** | 965,820 |
| M2 bias-compensated, industry practice | 1.000 MHz | 1.53 % | 0.33 | 0.33 | **68.2 %** | 318,359 |
| M3a yield-aware, surrogate argmax only | 1.009 MHz | 1.02 % | 0.48 | 0.21 | 71.5 % | 285,156 |
| M3 yield-aware, screen and verify, ours | 1.001 MHz | **0.96 %** | **0.52** | **0.49** | **88.4 %** | **116,211** |

M1's negative Cpk means its process centre lies outside the specification band altogether. Quoting
its 3.4 % alone would overstate the case, so we decompose it: a nominal surrogate fails twice over,
its process centre off because it never modelled systematic etch bias, and its chosen design
over-sensitive to dimensional error.

| Design | Off target | Actual yield | Yield if perfectly centred |
|:--|--:|--:|--:|
| M1 nominal | −8.36 % | 3.4 % | 28.8 % |
| M2 bias-compensated | −0.02 % | 68.2 % | 67.5 % |
| M3 ours | +0.09 % | 88.4 % | 88.2 % |

Centring accounts for 25 of the 85 points, sensitivity for the other 60. Industry already corrects
centring, which is exactly what M2 does, so M2 is the comparison that survives scrutiny — and
**20 points still separate it from ours**, attributable to spread alone, 1.53 % against 0.96 %.

![Headline result](../mems-yield/results/fig1_headline.png)

*Two designs, same target frequency and same process. The bias-compensated industrial design in
red has fat tails outside the spec band; the yield-aware design in blue sits inside it.*

Because the physics is analytical, the entire candidate pool can be scored exhaustively by Monte
Carlo, a check no FEM-based pipeline could afford. Over 115,998 designs the best achievable yield
is 89.1 %; ours reaches 87.5 %, ranking **second of 115,998**, using 16,384 evaluations against
the 29,695,488 brute force would need — 1,812× fewer.

## Hitting the target on paper says nothing about yield

![Yield landscape](../mems-yield/results/fig2_yield_landscape.png)

*Every design here lands within 3 % of 1 MHz as drawn, and their real-world yields span 0 % to
89 %. Colour is as-fabricated spread. Nominal frequency, which is exactly what a conventional
surrogate optimises, carries almost no information about manufacturability.*

## Surrogate accuracy against baselines

Predicting the as-fabricated mean frequency on 4,556 held-out designs:

| Model | MAPE | Systematic bias | Predicts spread? | Predicts yield? |
|:--|--:|--:|:-:|:-:|
| L1 at its own task (nominal *f*) | 2.15 % | — | no | no |
| L1 asked for the fabricated mean | 6.56 % | **+6.33 %** | no | no |
| L2 bias-compensated physics, no ML | 0.40 % | +0.06 % | no | no |
| L3 variation-aware, ours | **0.43 %** | −0.08 % | **yes** | **yes** |

L1's +6.33 % is the problem in one number: not noise, but a consistent directional error, because
it models a device that was never built. L3 matches deterministic L2 physics on the mean and
additionally supplies spread and yield, which neither baseline produces at all.

On yield itself, the quantity that drives design selection, the multi-output MLP reaches 1.01 pp
MAE with r = 0.979 across all designs and r = 0.954 on those with non-zero yield. A per-target
gradient-boosting model, included as a control from a different family, reaches 3.65 pp and
r = 0.800, which confirms the result is not an artefact of one architecture.

![Surrogate accuracy](../mems-yield/results/fig4_surrogate_accuracy.png)

*Predicted against true yield on held-out designs. The surrogate replaces a 64-sample Monte Carlo
with a single forward pass, 91× faster.*

**Architecture.** All three models take five standardised inputs: log₁₀*L*, log₁₀*w*, log₁₀*h*,
log₁₀*g*, *V*. L3 emits three targets — the residual log-shift `log₁₀(mean fabricated f) −
log₁₀(nominal f)`, the log spread, and the logit yield — each standardised internally. The network
is a 3 × 128 ReLU MLP (scikit-learn `MLPRegressor`), Adam at lr 10⁻³, at most 400 epochs, early
stopping with patience 20 on a 10 % internal validation split, seed 0. The control is a
`HistGradientBoostingRegressor` at 400 iterations, lr 0.08. Training takes about 60 s on CPU for
all three. No hyperparameter search was performed, deliberately, so that the contribution reads as
the target formulation rather than architecture tuning. The 22,773 designs split 13,663 / 4,554 /
4,556 into train, calibration and test; the calibration portion is never seen during fitting,
which is the assumption that makes the conformal guarantee valid rather than decorative.

## Calibrated uncertainty

Split conformal prediction turns a point prediction into an interval with a guaranteed hit rate,
assuming nothing about the model, the errors, or their distribution.

| Target coverage | Measured, constant width | Width | Measured, normalised | Width |
|--:|--:|--:|--:|--:|
| 80 % | 80.7 % | 0.0026 | 80.6 % | 0.0038 |
| 90 % | 90.6 % | 0.0046 | 90.6 % | 0.0053 |
| 95 % | 95.8 % | 0.0099 | 95.1 % | 0.0072 |
| 99 % | 99.2 % | 0.0919 | 99.2 % | 0.0174 |

Widths are in log₁₀ *f*. At the 99 % level the constant-width interval is 5.3× wider than the
normalised one, so the heavy tail sits in a few genuinely hard designs and locally adaptive
intervals absorb it rather than inflating every prediction.

![Conformal coverage](../mems-yield/results/fig3_coverage.png)

*Promised against delivered coverage. We found no prior MEMS surrogate reporting this. It matters
because a mean error tells a designer nothing about any individual prediction, whereas a
calibrated interval says when the surrogate is out of its depth and full FEM is required.*

## Calibration against measured silicon

This is the only layer that touches reality; everything else validates one model against another.
The model is given only the geometry the original authors report, with no fitting:

| Published device | Measured | Our model | Error | In fit |
|:--|--:|--:|--:|:-:|
| Nguyen 1997, canonical 100 MHz CC beam | 100.0 MHz | 99.77 MHz | **−0.23 %** | yes |
| Lin et al. 2004, CC beam | 9.34 MHz | 9.94 MHz | +6.42 % | yes |
| Wang et al. 2000, free–free beam | 92.0 MHz | 99.16 MHz | +7.79 % | yes |
| Pourkamali 2003, SCS lateral, long | 80 kHz | 107 kHz | +34.0 % | **no** |
| Pourkamali 2003, SCS lateral, short | 3.20 MHz | 2.19 MHz | −31.6 % | **no** |

Mean error across the three unambiguous devices is +4.66 %, and the informative part is that it is
consistently high — the expected signature of Euler–Bernoulli with rigid anchors, since real
anchors are compliant and real devices resonate lower. A single compliance factor k = 0.9566
brings median error to 3.11 %, and the conclusion is invariant to it: a constant multiplier
rescales every candidate identically and cancels out of the yield comparison, so
anchor-compliance uncertainty cannot threaten the headline.

The two excluded devices miss in opposite directions, +34.0 % and −31.6 %, which is the signature
of an ambiguous width/thickness reporting convention rather than a physics error. They are shown
here and in `results/validation_published.csv` rather than quietly dropped; a curated validation
set is the first thing a reviewer should probe.

Calibrating the variation model matters more than any frequency match, because that model is the
component most exposed to the objection that the noise was invented. A published process study
reports ±0.1 µm of edge bias shifting a nominal 57 MHz device by ±2.6 MHz, 4.56 % or 45,600 ppm;
our model gives 2.60 MHz, 4.56 %, at an implied linewidth of 2.19 µm, which is physically sensible
for a 57 MHz polysilicon flexural beam. Stated precisely, this validates the functional form
`df/f = dw/w` and not an independently reported geometry, because the source quotes a percentage
rather than a linewidth. A 2025 wafer-level study of 460 devices on one SOI wafer independently
supports the thickness term.

## Cross-check against 3D finite elements

The reduced-order model is one-dimensional. The threat is not its average error but that the error
might vary across the design box, since the competing methods select from different regions; if so,
part of the yield gap would be a modelling artefact.

| Design | Slenderness *L/w* | ROM | 3D FEM | Error |
|:--|--:|--:|--:|--:|
| M1 nominal | 53.4 | 1011.96 kHz | 1022.27 kHz | −1.01 % |
| M2 bias-compensated | 33.4 | 1035.90 kHz | 1042.94 kHz | −0.68 % |
| M3 ours | 27.7 | 1020.72 kHz | 1022.59 kHz | **−0.18 %** |

An error spread of 0.83 pp cannot manufacture an 85 pp yield gap. Mesh convergence is reported
rather than assumed, in `results/fem_convergence.csv`: trilinear hexahedra shear-locked badly and
were rejected, while quadratic serendipity elements converge to within 0.3 % of the ROM by 16×3×3.

![FEM anchoring](../mems-yield/results/fig8_fem_anchoring.png)

*Reduced-order error against 3D FEM across slenderness. Accurate to roughly 0.5 % throughout the
region where all three methods select; error rises only for stubby beams at L/w = 10 that no
method chooses. Runs licence-free inside the same one-command pipeline.*

## Robustness to the process assumptions

Sobol attribution shows residual stress dominating the frequency variance, and residual stress is
also the least well justified row in the process table. That combination is what a reviewer should
attack, so it was attacked first: every σ scaled 0.5× and 2× in turn.

| Parameter varied | M1 | M2 | M3 | Winner |
|:--|--:|--:|--:|:-:|
| baseline | 2.64 | 67.09 | **89.45** | M3 |
| lateral etch bias, 0.5× / 2× | 2.25 / 3.42 | 68.65 / 62.21 | **90.04 / 83.98** | M3 |
| sidewall taper, 0.5× / 2× | 1.66 / 7.52 | 72.85 / 50.29 | **90.43 / 81.15** | M3 |
| SOI thickness, 0.5× / 2× | 2.64 / 2.64 | 67.29 / 66.99 | **89.65 / 89.55** | M3 |
| anchor undercut, 0.5× / 2× | 2.73 / 2.64 | 66.60 / 65.04 | **90.33 / 85.94** | M3 |
| residual stress, 0.5× / 2× | 0.88 / 8.59 | 78.22 / 49.80 | **95.12 / 65.53** | M3 |
| Young's modulus, 0.5× / 2× | 2.64 / 2.93 | 69.43 / 61.52 | **91.89 / 78.12** | M3 |

M3 wins all thirteen variants by a margin of 15.8 to 31.0 percentage points, the worst case being
a doubling of residual stress, the dominant and least defensible parameter. The conclusion does not
depend on the process table being right.

![Tolerance sweep](../mems-yield/results/fig5_tolerance_sweep.png)

*The ordering also holds across every specification band tested, from ±0.5 % to ±3 %, so the result
is not an artefact of the chosen spec.*

## Avoiding the electrostatically fragile regime

Two of the five design variables are electrical, the DC bias *V* and the capacitive gap *g*, and
the model solves electrostatic softening at the statically deflected equilibrium with pull-in as a
hard failure. Pull-in is an active constraint, rejecting 10.1 % of sampled designs as unbuildable.

| Design | *V* | *V*<sub>pull-in</sub> | *V*/*V*<sub>pi</sub> | Electrostatic shift |
|:--|--:|--:|--:|--:|
| M1 nominal | 35.8 V | 129.6 V | 0.28 | −1.175 % |
| M2 bias-compensated | 5.9 V | 224.0 V | 0.03 | −0.010 % |
| M3 ours | 16.9 V | 763.6 V | **0.02** | **−0.007 %** |

Every selected design sits far below pull-in, and that is not an accident of the design space.
Driving the same M3 geometry to 90 % of pull-in raises the fabricated spread from 0.955 % to
2.487 %, more than doubling it, because the electrostatic force depends on a gap that is itself
uncertain. The method therefore selects a low-bias operating point, which is the electromechanical
counterpart of its choice of a wider beam on a thinner device layer.

## What a process engineer gets out of it

Sobol total-effect indices, using the Saltelli and Jansen estimators at N = 4096:

| Parameter | M2, industry | M3, ours |
|:--|--:|--:|
| residual stress | 46.4 % | 52.2 % |
| sidewall taper | **35.6 %** | **14.3 %** |
| Young's modulus | 8.5 % | 21.3 % |
| lateral etch bias | 7.1 % | 8.0 % |
| anchor undercut | 2.4 % | 4.1 % |
| SOI thickness | 0.0 % | 0.0 % |
| total variance, var(log₁₀ *f*) | **4.40 × 10⁻⁵** | **1.74 × 10⁻⁵** |

![Sensitivity attribution](../mems-yield/results/fig6_sensitivity.png)

*Read total bar length first: the yield-aware design carries 2.5× less total frequency variance.
The composition shows the mechanism, with the sidewall-taper contribution collapsing from 0.82 to
0.13 %², because taper removes an absolute `h·tan α` from the width and a wider beam on a thinner
device layer dilutes it. The optimiser rediscovered a fabrication strategy a process engineer
would recognise, without being told the mechanism.*

![Process capability](../mems-yield/results/fig7_capability.png)

*Cpk against the Cpk ≥ 1.33 industrial acceptance threshold. No design reaches it at this
specification band, which is precisely why production MEMS timing references are actively trimmed.
The claim here concerns ordering, and how far it moves without changing the process at all.*

Inverting the problem holds the design fixed and solves for the process, which is the question
that sets equipment budgets:

| Parameter | Current σ | For 95 % yield | For 99 % yield |
|:--|--:|--:|--:|
| lateral etch bias | 15.0 nm | 11.9 nm | **8.9 nm** |
| sidewall taper | 0.15° | 0.12° | **0.09°** |
| SOI thickness | 250 nm | 199 nm | 148 nm |
| anchor undercut | 300 nm | 239 nm | 177 nm |
| residual stress | 10.0 MPa | 7.95 MPa | 5.91 MPa |
| Young's modulus | 1.50 GPa | 1.19 GPa | 0.89 GPa |
| overall scale factor | 1.00× | **0.80×** | **0.59×** |

## Verification, and one thing that did not work

`python tests.py` runs 21 checks, all passing: closed-form physics limits including the
Euler–Bernoulli prefactor, thickness independence for in-plane vibration and reduction at zero
stress and zero bias; monotonicity of stress and bias effects; pull-in validity bounds;
common-random-number reproducibility; conformal coverage under heavy-tailed Student-*t* noise with
ν = 3; and Sobol estimator convergence.

A conformal lower-confidence-bound selection rule was implemented and tested to counter the
optimiser's curse, and it changes nothing at any α. The reason is structural: a constant conformal
quantile shifts every logit equally and therefore cannot move an argmax, and the heteroscedastic
variant does not reorder either, because low-spread designs are both high-yield and easy to
predict. It is reported as a negative ablation rather than presented as a contribution.

One caveat on the sensitivity analysis: S1 and ST come from different estimators, so although
ST ≥ S1 holds for the true indices, the estimates can invert at small N. Violations of about 0.09
appear at N = 1024 and 0.06 at N = 4096, vanishing by N = 16384. This is documented in
`src/analysis.py` and verified in `tests.py`.

## Reproducing all of it

```bash
git clone https://github.com/tanmaydeshmukh2106/mems-yield
cd mems-yield
pip install -r requirements.txt
python tests.py      # 21 verification checks      ~30 s
python run_all.py    # all results and figures     ~60 s
python src/fem.py    # 3D FEM anchoring study      ~2 min
```

Six pinned dependencies, no GPU, no deep-learning framework, no commercial solver. The dataset is
generated rather than downloaded: 1.46 M physics evaluations rebuilt from a fixed random seed in
five seconds. That is a stronger guarantee than publishing a data file, since there is no curated
set of samples that could have been chosen to favour the result, and every reviewer who re-runs
obtains bit-identical data. An interactive Colab notebook executes the full argument without
installing anything.
