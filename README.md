# Designing MEMS for the Fab You Actually Have

### Variation-aware, uncertainty-calibrated surrogate models for MEMS resonator design

**2nd International IEEE EDS MEMS Student Challenge (ISMC 2026)**
Track 2 — AI for MEMS · sub-track: *data-driven process & yield optimization* (primary);
*AI-accelerated surrogate simulation* and *open datasets, benchmarks & tools* (secondary)

Tanmay Deshmukh (24BVD0091), Vellore Institute of Technology, Vellore
Faculty mentor: Dr. Rajan Kumar Pandey, Professor, Micro & Nanoelectronics, SENSE, VIT Vellore —
IEEE Senior Member, no. 90887906

---

> **The claim.** Every AI surrogate for MEMS published to date predicts what a device would do
> *if it were fabricated perfectly*. Fabrication is never perfect. We show this does not merely
> make those surrogates imprecise — it makes the designs they select **measurably worse in
> manufacturing yield** than designs chosen by a variation-aware, uncertainty-calibrated
> surrogate. On a 1 MHz SOI beam resonator the difference is **3.4 % yield versus 88.4 %**.

---

## Contributions

Five contributions, stated separately because they are separable. Each is reproduced by
`python run_all.py`.

| # | Contribution | Evidence |
|:--|:--|:--|
| **C1** | **Reframing the surrogate target.** To our knowledge the first MEMS surrogate trained to predict the *distribution* of as-fabricated performance — mean, spread, and yield — rather than the nominal frequency. It replaces the **Monte Carlo** — the repeated re-simulation used to estimate scatter — not the finite-element (FEM) solve. | §5, §6.1 |
| **C2** | **Demonstrating adverse selection.** Nominal-geometry optimisation does not merely lose accuracy; it *systematically prefers* high-sensitivity designs. Quantified against the strongest version of current industrial practice, not a weak one. | §6.3 |
| **C3** | **Calibrated uncertainty on a MEMS surrogate.** Split conformal prediction converts point predictions into intervals with a *guaranteed* hit rate, assuming nothing about the model or the errors; measured coverage is within 0.8 pp of target at every level. We found no prior MEMS surrogate that reports whether it knows when it is wrong. | §6.2 |
| **C4** | **Physics-residual learning.** Predicting the shift from the closed-form prior instead of the frequency cut error **7.71 % → 0.43 %** (18×) and tightened conformal intervals 33×. | §5 |
| **C5** | **A process-engineering layer not reported in the AI-for-MEMS work we surveyed.** Sobol variance attribution, Cpk / ppm capability, and tolerance allocation — turning a design result into an equipment specification. | §7 |

**Basis for these claims.** Every statement of precedence here is the outcome of a
literature search conducted in August 2026 over the AI-for-MEMS surrogate literature and
the variation-aware IC-design literature, and is stated as *to our knowledge* rather than
as established priority. A negative literature result cannot be proven, and we invite
correction. **None of the quantitative results depend on these claims being upheld:** the
yield, calibration, validation and robustness numbers stand whoever published first.



**Where this builds on existing work.** Variation-aware and yield-aware design is *mature* in
analog and photonic integrated-circuit design [4–6]; conformal prediction for neural surrogates
is *active* in scientific machine learning [7,8]. **We found no application of either to MEMS**,
where process variation is substantially larger and the simulation-to-fabrication gap is wider.
We do not claim to invent yield-aware design or conformal prediction. **Our contribution is
transferring them into MEMS and showing the transfer changes design decisions, not merely
accuracy figures.** That framing is deliberate: it credits the prior art, and — unlike a bare
priority claim — it is something the results themselves establish.

---

## Architecture

```
   DESIGN SPACE                          PROCESS SPACE
   L, w, h, g, V                         6 fabrication perturbations
   Sobol, log-scaled                     etch bias · sidewall taper · SOI
   + importance stratum                  thickness · undercut · stress · E
        │                                       │
        └───────────────┬───────────────────────┘
                        ▼
        ┌───────────────────────────────────┐
        │  REDUCED-ORDER PHYSICS            │   Euler–Bernoulli
        │  ~300,000 evaluations / second    │   → axial stress correction
        │  (src/physics.py)                 │   → electrostatic softening at
        └───────────────┬───────────────────┘      deflected equilibrium
                        ▼
        ┌───────────────────────────────────┐
        │  QMC MONTE CARLO                  │   64 as-fabricated copies
        │  common random numbers            │   per nominal design
        │  (src/variation.py)               │
        └───────────────┬───────────────────┘
                        ▼
        ┌───────────────────────────────────┐
        │  GROUND TRUTH  per design         │   22,773 designs × 64
        │  mean f · spread · yield          │   = 1.46 M evaluations in 5 s
        └───────────────┬───────────────────┘
                        ▼
        ┌───────────────────────────────────┐
        │  SURROGATE  (C1, C4)              │   design → [residual shift,
        │  replaces the MC, 91× faster      │             log spread,
        │  (src/surrogate.py)               │             logit yield]
        └───────────────┬───────────────────┘
                        ▼
        ┌───────────────────────────────────┐
        │  CONFORMAL CALIBRATION  (C3)      │   distribution-free
        │  (src/conformal.py)               │   coverage guarantee
        └───────────────┬───────────────────┘
                        ▼
        ┌───────────────────────────────────┐
        │  YIELD-AWARE SEARCH  (C2)         │   screen 115,998 candidates
        │  (src/design.py)                  │   → shortlist 64
        └───────────────┬───────────────────┘   → exact MC verification
                        ▼
        ┌───────────────────────────────────┐
        │  PROCESS ANALYSIS  (C5)           │   Sobol attribution · Cpk / ppm
        │  (src/analysis.py)                │   · tolerance allocation
        └───────────────────────────────────┘
```

---

## Quick start

```bash
git clone https://github.com/tanmaydeshmukh2106/mems-yield
cd mems-yield
pip install -r requirements.txt

python tests.py      # 21 verification checks          ~30 s
python run_all.py    # full pipeline, all figures      ~60 s
python src/fem.py    # 3D FEM anchoring study          ~2 min
```

**Interactive notebook — one click, no install:**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tanmaydeshmukh2106/mems-yield/blob/main/notebooks/demo.ipynb)

`notebooks/demo.ipynb` runs the entire argument end to end on a free Colab CPU runtime in about
five minutes: verification suite, calibration against measured devices, surrogate training,
conformal coverage, the headline design comparison, 3D FEM anchoring, the 13-variant robustness
sweep, and the exhaustive brute-force rank check.

Six pinned dependencies. **No GPU, no deep-learning framework, no commercial solver, no licence
of any kind.**

---

## Headline result

A 1 MHz clamped–clamped SOI beam resonator, ±1.5 % specification band. Four design methods, all
scored by the same referee: a fresh 1024-sample Monte Carlo on a **random seed none of them
saw during fitting**.

| Design method | Fab. mean | Spread | **Yield** | Cpk | ppm defective |
|:--|--:|--:|--:|--:|--:|
| **M1** nominal surrogate — *the literature* | 0.916 MHz | 4.07 % | **3.4 %** | −0.61 | 965,820 |
| **M2** bias-compensated — *industry practice* | 1.000 MHz | 1.53 % | **68.2 %** | 0.33 | 318,359 |
| **M3a** yield-aware, surrogate only | 1.009 MHz | 1.02 % | 71.5 % | 0.21 | 285,156 |
| **M3** yield-aware, screen + verify — **ours** | 1.001 MHz | **0.96 %** | **88.4 %** | **0.49** | **116,211** |

**The comparison that matters is M2, not M1.** Offsetting the mask for known etch bias is what
a competent MEMS designer already does, and it centres the distribution correctly. It still
loses by 20 points — because it is blind to *sensitivity*, not to centring. Beating only M1
would be an easy target and a reviewer would say so.

**Independent verification.** Exhaustive Monte Carlo over the entire 115,998-design candidate
pool places our selection **2nd of 115,998** (87.5 % against a best achievable 89.1 %), reached
with **1,812× fewer evaluations** than brute force.

![headline](results/fig1_headline.png)

---

## Procedure — what was actually run

| Stage | Command | What happens |
|:--|:--|:--|
| 1. Verify | `python tests.py` | 21 checks: closed-form physics limits, monotonicity, conformal coverage under heavy-tailed noise, Sobol estimator convergence |
| 2. Generate | `run_all.py` §1 | Sobol design sample + importance stratum → 22,773 feasible designs; QMC process block → 64 fabricated copies each; **1.46 M evaluations in ≈5 s** |
| 3. Train | `run_all.py` §2 | Three models on a 60/20/20 train/calibrate/test split |
| 4. Calibrate | `run_all.py` §3 | Split conformal on the held-out calibration split |
| 5. Search | `run_all.py` §4 | Fresh 115,998-design pool; four selection methods; referee on an unseen seed; exhaustive brute-force check |
| 6. Analyse | `run_all.py` §5 | Sobol attribution, Cpk / ppm, tolerance allocation, 13-variant robustness sweep |
| 7. Anchor | `python src/fem.py` | 3D FEM mesh convergence, slenderness sweep, the three selected designs |

Total: **≈3 minutes** on a laptop CPU.

---

## Datasets

**The dataset is generated, not downloaded.** There is no artefact to host, mirror, or trust —
`run_all.py` rebuilds every number from a fixed seed in about five seconds.

**Design space** (5 variables, Sobol-sampled, log-scaled for the geometric ones because
*f₀ ∝ w/L²* is multiplicative):

| Variable | Range |
|:--|:--|
| length *L* | 100 – 500 µm |
| width *w* | 2 – 12 µm |
| device-layer thickness *h* | 15 – 35 µm |
| capacitive gap *g* | 1 – 4 µm |
| DC bias *V* | 5 – 60 V |

Designs violating a DRIE aspect-ratio limit of *h/g* ≤ 30 are rejected as unmanufacturable.

**Process space** (6 perturbations, every value an explicitly stated assumption in one table,
`src/variation.py: PROCESS_SPEC`):

| Perturbation | Mean | σ |
|:--|--:|--:|
| lateral etch bias, per sidewall | 50 nm | 15 nm |
| sidewall taper angle | 0.30° | 0.15° |
| SOI device-layer thickness | 0 | 250 nm |
| anchor undercut | 500 nm | 300 nm |
| residual axial stress | 0 | 10 MPa |
| Young's modulus | 0 | 1.5 GPa |

Etch bias couples beam width and gap with **opposite sign** — the beam narrows by 2δ while the
gap widens by 2δ. This correlation is physical and is the dominant geometric term.

**Sampling decisions**, each made for a stated reason:

- **Sobol over Latin hypercube** — better space-filling in 5-D, and extensible without regenerating
- **Log-space** for geometric variables — conditions the regression far better at equal *N*
- **QMC for the inner variation loop** — ~64 quasi-random samples reach the accuracy of ~500 pseudo-random draws
- **Common random numbers** across designs — cancels sampling noise in design-to-design *differences*, which is the quantity the optimiser acts on
- **Stratified sampling** — a uniform sweep for global coverage plus an importance-sampled batch near the target frequency. The screen uses only the closed-form nominal frequency, so it leaks no information about variation, spread, or yield.

---

## Validation

Three independent layers. Only one touches reality, and we say so.

```
   LAYER 3   Measured silicon        ← published devices, real fabricated hardware
      ▲
   LAYER 2   3D FEM                  ← higher-fidelity simulation, in-repo, licence-free
      ▲
   LAYER 1   Reduced-order physics   ← what the Monte Carlo runs on
      ▲
   LAYER 0   Surrogate               ← what the design search runs on
```

### Layer 3 — device calibration against measured silicon

Given **only** the geometry the original authors report, no fitting:

| Published device | Measured | Our model | Error |
|:--|--:|--:|--:|
| Nguyen 1997, canonical 100 MHz CC beam | 100.0 MHz | 99.77 MHz | **−0.23 %** |
| Lin et al. 2004, CC beam | 9.34 MHz | 9.94 MHz | +6.42 % |
| Wang et al. 2000, free-free beam | 92.0 MHz | 99.16 MHz | +7.79 % |

Mean error **+4.66 %**, and — the informative part — *consistently high*. That is the expected
signature of Euler–Bernoulli with rigid anchors: real anchors are compliant, so real devices
resonate lower. A single compliance factor k = 0.9566 brings median error to 3.11 %.

**The conclusion is invariant to k.** A constant multiplier rescales every candidate design
identically and cancels out of the yield comparison. Anchor-compliance uncertainty cannot
threaten the headline result.

Two further published devices (Pourkamali et al. 2003, single-crystal lateral beams) miss by
−31.6 % and +34.0 % — scattering in *both* directions, the signature of an ambiguous
width/thickness reporting convention rather than a physics error. **They are shown in
`results/validation_published.csv` and named here, not quietly dropped.** A curated validation
set is the first thing a reviewer probes.

### Layer 3b — validating the variation model itself

More important than any nominal-frequency match, because the process model is the part most
exposed to the objection that the noise was invented.

A published process study reports that an edge-bias variation of ±0.1 µm shifts a nominal
57 MHz device by ±2.6 MHz (±45,600 ppm). **Our model gives 2.60 MHz**, at an implied linewidth
of 2.19 µm — physically sensible for a 57 MHz polysilicon flexural beam.

Stated precisely: this validates the *functional form* `df/f = dw/w`, not an independently
reported geometry, because the source quotes a percentage rather than a linewidth.

Independent support for the thickness term: a 2025 wafer-level study measuring **460 devices on
one SOI wafer** (2 ± 0.5 µm device layer) confirms that device-layer thickness variation drives
the frequency distribution across a wafer [10].

### Layer 2 — 3D FEM anchoring, licence-free and in-repo

The reduced-order model is 1-D. The threat is not that it is wrong on average — it is that its
error might **vary across the design box**, since the competing methods select from different
regions. If so, part of the yield gap would be a modelling artefact.

| Design | Slenderness *L/w* | ROM | 3D FEM | Error |
|:--|--:|--:|--:|--:|
| M1 nominal | 53.4 | 1011.96 kHz | 1022.27 kHz | −1.01 % |
| M2 bias-compensated | 33.4 | 1035.90 kHz | 1042.94 kHz | −0.68 % |
| **M3 ours** | 27.7 | 1020.72 kHz | 1022.59 kHz | **−0.18 %** |

> **ROM error spread across the three designs: 0.83 pp. Yield gap being explained: 85 pp.**
> A sub-1 % modelling difference cannot manufacture an 85-point yield gap.

Mesh convergence is reported rather than assumed. Trilinear hexahedra **shear-locked badly and
were rejected**; quadratic serendipity elements converge to within 0.3 % of the ROM by 16×3×3.
Both facts are in `results/fem_convergence.csv`.

*Why scikit-fem:* a commercial-solver result is a CSV a reviewer must take on trust. This runs
inside the same one-command pipeline on any machine. A 40-point COMSOL cross-check was staged
(`comsol_points.csv`) before the institutional licence turned out to have expired; it was never
on the critical path, and an open-source check a reviewer can re-run is worth more here than a
commercial one they cannot.

### Robustness — does the conclusion survive being wrong?

Sobol attribution shows residual stress dominates the frequency variance — and residual stress
is also the least well justified row in `PROCESS_SPEC`. That combination is exactly what a
reviewer should attack, so we attacked it first: every σ scaled 0.5× and 2× in turn, 13
variants.

> **M3 wins 13 of 13**, by a margin of **15.8 – 31.0 percentage points**. The worst case is
> doubling residual stress — the dominant *and* least-defensible parameter — and the ordering
> still holds.

---

## Surrogate accuracy and calibration

Predicting the **as-fabricated mean frequency** on 4,556 held-out designs:

| Model | MAPE | Systematic bias |
|:--|--:|--:|
| L1 at its own task (nominal *f*) | 2.15 % | — |
| L1 asked for the fabricated mean | 6.56 % | **+6.33 %** |
| L2 bias-compensated physics (no ML) | 0.40 % | +0.06 % |
| **L3 variation-aware (ours)** | **0.43 %** | −0.08 % |

L1's +6.33 % is the whole problem in one number: not noise, but a *consistent directional
error*, because it models a device that was never built. L3 matches deterministic L2 physics on
the mean **and additionally predicts spread and yield**, which neither baseline produces at all.

Yield prediction: MLP MAE 1.01 pp, r = 0.979 (0.954 on viable designs). A per-target
gradient-boosting model is trained as a structural control (MAE 3.65 pp, r = 0.800) to confirm
the result is not an artefact of one model family.

**Calibrated uncertainty (C3):**

| Target coverage | Measured (constant) | Measured (normalised) |
|--:|--:|--:|
| 80 % | 80.7 % | 80.6 % |
| 90 % | 90.6 % | 90.6 % |
| 95 % | 95.8 % | 95.1 % |
| 99 % | 99.2 % | 99.2 % |

At 99 % the constant-width interval is 5.3× wider than the normalised one, so the heavy tail is
concentrated in a few genuinely hard designs and locally adaptive intervals absorb it rather
than inflating every prediction.

---

## Process-engineering layer (C5)

### Which parameter is costing the yield

Sobol total-effect indices (Saltelli/Jansen estimators):

| Parameter | M2 (industry) | M3 (ours) |
|:--|--:|--:|
| residual stress | 46.4 % | 52.2 % |
| **sidewall taper** | **35.6 %** | **14.3 %** |
| Young's modulus | 8.5 % | 21.3 % |
| lateral etch bias | 7.1 % | 8.0 % |
| anchor undercut | 2.4 % | 4.1 % |
| SOI thickness | 0.0 % | 0.0 % |
| **total variance, var(log₁₀ f)** | **4.40 × 10⁻⁵** | **1.74 × 10⁻⁵** |

Read the last row first: **M3 carries 2.5× less total frequency variance.** The attribution
shows the mechanism — it suppresses the sidewall-taper contribution from 35.6 % to 14.3 % by
selecting a *wider beam on a thinner device layer*, because taper removes an absolute
`h·tan α` from the width and a wider beam dilutes it.

> **The optimiser rediscovered a fabrication strategy a process engineer would recognise,
> without being told the mechanism.**

![sensitivity](results/fig6_sensitivity.png)

### Tolerance allocation — the inverse problem

Hold the design, solve for the process. This is the question that sets equipment budgets:

| Target yield | Process must tighten to | Etch-bias σ | Taper σ |
|:--|:--|--:|--:|
| 95 % | 0.80× current σ | 15.0 → 11.9 nm | 0.15 → 0.12° |
| 99 % | 0.59× current σ | 15.0 → **8.9 nm** | 0.15 → **0.09°** |

An actionable equipment specification, not an abstract number.

---

## What we deliberately do not claim

Reported because a submission that only reports its wins is not a scientific document.

- **A conformal lower-confidence-bound selection rule failed.** We built it, tested it, and it
  changes nothing at any α. The reason is structural: a constant conformal quantile shifts every
  logit equally and therefore *cannot* move an argmax; the heteroscedastic variant does not
  reorder either, because low-spread designs are both high-yield and easy to predict. Reported
  as a negative ablation rather than presented as a contribution.
- **Trilinear FEM elements shear-locked** and produced nonsense. Rejected, and the rejection is
  reported.
- **Sobol indices require *N* ≳ 4,000** to be stable; we observe S1/ST inversions of ~0.09 at
  *N* = 1024. Documented in `src/analysis.py`, verified in `tests.py`.
- **No design reaches Cpk 1.33**, the usual production threshold, at this spec band. That is
  precisely why production MEMS timing references are actively trimmed. Our claim is about
  *ordering*, not absolute production readiness.
- **The process table is assumed, not measured** on a specific line. Substituting real
  wafer-level metrology is the single highest-value change available to this work.
- **One device family** is demonstrated. The formulation is device-agnostic; the demonstration
  is not.

---

## Repository map

```
src/physics.py             reduced-order resonator model, vectorised, unit-tested
src/variation.py           6-parameter process model, QMC + common random numbers
src/dataset.py             Sobol + stratified sampling; three prediction levels
src/surrogate.py           nominal / variation-aware / gradient-boosting models
src/conformal.py           split conformal prediction, ~30 lines, numpy only
src/design.py              four selection methods + exhaustive verification
src/analysis.py            Sobol, Cpk/ppm, tolerance allocation, robustness sweep
src/fem.py                 3D FEM anchoring (scikit-fem), licence-free
src/validate_published.py  calibration against measured published devices
src/figures.py             all figures
src/comsol_points.py       40 geometries staged for an optional COMSOL cross-check
tests.py                   21 verification checks
run_all.py                 one-command reproduction of every reported number
notebooks/demo.ipynb       interactive walkthrough, Colab-ready
results/                   all outputs, including machine-readable results.json
```

---

## References

[1] Deep learning-driven performance prediction and design of high-DoF MEMS resonators, *Microsystems & Nanoengineering*, 2026.
[2] Machine learning-driven discovery of high-performance MEMS disk resonator gyroscope structural topologies, *Microsystems & Nanoengineering*, 2024.
[3] Machine learning algorithm for the structural design of MEMS resonators, *Sensors and Actuators A*, 2023.
[4] PoBO: a polynomial bounding method for chance-constrained yield-aware optimization of photonic ICs.
[5] RobustAnalog: fast variation-aware analog circuit design via multi-task reinforcement learning.
[6] Distributionally robust circuit design optimization under variation shifts.
[7] Conformal prediction for neural operators: distribution-free uncertainty quantification in physics simulation, 2026.
[8] Uncertainty quantification of surrogate models using conformal prediction, *Machine Learning: Science and Technology*.
[9] F. D. Bannon, J. R. Clark, C. T.-C. Nguyen, High-Q HF microelectromechanical filters, *IEEE JSSC*, 35(4):512–526, 2000.
[10] Tailored measurement setup for the contactless characterization of MEMS resonators at the wafer level, *J. Sens. Sens. Syst.*, 14:89, 2025.

---

**Licence:** MIT. Dataset generator, models, validation set and analysis are released together
so the work can be extended, corrected, or refuted.
