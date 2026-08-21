# Variation-Aware, Uncertainty-Calibrated Surrogate Models for MEMS Resonator Design

Tanmay Deshmukh · 24BVD0091 · Vellore Institute of Technology, Vellore
Mentor: Dr Rajan Kumar Pandey, Professor, Micro & Nanoelectronics, SENSE, VIT Vellore · IEEE Senior Member 90887906
ISMC 2026, Track 2 — AI for MEMS · data-driven process & yield optimization · `github.com/tanmaydeshmukh2106/mems-yield`

## The problem

Published AI surrogates for MEMS all predict what a device would do if it were fabricated
perfectly. The recipe is familiar: sweep a finite-element (FEM) model over nominal geometry,
train a network on the result, report a speedup of three to five orders of magnitude, then
optimise with it.

Fabrication is not perfect. Etch bias, sidewall taper, SOI thickness tolerance, anchor undercut
and residual stress all move the device away from what was drawn. A clamped–clamped beam's
resonant frequency goes as *w/L²*, so a sub-micron dimensional error becomes a percent-level
frequency error.

The consequence is worse than imprecision. An optimiser driven by a nominal surrogate climbs to
the peak of the nominal performance landscape, and that peak is also the point of greatest
sensitivity to dimensional error. It selects the knife edge over the plateau every time, because
variation was never in the model.

## What we do instead

We train the surrogate on the *distribution* of as-fabricated performance rather than on a single
nominal value. Ground truth for one design means re-simulating it 64 times with randomly
perturbed dimensions, a Monte Carlo sweep, and recording the mean, the spread, and the fraction
landing in spec. The network learns to produce those three numbers directly.

> The surrogate does not replace the FEM solve. It replaces the Monte Carlo.

```
  design ──► reduced-order physics ──► 64 as-fabricated copies (QMC) ──► mean·spread·YIELD
                                     the surrogate predicts this map in ONE pass, 91× faster
                                                         │
  then:  screen 115,998 candidates ──► shortlist 64 ──► exact verify ──► chosen design
```

One forward pass replaces 64 simulations, which is what makes yield-aware search affordable
inside an optimiser loop. Because the claim concerns replacing the Monte Carlo rather than the
FEM solve, it holds whether the underlying physics is analytical or finite-element.

Two choices carry the accuracy. Predicting the residual against the closed-form physics prior,
instead of the frequency itself, cut error from 7.71 % to 0.43 %. Split conformal prediction, a
calibration step converting point predictions into intervals with a guaranteed hit rate, delivers
what it promises: 90 % target, 90.6 % measured.

## Novelty

Variation-aware design is mature in analog and photonic integrated-circuit design, and conformal
prediction for neural surrogates is active in scientific machine learning. We found no
application of either to MEMS, a domain where variation is larger and the gap between simulation
and fabrication is wider. We do not claim to have invented yield-aware design; we claim the
transfer, and what it reveals.

| | |
|:--|:--|
| N1 | A MEMS surrogate trained on the distribution of as-fabricated performance rather than nominal frequency, to our knowledge the first |
| N2 | Quantified evidence that nominal optimisation actively selects worse designs, measured against the strongest form of current industrial practice |
| N3 | Calibrated uncertainty on a MEMS surrogate; we found no prior MEMS surrogate reporting it |
| N4 | A physics-residual target formulation for MEMS surrogates, worth an 18× accuracy gain at no extra cost |

These follow from an August 2026 literature search and are stated as *to our knowledge* rather
than as established priority. A negative literature result cannot be proven, and we invite
correction. Nothing quantitative below depends on them.

## What it changes

A 1 MHz clamped–clamped SOI beam with a ±1.5 % spec band, every method scored by the same
referee: a fresh 1024-sample Monte Carlo on a seed none of them saw.

| Design method | Yield | Cpk | ppm defective |
|:--|--:|--:|--:|
| Nominal surrogate, the literature | **3.4 %** | −0.61 | 965,820 |
| Bias-compensated, industry practice | **68.2 %** | 0.33 | 318,359 |
| Variation-aware, ours | **88.4 %** | **0.49** | **116,211** |

Industry practice is the comparison that matters, not the literature. Offsetting the mask for
known etch bias is what a competent designer already does, and it centres the distribution
correctly. It still loses by twenty points, because centring is not the problem; sensitivity is.
Scoring all 115,998 candidates exhaustively by Monte Carlo ranks our pick second, reached with
1,812× fewer evaluations.

Three independent checks support this. Against measured silicon, given published geometry alone,
the model reproduces Nguyen's canonical 100 MHz beam to −0.23 % and averages +4.66 % across three
devices, consistently high in the direction rigid-anchor Euler–Bernoulli predicts. Against a
published process study, where ±0.1 µm of edge bias shifts a 57 MHz device by ±2.6 MHz, our model
gives 2.60 MHz. Against 3D finite elements, the reduced-order error across the three competing
designs spans 0.83 pp, which cannot account for an 85 pp yield gap. Scaling every process σ by
0.5× and 2× in turn, our design wins all thirteen variants.

## Why a MEMS group should care

The same machinery answers the questions a process engineer actually asks. Sobol variance
attribution apportions the output scatter among the inputs and identifies which parameter is
costing the yield. It shows our optimiser cut the sidewall-taper contribution from 35.6 % to
14.3 % by choosing a wider beam on a thinner device layer, and separately chose a bias far below
pull-in, where scatter would more than double. Neither strategy was supplied to it. Inverting the
problem turns a design result into an equipment specification: reaching 99 % yield requires
etch-bias σ tightened from 15 nm to 8.9 nm. Results are reported in Cpk and ppm defective, the
language manufacturing already uses.

## Reproducing it

Every number here can be checked from scratch in three minutes on a laptop with
`pip install -r requirements.txt && python run_all.py`. There is no dataset to download and none
to take on trust; it is generated from a fixed random seed, so the training data cannot have been
curated to favour the result, and re-running yields the identical 1.46 M samples. Six pinned
dependencies, no GPU, no commercial solver. Twenty-one verification checks ship with it, and a
Colab notebook runs the whole argument without installing anything.
