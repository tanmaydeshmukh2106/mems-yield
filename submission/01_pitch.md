# Designing MEMS for the Fab You Actually Have

**Variation-aware, uncertainty-calibrated surrogate models for MEMS resonator design**

**2nd International IEEE EDS MEMS Student Challenge (ISMC 2026) · Track 2 — AI for MEMS**
Sub-track: *data-driven process & yield optimization*

**Team** Tanmay Deshmukh, [reg. no.], Vellore Institute of Technology, Vellore
**Faculty mentor** Dr. Rajan Kumar Pandey, Professor, Dept. of Micro & Nanoelectronics, SENSE,
VIT Vellore — IEEE member no. [TO CONFIRM]
**Code & data** `github.com/tanmaydeshmukh2106/mems-yield` — one command reproduces every number

---

## 1 · Problem statement

Every AI surrogate for MEMS published to date predicts what a device would do **if it were
fabricated perfectly**. The dominant template is: sweep a FEM model over nominal geometry, train
a network on the result, report a 10³–10⁵× speedup, then optimise with it.

Fabrication is never perfect. DRIE etch bias, sidewall taper, SOI thickness tolerance, anchor
undercut and residual stress all displace the device from what was drawn. Because a
clamped–clamped beam's resonant frequency scales as *f₀ ∝ w/L²*, a sub-micron dimensional error
becomes a percent-level frequency error — orders of magnitude beyond the specification of a
timing reference.

**The failure mode is not imprecision. It is adverse selection.** An optimiser driven by a
nominal surrogate climbs to the peak of the nominal performance landscape — which is also the
point of *maximum sensitivity* to dimensional error. It does not occasionally pick the knife
edge over the plateau; it does so by construction, because variation was never represented.

## 2 · The AI approach

We train a surrogate to predict the **distribution** of as-fabricated performance — mean, spread
and yield — from nominal geometry alone.

> **Our surrogate does not replace the FEM solve. It replaces the Monte Carlo.**

Ground truth for a single design is a 64-sample quasi-Monte-Carlo sweep over six modelled
process perturbations. The surrogate returns the same three statistics in one forward pass,
**91× faster**, which is what makes yield-aware search tractable inside an optimiser loop. This
framing also means the speedup claim holds *regardless* of whether the underlying physics is
analytical or FEM.

Two decisions carry the accuracy. **Physics-residual learning** — predicting the shift from the
closed-form prior rather than the frequency itself — cut error from **7.71 % to 0.43 %** (18×)
and tightened conformal intervals 33×. **Split conformal prediction** supplies distribution-free,
finite-sample coverage guarantees: at a 90 % target we measure 90.6 %.

## 3 · Novelty

**Variation-aware and yield-aware design is mature in analog and photonic integrated-circuit
design. Conformal prediction for neural surrogates is active in scientific machine learning.
Neither has been applied to MEMS — where process variation is substantially larger and the
simulation-to-fabrication gap is wider.**

We do not claim to invent yield-aware design. We claim four firsts within MEMS, each separable
and each reproduced by one command:

| | |
|:--|:--|
| **N1** | First MEMS surrogate trained on the **distribution** of as-fabricated performance rather than nominal frequency |
| **N2** | First demonstration that nominal-geometry optimisation **actively selects worse designs**, quantified against a steelmanned industrial baseline |
| **N3** | First **calibrated-uncertainty** MEMS surrogate — coverage within 0.8 pp of target at every level |
| **N4** | First **physics-residual** formulation for a MEMS surrogate; an 18× accuracy gain at zero additional cost |

## 4 · Results

A 1 MHz clamped–clamped SOI beam resonator, ±1.5 % spec band. All methods scored by the same
referee: a fresh 1024-sample Monte Carlo on a **seed none of them saw**.

| Design method | **Yield** | Cpk | ppm defective |
|:--|--:|--:|--:|
| Nominal surrogate — *the literature* | **3.4 %** | −0.61 | 965,820 |
| Bias-compensated — *industry practice* | **68.2 %** | 0.33 | 318,359 |
| **Variation-aware — ours** | **88.4 %** | **0.49** | **116,211** |

The decisive comparison is against **industry practice**, not the literature. Offsetting the
mask for known etch bias is what a competent MEMS designer already does, and it centres the
distribution correctly. It still loses by 20 points, because it is blind to *sensitivity*.
Exhaustive Monte Carlo over all 115,998 candidates ranks our selection **2nd**, found with
**1,812× fewer evaluations** than brute force.

## 5 · Validation

**Measured silicon.** Given only the geometry the original authors report: Nguyen's canonical
100 MHz beam to **−0.23 %**; mean +4.66 % across three published devices, *consistently high* —
the signature of rigid-anchor Euler–Bernoulli. Two devices with ambiguous geometry conventions
are shown and excluded, not hidden.

**The variation model itself.** A published process study reports ±0.1 µm edge bias shifting a
57 MHz device by ±2.6 MHz. Our model gives **2.60 MHz**.

**3D FEM**, licence-free and in-repo. ROM error across the three competing designs spans
**0.83 pp** against an **85 pp** yield gap — the result is not a modelling artefact.

**Robustness.** Every process σ scaled 0.5× and 2× in turn: **ours wins 13 of 13 variants**,
margin 15.8–31.0 pp.

## 6 · Impact on MEMS

The same machinery answers what a process engineer actually asks. Sobol variance attribution
identifies **which** parameter costs the yield — and reveals that our optimiser suppressed the
sidewall-taper contribution from 35.6 % to 14.3 % by choosing a wider beam on a thinner device
layer, **rediscovering a fabrication strategy it was never told**. Inverting the problem yields
an equipment specification: 99 % yield requires etch-bias σ tightened from 15 nm to 8.9 nm.

Results are reported in Cpk and ppm defective — the language semiconductor manufacturing already
uses — so the output is a manufacturing decision, not only a research metric.

## 7 · Reproducibility

`pip install -r requirements.txt && python run_all.py` — under three minutes on a laptop CPU.
Six pinned dependencies; **no GPU, no deep-learning framework, no commercial solver, no licence
of any kind.** The dataset is *generated*, not downloaded: 1.46 M physics evaluations rebuilt
from a fixed seed in five seconds. `python tests.py` runs 21 verification checks; an interactive
Colab notebook executes the full argument end to end.
