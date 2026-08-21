# Designing MEMS for the Fab You Actually Have

**Variation-aware, uncertainty-calibrated surrogate models for MEMS resonator design**  
ISMC 2026 · **Track 2 — AI for MEMS** · sub-track: *data-driven process & yield optimization* (primary); *AI-accelerated surrogate simulation* and *open datasets, benchmarks & tools* (secondary)

Tanmay Deshmukh, 24BVD0091, Vellore Institute of Technology, Vellore  
Mentor: Dr. Rajan Kumar Pandey, Professor, Micro & Nanoelectronics, SENSE, VIT Vellore — **IEEE Senior Member**, no. 90887906  
Code & data: `github.com/tanmaydeshmukh2106/mems-yield`

---

## Problem

Every AI surrogate for MEMS published to date predicts what a device would do **if it were
fabricated perfectly**: sweep FEM over nominal geometry, train a network, report a 10³–10⁵×
speedup, optimise with it. Fabrication is never perfect — etch bias, sidewall taper, SOI
thickness, undercut and residual stress all displace the device from what was drawn, and since
*f₀ ∝ w/L²*, sub-micron error becomes percent-level frequency error.

**The failure mode is not imprecision — it is adverse selection.** An optimiser driven by a
nominal surrogate climbs to the peak of the nominal landscape — which is also the point of
*maximum sensitivity* to dimensional error. It prefers the knife edge to the plateau by
construction, because variation was never represented.

## AI approach

We train a surrogate to predict the **distribution** of as-fabricated performance — mean, spread
and yield — from nominal geometry alone.

> **The surrogate does not replace the FEM solve. It replaces the Monte Carlo.**

Ground truth per design is a 64-sample QMC sweep over six modelled process perturbations; the
surrogate returns the same statistics in one forward pass, **91× faster** — which is what makes
yield-aware search tractable inside an optimiser loop, and means the speedup claim holds whether
the underlying physics is analytical or FEM. **Physics-residual learning** (predicting the shift
from the closed-form prior, not the frequency) cut error **7.71 % → 0.43 %**. **Split conformal
prediction** gives distribution-free coverage: 90 % target, 90.6 % measured.

## Novelty

Variation-aware design is mature in analog and photonic IC design; conformal prediction is
active in scientific ML. **We found no application of either to MEMS**, where variation is larger
and the sim-to-fab gap wider. We do not claim to invent yield-aware design; we claim the transfer
into MEMS and what it reveals. Four separable contributions, each reproduced by one command:

| | |
|:--|:--|
| **N1** | A MEMS surrogate trained on the **distribution** of as-fabricated performance rather than nominal frequency — to our knowledge the first |
| **N2** | Quantified evidence that nominal optimisation **actively selects worse designs**, measured against a *steelmanned* industrial baseline |
| **N3** | **Calibrated uncertainty** on a MEMS surrogate — distribution-free coverage within 0.8 pp at every level; we found no prior MEMS surrogate reporting it |
| **N4** | A **physics-residual** target formulation for MEMS surrogates — **18× accuracy gain** at zero additional cost |

*Basis:* these are the outcome of an August 2026 literature search, stated as *to our
knowledge* rather than established priority; a negative literature result cannot be proven
and we invite correction. **No quantitative result depends on them being upheld.**

## Results

1 MHz clamped–clamped SOI beam, ±1.5 % spec. All methods scored by one referee: a fresh
1024-sample Monte Carlo on a **seed none of them saw**.

| Design method | **Yield** | Cpk | ppm defective |
|:--|--:|--:|--:|
| Nominal surrogate — *the literature* | **3.4 %** | −0.61 | 965,820 |
| Bias-compensated — *industry practice* | **68.2 %** | 0.33 | 318,359 |
| **Variation-aware — ours** | **88.4 %** | **0.49** | **116,211** |

The decisive comparison is against **industry practice**, not the literature: offsetting the mask
for known etch bias is what a competent designer already does, and centres the distribution
correctly. It still loses by 20 points, because it is blind to *sensitivity*. Exhaustive Monte
Carlo over all 115,998 candidates ranks our pick **2nd**, at **1,812× fewer evaluations**.

**Validation, three independent layers.** *Measured silicon* — Nguyen's canonical 100 MHz beam
to **−0.23 %** from published geometry alone; mean +4.66 % over three devices, consistently high,
the signature of rigid-anchor Euler–Bernoulli. *The variation model itself* — a published ±0.1 µm
edge-bias study shifts a 57 MHz device by ±2.6 MHz; ours gives **2.60 MHz**. *3D FEM*, in-repo and
licence-free — ROM error across the three competing designs spans **0.83 pp** against an **85 pp**
yield gap, so the result is not a modelling artefact. Scaling every process σ by 0.5× and 2× in
turn, **ours wins 13 of 13 variants**.

## Impact on MEMS

The same machinery answers what a process engineer actually asks. Sobol attribution identifies
**which** parameter costs the yield — and shows our optimiser suppressed the sidewall-taper
contribution from 35.6 % to 14.3 % by choosing a wider beam on a thinner device layer,
**rediscovering a fabrication strategy it was never told**. Inverting the problem gives an
equipment specification: 99 % yield needs etch-bias σ tightened 15 → 8.9 nm. Results are reported
in Cpk and ppm — the language manufacturing already uses.

**Reproducibility.** `pip install -r requirements.txt && python run_all.py` — under three minutes
on CPU, six pinned dependencies, no GPU or commercial solver. The dataset is *generated*: 1.46 M
evaluations from a fixed seed in five seconds. 21 verification checks; interactive Colab notebook.
