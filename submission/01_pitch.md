# Variation-Aware, Uncertainty-Calibrated Surrogate Models for MEMS Resonator Design

**Yield-aware design selection under realistic process variation**  
ISMC 2026 · **Track 2 — AI for MEMS** · sub-track: *data-driven process & yield optimization* (primary); *AI-accelerated surrogate simulation* and *open datasets, benchmarks & tools* (secondary)

Tanmay Deshmukh, 24BVD0091, Vellore Institute of Technology, Vellore  
Mentor: Dr. Rajan Kumar Pandey, Professor, Micro & Nanoelectronics, SENSE, VIT Vellore — **IEEE Senior Member**, no. 90887906  
Code & data: `github.com/tanmaydeshmukh2106/mems-yield`

---

## 1 · Problem statement

Every AI surrogate for MEMS published to date predicts what a device would do **if it were
fabricated perfectly**: sweep a finite-element (FEM) model over nominal geometry, train a network, report a 10³–10⁵×
speedup, optimise with it. Fabrication is never perfect — etch bias, sidewall taper, SOI
thickness, undercut and residual stress all displace the device from what was drawn, and since
*f₀ ∝ w/L²*, sub-micron error becomes percent-level frequency error.

**The failure mode is not imprecision — it is adverse selection.** An optimiser driven by a
nominal surrogate climbs to the peak of the nominal landscape — which is also the point of
*maximum sensitivity* to dimensional error. It prefers the knife edge to the plateau by
construction, because variation was never represented.

## 2 · The AI approach

We train a surrogate to predict the **distribution** of as-fabricated performance — mean, spread,
yield — from nominal geometry alone.

> **The surrogate does not replace the FEM solve. It replaces the Monte Carlo.**

Ground truth for one design means simulating it 64 times over with randomly perturbed
dimensions — a Monte Carlo sweep — and looking at the spread of what comes out. The surrogate
returns those same statistics in a single forward pass, **91× faster** — which is what makes
yield-aware search tractable inside an optimiser loop, and means the speedup claim holds whether
the underlying physics is analytical or FEM. **Physics-residual learning** (predicting the shift
from the closed-form prior, not the frequency) cut error **7.71 % → 0.43 %**.

```
  design ──► reduced-order physics ──► 64 as-fabricated copies (QMC) ──► mean·spread·YIELD
                                     the surrogate predicts this map in ONE pass, 91× faster
                                                         │
  then:  screen 115,998 candidates ──► shortlist 64 ──► exact verify ──► chosen design
```

**Split conformal prediction** — a calibration step converting point predictions into intervals
with a *guaranteed* hit rate — delivers what it promises: 90 % target, 90.6 % measured.

## 3 · Novelty

Variation-aware design is mature in analog and photonic IC design; conformal prediction is
active in scientific ML. **We found no application of either to MEMS**, where variation is larger
and the sim-to-fab gap wider. We do not claim to invent yield-aware design; we claim the transfer
into MEMS and what it reveals. Four separable contributions, each reproduced by one command:

| | |
|:--|:--|
| **N1** | A MEMS surrogate trained on the **distribution** of as-fabricated performance rather than nominal frequency — to our knowledge the first |
| **N2** | Quantified evidence that nominal optimisation **actively selects worse designs**, measured against the strongest version of current industrial practice |
| **N3** | **Calibrated uncertainty** on a MEMS surrogate — distribution-free coverage within 0.8 pp at every level; we found no prior MEMS surrogate reporting it |
| **N4** | A **physics-residual** target formulation for MEMS surrogates — **18× accuracy gain** at zero additional cost |

*Basis:* these are the outcome of an August 2026 literature search, stated as *to our knowledge*
rather than established priority. **No quantitative result depends on them.**

## 4 · Impact on MEMS

**The design decision changes.** A 1 MHz clamped–clamped SOI beam, ±1.5 % spec band; all methods
scored by the same referee — a fresh 1024-sample Monte Carlo on a **seed none of them saw**:

| Design method | **Yield** | Cpk | ppm defective |
|:--|--:|--:|--:|
| Nominal surrogate — *the literature* | **3.4 %** | −0.61 | 965,820 |
| Bias-compensated — *industry practice* | **68.2 %** | 0.33 | 318,359 |
| **Variation-aware — ours** | **88.4 %** | **0.49** | **116,211** |

The decisive comparison is **industry practice**, not the literature: offsetting the mask for known
etch bias is what a competent designer already does and centres the distribution correctly. It
still loses by 20 points, being blind to *sensitivity*. Exhaustive Monte Carlo over all 115,998
candidates ranks our pick **2nd**, at **1,812× fewer evaluations**.

**Validation, three layers.** *Measured silicon* — from published geometry alone, Nguyen's
canonical 100 MHz beam to **−0.23 %**; mean +4.66 % over three devices, consistently high, the
signature of rigid-anchor Euler–Bernoulli. *The variation model* — a published ±0.1 µm edge-bias
study shifts a 57 MHz device by ±2.6 MHz; ours gives **2.60 MHz**. *3D FEM* — reduced-order error
across the three competing designs spans **0.83 pp** against an **85 pp** yield gap, so the result
is not a modelling artefact. Scaling every process σ by 0.5× and 2×, **ours wins 13 of 13**.

**What it buys a process engineer.** The same machinery answers what a process engineer actually asks. Sobol variance attribution —
apportioning the output scatter among the inputs — identifies **which** parameter costs the yield,
and shows our optimiser suppressed the sidewall-taper contribution from 35.6 % to 14.3 % by
choosing a wider beam on a thinner device layer, **rediscovering a fabrication strategy it was
never told**. Inverting the problem gives an equipment specification: 99 % yield needs etch-bias σ
tightened 15 → 8.9 nm. Results are reported in Cpk and ppm — manufacturing's own language.

## 5 · Reproducibility

 Every number above can be checked from scratch in three minutes on a laptop:
`pip install -r requirements.txt && python run_all.py`. There is no dataset to download and none
to distrust — it is *generated* from a fixed random seed, so the training data cannot have been
curated to favour the result, and anyone re-running gets the identical 1.46 M samples. A one-click
Colab notebook runs the whole argument without installing anything.
