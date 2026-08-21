# Code & Data Availability Statement

**ISMC 2026 · Track 2 — AI for MEMS**
*Variation-Aware, Uncertainty-Calibrated Surrogate Models for MEMS Resonator Design*  
Tanmay Deshmukh (24BVD0091), Vellore Institute of Technology · Mentor: Dr. Rajan Kumar Pandey, IEEE Senior Member no. 90887906, SENSE, VIT Vellore

---

## Repository

**`https://github.com/tanmaydeshmukh2106/mems-yield`** — public, MIT licensed.

**Interactive notebook, no installation required:**
`colab.research.google.com/github/tanmaydeshmukh2106/mems-yield/blob/main/notebooks/demo.ipynb`

## Reproducing every reported number

```bash
git clone https://github.com/tanmaydeshmukh2106/mems-yield
cd mems-yield
pip install -r requirements.txt
python tests.py      # 21 physics / statistics verification checks, ~30 s
python run_all.py    # full pipeline, ~4 min on CPU
python src/fem.py    # 3D FEM anchoring study, ~2 min
```

No GPU, no deep-learning framework, no commercial solver, no licence of any kind. Six pinned
dependencies (`numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `scikit-fem`).

This is deliberate rather than incidental. The 3D FEM anchoring that validates the
reduced-order model runs on scikit-fem, so a reviewer can re-execute the validation itself
rather than trusting an exported table from a solver they do not have.

Every figure and every number quoted in the pitch and technical report is written to
`results/`, including a machine-readable `results/results.json`.

## Data

**The dataset is generated, not downloaded.** `run_all.py` rebuilds all 1.46 million physics
evaluations from a fixed random seed in approximately five seconds. The data is therefore
exactly as portable, and exactly as verifiable, as the code — there is no artefact to host,
mirror, or trust.

Generated outputs committed for convenience:

| File | Contents |
|---|---|
| `results/results.json` | every reported metric, machine-readable |
| `results/design_comparison.csv` | the four design methods and their scored outcomes |
| `results/validation_published.csv` | model vs published measured devices |
| `results/fem_slenderness.csv` | ROM vs 3D FEM across the design box |
| `results/fem_selected_designs.csv` | ROM vs FEM for the three competing designs |
| `results/fem_convergence.csv` | mesh-refinement study |
| `results/assumption_robustness.csv` | 13 process-assumption variants |
| `results/fig1–fig8 .png` | all eight figures, reproduced in the *Results & Validation* document |
| `comsol_points.csv` | 40 geometries staged for a COMSOL cross-check (not run; licence unavailable) |

`results/dataset.csv` (~6 MB) is deliberately **not** committed: it is regenerated
deterministically in seconds, and shipping it would add weight without adding
reproducibility.

## Third-party data

No third-party dataset is used. Validation compares against geometry and frequency values
published in the MEMS literature, cited individually in `src/validate_published.py` with the
transduction convention recorded per device. Two published devices whose width/thickness
convention is ambiguous are included in the released CSV and explicitly excluded from the
fitted correction, so the selection is auditable rather than curated.

## Reproducibility notes

- All randomness is seeded. Sobol sequences use fixed scramble seeds.
- Training, calibration and test splits are disjoint and seeded; the calibration split is
  never seen during fitting, which is what makes the conformal coverage guarantee valid.
- The design-selection candidate pool uses a **different** Sobol seed from the training set.
- Final scoring uses a **fresh Monte Carlo on an unseen seed**, so no method is graded on the
  variation draws it was fitted to.
- Sobol sensitivity indices require N ≳ 4,000 to be stable; this is documented in
  `src/analysis.py` and verified in `tests.py`.

## Licence

MIT. The dataset generator, the trained-model code, the validation set and all analysis are
released together so the work can be extended, corrected, or refuted.
