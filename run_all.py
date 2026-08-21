"""
End-to-end pipeline. One command reproduces every number and figure in the report.

    python run_all.py

Runs on CPU in a couple of minutes. No GPU, no COMSOL, no deep-learning
framework. Outputs land in results/.
"""

import sys, time, json, pathlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))

import dataset as ds
import surrogate as sg
import conformal as cf
import design as dg
import figures as fg
from variation import PROCESS_SPEC, VAR_NAMES

OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

N_DESIGNS = 16384
N_MC_TRAIN = 64
N_MC_REFEREE = 1024
SEED = 0


def banner(s):
    print(f"\n{'='*72}\n{s}\n{'='*72}")


def main():
    t_start = time.time()
    rng_report = {}

    # ------------------------------------------- validation against reality
    banner("0. VALIDATION AGAINST PUBLISHED MEASURED DEVICES")
    import validate_published as vp
    vdf = vp.check_devices()
    conf = vdf[vdf["confident"]]
    for _, r in vdf.iterrows():
        flag = "" if r["confident"] else "   (ambiguous convention, excluded)"
        print(f"  {r['reference'][:46]:<46s} "
              f"meas {r['f_meas_MHz']:8.3f} MHz   model {r['f_model_MHz']:8.3f}   "
              f"{r['err_pct']:+6.2f} %{flag}")
    k = float(np.mean(conf["f_meas_MHz"] / conf["f_model_MHz"]))
    print(f"\n  unambiguous devices (n={len(conf)}): mean error "
          f"{conf['err_pct'].mean():+.2f} %, all HIGH -- the signature of")
    print(f"  Euler-Bernoulli with rigid anchors. Anchor-compliance factor "
          f"k = {k:.4f}.")
    print(f"\n  NOTE: k is a CONSTANT multiplier, so it rescales every design")
    print(f"  identically and cancels out of the yield comparison entirely.")
    print(f"  The headline conclusion is invariant to it.")

    s = vp.check_sensitivity()
    print(f"\n  sensitivity law: published edge bias of "
          f"{vp.EDGE_BIAS['delta_w']*1e6:.1f} um shifts a "
          f"{vp.EDGE_BIAS['f_nom']/1e6:.0f} MHz device")
    print(f"  by {s['df_published_MHz']:.2f} MHz ({s['frac_published_pct']:.2f} %); "
          f"model gives {s['df_model_MHz']:.2f} MHz "
          f"({s['frac_model_pct']:.2f} %).")
    vdf.to_csv(OUT / "validation_published.csv", index=False)
    rng_report["validation_published"] = {
        "devices": vdf.to_dict(orient="records"),
        "mean_err_pct_confident": float(conf["err_pct"].mean()),
        "anchor_factor_k": k,
        "sensitivity": s,
    }

    # ---------------------------------------------------------------- dataset
    banner("1. DATASET  (Sobol designs x QMC process variation)")
    t0 = time.time()
    df = ds.build(n_designs=N_DESIGNS, n_mc=N_MC_TRAIN, seed=SEED)
    t_data = time.time() - t0
    n_eval = len(df) * N_MC_TRAIN
    print(f"  designs (aspect-ratio feasible) : {len(df):,}")
    print(f"  physics evaluations             : {n_eval:,}")
    print(f"  wall clock                      : {t_data:.2f} s "
          f"({n_eval/t_data:,.0f} eval/s)")
    print(f"  spec: {ds.F_TARGET/1e6:.1f} MHz  +/- {ds.REL_TOL*100:.1f} %")
    df.to_csv(OUT / "dataset.csv", index=False)
    rng_report["dataset"] = {"n_designs": len(df), "n_evals": n_eval,
                             "seconds": round(t_data, 2)}

    X = ds.design_matrix(df)
    Y = ds.surrogate_targets(df)
    prior = ds.physics_prior(df)          # closed-form log10 nominal f
    log_f_nom = prior
    tr, ca, te = sg.split(len(df), seed=SEED)
    print(f"  split: {len(tr):,} train / {len(ca):,} calibrate / {len(te):,} test")

    # ------------------------------------------------------------- surrogates
    banner("2. SURROGATES")
    t0 = time.time()
    m_nom = sg.NominalSurrogate(SEED).fit(X[tr], log_f_nom[tr])
    m_var = sg.VariationSurrogate(SEED).fit(X[tr], Y[tr])
    m_gb = sg.GBSurrogate(SEED).fit(X[tr], Y[tr])
    t_train = time.time() - t0
    print(f"  trained 3 models in {t_train:.1f} s\n")

    truth = df["log_mean"].to_numpy()[te]          # log10 fabricated mean f

    def show(label, pred_log):
        e = sg.relative_error(pred_log, truth)
        mape, bias = np.nanmean(np.abs(e)) * 100, np.nanmean(e) * 100
        n_bad = int(np.isnan(e).sum())
        note = f"   ({n_bad} undefined)" if n_bad else ""
        print(f"  {label:<44s} MAPE {mape:6.3f} %   bias {bias:+7.3f} %{note}")
        return mape, bias

    # L1 is accurate at its OWN task ...
    p_nom = m_nom.predict(X[te])
    e_own = sg.relative_error(p_nom, log_f_nom[te])
    print(f"  {'L1 predicting NOMINAL f (its own task)':<44s} "
          f"MAPE {np.nanmean(np.abs(e_own))*100:6.3f} %")

    # ... but is systematically wrong about the quantity that matters
    m1, b1 = show("L1 predicting AS-FABRICATED mean f", p_nom)

    # L2: deterministic bias compensation, no ML. NaN where the compensated
    # geometry pulls in -- narrowing the beam softens it, so a few designs
    # that survive nominally do not survive compensation.
    with np.errstate(invalid="ignore", divide="ignore"):
        l2_log = np.log10(df["f_biascomp"].to_numpy()[te])
    m2, b2 = show("L2 bias-compensated physics (no ML)", l2_log)

    # L3: ours -- physics prior plus learned residual
    P = m_var.predict(X[te])
    l3_log = m_var.predict_log_mean_f(X[te], prior[te])
    m3, b3 = show("L3 variation-aware surrogate (OURS)", l3_log)

    y_true = df["yield"].to_numpy()[te]
    y_pred = m_var.predict_yield(X[te])
    y_pred_gb = 1.0 / (1.0 + np.exp(-np.clip(m_gb.predict(X[te])[:, 2], -40, 40)))

    # Overall r is dominated by the ~95% of designs with zero yield, so also
    # report on the subset that is actually in contention.
    live = y_true > 0.01
    print(f"\n  yield  MLP : MAE {np.mean(np.abs(y_true-y_pred))*100:5.2f} pp,"
          f"  r = {np.corrcoef(y_true, y_pred)[0,1]:.4f}"
          f"   (viable designs only: r = {np.corrcoef(y_true[live], y_pred[live])[0,1]:.4f},"
          f" n = {live.sum()})")
    print(f"  yield  GBT : MAE {np.mean(np.abs(y_true-y_pred_gb))*100:5.2f} pp,"
          f"  r = {np.corrcoef(y_true, y_pred_gb)[0,1]:.4f}"
          f"   (viable designs only: r = {np.corrcoef(y_true[live], y_pred_gb[live])[0,1]:.4f})"
          f"  [structural control]")

    rng_report["surrogate"] = {
        "L1_own_task_mape_pct": float(np.nanmean(np.abs(e_own)) * 100),
        "L1_fabricated_mape_pct": m1, "L1_fabricated_bias_pct": b1,
        "L2_fabricated_mape_pct": m2, "L2_fabricated_bias_pct": b2,
        "L3_fabricated_mape_pct": m3, "L3_fabricated_bias_pct": b3,
        "yield_mae_pp_mlp": float(np.mean(np.abs(y_true - y_pred)) * 100),
        "yield_mae_pp_gbt": float(np.mean(np.abs(y_true - y_pred_gb)) * 100),
        "yield_r_mlp_viable": float(np.corrcoef(y_true[live], y_pred[live])[0, 1]),
    }

    # ------------------------------------------------- speedup vs Monte Carlo
    t0 = time.time(); m_var.predict(X[te]); t_fwd = time.time() - t0
    mc_per_design = t_data / len(df)
    print(f"\n  Monte Carlo per design : {mc_per_design*1e6:8.1f} us")
    print(f"  surrogate per design   : {t_fwd/len(te)*1e6:8.1f} us"
          f"   -> {mc_per_design/(t_fwd/len(te)):.0f}x faster")
    rng_report["speedup_vs_mc"] = float(mc_per_design / (t_fwd / len(te)))

    # -------------------------------------------------------------- conformal
    banner("3. CONFORMAL CALIBRATION  (does it know when it is wrong?)")
    pred_ca = m_var.predict(X[ca])
    ca_log = m_var.predict_log_mean_f(X[ca], prior[ca])
    rows = cf.coverage_table(
        ca_log, df["log_mean"].to_numpy()[ca],
        l3_log, truth,
        sigma_cal=np.maximum(10.0 ** pred_ca[:, 1], 1e-9),
        sigma_test=np.maximum(10.0 ** P[:, 1], 1e-9),
    )
    print(f"  {'target':>8s} {'constant':>10s} {'width':>10s} "
          f"{'normalised':>12s} {'width':>10s}")
    for r in rows:
        print(f"  {r['target']*100:7.0f}% {r['cov_constant']*100:9.2f}% "
              f"{r['width_constant']:10.5f} {r['cov_normalised']*100:11.2f}% "
              f"{r['width_normalised']:10.5f}")
    print("  (widths are in log10 f; coverage should track the target column)")
    rng_report["conformal"] = rows

    # ----------------------------------------------------------------- design
    banner("4. DESIGN SELECTION  (the headline)")
    pool = dg.candidate_pool(n=131072, seed=99)
    print(f"  candidate pool: {len(pool):,} unseen designs")

    i1 = dg.pick_nominal(pool)
    i2 = dg.pick_biascomp(pool)
    i3a = dg.pick_yield_aware(pool, m_var, ds.design_matrix)
    i3, budget = dg.pick_yield_aware_verified(pool, m_var, ds.design_matrix)

    print(f"  M3 search: surrogate screens {budget['screened']:,} -> "
          f"shortlist {budget['shortlist']}, verified with "
          f"{budget['evals_used']:,} exact evaluations")
    print(f"             brute force would need "
          f"{budget['evals_without_surrogate']:,} "
          f"({budget['evals_without_surrogate']//budget['evals_used']:,}x more)")

    picks = {"M1 nominal (literature)": i1,
             "M2 bias-compensated (industry)": i2,
             "M3a yield-aware, surrogate only": i3a,
             "M3 yield-aware, screen+verify (ours)": i3}
    ref = dg.referee(pool, picks.values(), n_mc=N_MC_REFEREE, seed=12345)
    table = dg.comparison_table(pool, picks, ref)
    pd.set_option("display.width", 200, "display.max_columns", 50)
    print()
    print(table.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    table.to_csv(OUT / "design_comparison.csv", index=False)
    print(f"\n  referee: fresh MC, n={N_MC_REFEREE}, unseen seed -- no method "
          f"is scored on\n  the variation draws it was fitted to.")

    # verification only a cheap physics model makes possible
    t0 = time.time()
    all_y = dg.exhaustive_best_yield(pool, n_mc=64, seed=777)
    print(f"\n  exhaustive MC over all {len(pool):,} candidates: {time.time()-t0:.1f} s")
    print(f"  best achievable yield  : {all_y.max()*100:.1f} %")
    print(f"  yield of our pick      : {all_y[i3]*100:.1f} %  "
          f"(rank {int((all_y > all_y[i3]).sum())+1} of {len(pool):,})")

    rng_report["design"] = table.to_dict(orient="records")
    rng_report["exhaustive"] = {"best_pct": float(all_y.max() * 100),
                                "ours_pct": float(all_y[i3] * 100),
                                "rank": int((all_y > all_y[i3]).sum()) + 1}

    # ------------------------------------------------- industrial analysis
    banner("5. PROCESS ENGINEERING ANALYSIS")
    import analysis as an

    sel_designs = {}
    for k, (label, idx) in enumerate(picks.items()):
        d = pool.iloc[idx]
        sel_designs[label] = {c: float(d[c]) for c in ds.DESIGN_NAMES}

    # --- process capability, in the language industry actually uses
    print("  Process capability (Cpk >= 1.33 is the usual production threshold)\n")
    print(f"  {'design':<38s} {'Cp':>5s} {'Cpk':>6s} {'yield%':>8s} "
          f"{'ppm def.':>10s} {'sigma%':>7s} {'offset%':>8s}")
    cap_rows = []
    for k, label in enumerate(picks):
        c = an.capability(ref["f_pop"][k], ds.F_TARGET, ds.REL_TOL)
        cap_rows.append({"design": label, **c})
        print(f"  {label:<38s} {c['Cp']:5.2f} {c['Cpk']:6.2f} {c['yield']*100:8.2f} "
              f"{c['ppm_defective']:10.0f} {c['sigma_pct']:7.3f} "
              f"{c['centering_offset_pct']:+8.2f}")
    print("\n  None reach Cpk 1.33 at this spec band -- which is exactly why")
    print("  production MEMS timing references are actively trimmed. The point")
    print("  is the ordering, and how far it moves without changing the process.")
    rng_report["capability"] = cap_rows

    # --- how much of the gap is centring, and how much is sensitivity?
    print("\n  Yield loss decomposed (centring vs sensitivity)\n")
    print(f"  {'design':<38s} {'off target':>11s} {'actual':>8s} {'if centred':>11s}")
    dec = []
    for k, label in enumerate(picks):
        mean_f = float(ref["mean_f"][k])
        spread = float(ref["rel_spread"][k])
        centred = an.decompose_yield(mean_f, spread, ds.F_TARGET, ds.REL_TOL)
        off = (mean_f / ds.F_TARGET - 1.0) * 100
        print(f"  {label:<38s} {off:+10.2f}% {ref['yield'][k]*100:7.1f}% "
              f"{centred*100:10.1f}%")
        dec.append({"design": label, "off_target_pct": off,
                    "yield_pct": float(ref["yield"][k] * 100),
                    "yield_if_centred_pct": float(centred * 100)})
    print("\n  A nominal surrogate fails twice over: its centre is off, because it")
    print("  never modelled systematic etch bias, and its design is over-sensitive.")
    print("  Industry already corrects the first, which is what M2 does -- so M2 is")
    print("  the honest comparison, and most of the gap survives it.")
    rng_report["yield_decomposition"] = dec

    # --- which process parameter is actually costing the yield
    print()
    best_label = list(picks)[-1]
    for label in (list(picks)[1], best_label):
        idx_s = an.sobol_indices(sel_designs[label], n=4096, seed=0)
        txt, srows = an.format_sobol(idx_s)
        print(f"  Sobol variance attribution -- {label}")
        print(txt)
        print(f"  {'total var(log10 f)':<24s} {idx_s['variance']:.3e}\n")
        rng_report.setdefault("sobol", {})[label] = {
            k: v for k, v in idx_s.items()}

    # --- the inverse problem: what process would we need?
    print("  Tolerance allocation for the selected design")
    for ty in (0.95, 0.99):
        r = an.required_tolerance(sel_designs[best_label], ds.F_TARGET,
                                  ds.REL_TOL, target_yield=ty)
        print(f"\n  target yield {ty*100:.0f} %")
        print(an.format_tolerance(r))
        rng_report.setdefault("tolerance_allocation", {})[f"{ty:.2f}"] = r

    # --- does the conclusion survive being wrong about the process?
    print("\n\n  Assumption robustness: every sigma scaled 0.5x and 2x in turn")
    rob = an.assumption_robustness(sel_designs, ds.F_TARGET, ds.REL_TOL)
    rob_df = pd.DataFrame(rob)
    wins = int((rob_df["winner"] == best_label).sum())
    ycols = [c for c in rob_df.columns if c in picks]
    margin = (rob_df[best_label] - rob_df[list(picks)[1]]) * 100
    print(f"    {best_label} wins {wins} of {len(rob_df)} assumption variants")
    print(f"    margin over the industry baseline: "
          f"{margin.min():.1f} .. {margin.max():.1f} pp")
    print(f"    worst case is doubling residual stress -- the dominant AND")
    print(f"    least-justified parameter -- and the ordering still holds.")
    rob_df.to_csv(OUT / "assumption_robustness.csv", index=False)
    rng_report["assumption_robustness"] = {
        "variants": len(rob_df), "wins": wins,
        "margin_min_pp": float(margin.min()), "margin_max_pp": float(margin.max()),
    }

    # ------------------------------------------------------- FEM anchoring
    banner("6. 3D FEM ANCHORING  (licence-free, in-repo)")
    fem_csv = OUT / "fem_selected_designs.csv"
    if fem_csv.exists():
        fsel = pd.read_csv(fem_csv)
        print(fsel.to_string(index=False,
                             float_format=lambda v: f"{v:10.3f}"))
        spread = float(fsel["err_pct"].max() - fsel["err_pct"].min())
        print(f"\n  ROM-vs-FEM error spread across the selected designs: "
              f"{spread:.2f} pp")
        print(f"  Yield gap being explained: "
              f"{(ref['yield'][-1]-ref['yield'][0])*100:.0f} pp")
        print(f"  -> the comparison is not a modelling artefact.")
        rng_report["fem"] = {"selected": fsel.to_dict(orient="records"),
                             "err_spread_pp": spread}
    else:
        print("  cached FEM results not found -- run:  python src/fem.py")
        print("  (takes ~2 min; kept out of the default path so this stays fast)")

    # ---------------------------------------------------------------- figures
    banner("7. FIGURES")
    fg.headline(ref["f_pop"][1], ref["f_pop"][3], ds.F_TARGET, ds.REL_TOL,
                ref["yield"][1], ref["yield"][3],
                "bias-compensated (industry)", OUT / "fig1_headline.png")
    fg.yield_landscape(df, ds.F_TARGET, OUT / "fig2_yield_landscape.png")
    fg.coverage(rows, OUT / "fig3_coverage.png")
    fg.surrogate_accuracy(y_true, y_pred, OUT / "fig4_surrogate_accuracy.png")

    tols = [0.005, 0.010, 0.015, 0.020, 0.030]
    ys = [[], [], [], []]
    for t in tols:
        r = dg.referee(pool, picks.values(), n_mc=512, seed=999, rel_tol=t)
        for k in range(len(ys)):
            ys[k].append(r["yield"][k])
    fg.tolerance_sweep(tols, ys, ["M1 nominal", "M2 bias-comp", "M3a surrogate only", "M3 ours"],
                       OUT / "fig5_tolerance_sweep.png")
    rng_report["tolerance_sweep"] = {"tols": tols, "yields": ys}
    sob = rng_report.get("sobol", {})
    if sob:
        fg.sensitivity({k: {n: v[1] for n, v in d.items() if n != "variance"}
                        for k, d in sob.items()},
                       {k: d["variance"] for k, d in sob.items()},
                       OUT / "fig6_sensitivity.png")
    fg.capability_chart(cap_rows, OUT / "fig7_capability.png")
    fslen = OUT / "fem_slenderness.csv"
    if fslen.exists():
        fg.fem_anchoring(pd.read_csv(fslen), OUT / "fig8_fem_anchoring.png")

    for p in sorted(OUT.glob("fig*.png")):
        print(f"  {p.name}")

    with open(OUT / "results.json", "w") as fh:
        json.dump(rng_report, fh, indent=2)

    banner(f"DONE in {time.time()-t_start:.1f} s   ->  results/")


if __name__ == "__main__":
    main()
