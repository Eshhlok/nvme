import os
import pandas as pd

FENCE = "`" * 3


def prettify_col(col: str) -> str:
    special = {
        "micro_f1": "Micro-F1",
        "macro_f1": "Macro-F1",
        "exact_match": "Exact-Match",
        "hamming_loss": "Hamming Loss",
        "held_out_combination": "Held-Out Combination",
        "eval_windows": "Eval Windows",
        "component_recalls": "Component Recalls",
        "ci95": "95% CI",
        "delta_macro_f1": "Delta Macro-F1",
        "delta_micro_f1": "Delta Micro-F1",
        "micro_f1_ci": "Micro-F1 95% CI",
        "macro_ci": "Macro-F1 95% CI",
        "exact_ci": "Exact-Match 95% CI",
        "excludes_zero": "Excludes Zero",
        "cpu_hold_slice_ms": "CPU Hold Slice (ms)",
        "cpu_recall": "CPU Recall",
        "downstream_partner_recall": "Partner Recall",
        "p_value": "p-value",
        "q_value": "BH q-value",
    }
    if col in special:
        return special[col]
    return col.replace("_", " ").title()


def format_cell(val, col: str) -> str:
    if pd.isna(val):
        return "—"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if val.is_integer() and any(k in col.lower() for k in ("window", "run", "count", "stage", "n_")):
            return str(int(val))
        if "ms" in col.lower() or "intensity" in col.lower():
            return f"`{val:.2f}`"
        if "delta" in col.lower() or "diff" in col.lower() or "excess" in col.lower():
            return f"`{val:+.4f}`"
        return f"`{val:.4f}`"
    s = str(val)
    if s.startswith("[") or "->" in s or ":" in s:
        return f"`{s}`"
    return s


def df_to_markdown(df: pd.DataFrame) -> list[str]:
    cols = list(df.columns)
    headers = [prettify_col(c) for c in cols]
    aligns = [":---" if i == 0 else ":---:" for i in range(len(cols))]
    md = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for _, row in df.iterrows():
        cells = [format_cell(row[c], c) for c in cols]
        md.append("| " + " | ".join(cells) + " |")
    return md


def main():
    overall = pd.read_csv("output/multilabel_overall_summary.csv")
    diffs = pd.read_csv("output/multilabel_paired_model_diffs.csv")
    mech = pd.read_csv("output/multilabel_rule_vs_ml_mechanisms.csv")
    indep_test = pd.read_csv("output/multilabel_independence_baseline.csv")
    indep_cv = pd.read_csv("output/phase2_cv_independence_baseline.csv")

    mask_cv_path = (
        "output/phase2_cv_masking_bh_controlled_B10000.csv"
        if os.path.exists("output/phase2_cv_masking_bh_controlled_B10000.csv")
        else "output/phase2_cv_masking_bh_controlled.csv"
    )
    mask_cv = pd.read_csv(mask_cv_path)

    cv_fold = pd.read_csv("output/phase2_grouped_cv_results.csv")
    lco = pd.read_csv("output/phase2_leave_combination_out.csv")
    lat = pd.read_csv("output/multilabel_diagnosis_latency.csv")

    lines = [
        "# Multi-Label Telemetry Fingerprinting for Concurrent Resource Interference in Disaggregated NVMe-oF Storage",
        "",
        "Discrete-event simulation, multi-label machine learning localization, signal-masking diagnostics, and an interactive observability console for diagnosing **concurrent resource interference** across a 7-stage disaggregated NVMe-over-Fabrics (NVMe-oF) storage pipeline. **All results come from simulation with illustrative (uncalibrated) parameters.**",
        "",
        "## Overview",
        "",
        "In shared NVMe-oF storage infrastructure, multiple resource bottlenecks frequently overlap in time—such as initiator CPU contention colliding with fabric congestion or target SSD saturation. Single-label classifiers assume at most one fault is active per window, forcing false either/or predictions during concurrent episodes.",
        "",
        "This framework models a **7-stage end-to-end NVMe-oF pipeline** (`Host CPU -> Host PCIe -> Host NIC -> Network Fabric -> Target NIC -> Target PCIe -> NVMe SSD`, unbounded FIFO `simpy.Resource` queues with capacities `[4, 2, 2, 1, 2, 2, 1]` and release-before-acquire stage handoff) in SimPy and evaluates multi-label classifiers trained on 63 multi-scale queue features extracted from `100 ms` telemetry windows (`1 ms` polling resolution) using a unified configuration (`common.py`).",
        "",
        "### Fault Taxonomy & Methodological Notes",
        "Each fault is a simulated background job or traffic source acting on one stage of the queueing model (for slot-holding faults, `intensity` scales the active duty cycle and terminates cleanly at the episode boundary; for `noisy_neighbour`, `intensity` scales the target-side Poisson arrival rate):",
        "1. **CPU Contention (`cpu_contention`):** Background jobs hold the initiator host CPU slots. *Deviation from prior single-label study:* `timed_cpu` uses uniform `20 ms` hold slices across all intensities (`rest_ms = 0.0` at `1.0x`), whereas the earlier single-label study used `100 ms` holds at full strength (`1.0x`). This removes the intensity-vs-granularity confound in `host_cpu_q_transitions`.",
        "2. **PCIe Contention (`pcie_contention`):** Background jobs hold the initiator host PCIe stage (`10 ms` holds, `2` hogs).",
        "3. **Network Congestion (`network_congestion`):** A background job holds the fabric stage (`3 ms` holds, `1` hog).",
        "4. **Noisy Neighbour (`noisy_neighbour`):** Competing tenant requests loading the Target NIC and Target PCIe queues (`1500 req/s` scaled by intensity).",
        "5. **SSD Saturation (`ssd_saturation`):** A background job holds the SSD stage (`5 ms` holds, `1` hog).",
        "",
        "> **Comparability Note:** The earlier single-label study's `97.1%` accuracy was evaluated on a single-fault dataset where at most one label was active per window. All metrics below are multi-label subset/per-label scores on a distinct concurrent-fault dataset and should not be compared directly to single-label accuracy.",
        "",
        "---",
        "",
        "## Key Benchmark Results (Primary Untuned Threshold `t = 0.50`)",
        "",
        "### 1. In-Distribution Held-Out Test Performance (Runs 49–60, `N = 960` Windows)",
        "| Model | Macro-F1 (95% Run-Clustered CI) | Micro-F1 | Exact-Match Subset (95% CI) | Hamming Loss |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    primary_df = overall[overall["threshold_mode"] == "default"]
    for _, r in primary_df.iterrows():
        lines.append(
            f"| {r['model']} | `{r['macro_f1_ci']}` | `{r['micro_f1']:.4f}` | `{r['exact_match_ci']}` | `{r['hamming_loss']:.4f}` |"
        )

    lines.extend([
        "",
        "#### Paired Run-Clustered Bootstrap Model Comparisons",
        "| Pairwise Model Comparison | $\\Delta$ Macro-F1 | 95% Run-Clustered CI | Statistically Distinct? |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for _, r in diffs.iterrows():
        distinct = "Yes" if r["significant"] else "No (Tie)"
        lines.append(
            f"| {r['comparison']} | `{r['delta_macro_f1']:+.4f}` | `{r['ci95']}` | {distinct} |"
        )

    rule_diff = diffs[diffs["comparison"].str.contains("Stage-Threshold Rule")].iloc[0]
    lines.extend([
        "",
        f"The three learned tree ensembles (`XGB Classifier Chain`, `XGB Binary Relevance`, and `Random Forest`) are statistically tied within run-clustered confidence intervals, while `XGB Classifier Chain` outperforms the train-fitted `Stage-Threshold Rule` by `{rule_diff['delta_macro_f1']:+.4f}` Macro-F1 (`{rule_diff['ci95']}`) and outperforms `Latency-Only XGBoost` by more than `0.52` Macro-F1.",
        "",
        "### 2. Per-Label Comparison of the Rule and the Learned Model (In-Distribution)",
        "| Fault | Rule Prec / Rec / F1 | ML Prec / Rec / F1 | Rule FP -> ML FP | Rule FN -> ML FN | Rule FP w/ Other Fault Active |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    for _, r in mech.iterrows():
        lines.append(
            f"| {r['fault']} | `{r['rule_precision']:.2f} / {r['rule_recall']:.2f} / {r['rule_f1']:.2f}` | "
            f"`{r['ml_precision']:.2f} / {r['ml_recall']:.2f} / {r['ml_f1']:.2f}` | "
            f"`{r['rule_fp']} -> {r['ml_fp']}` | `{r['rule_fn']} -> {r['ml_fn']}` | "
            f"`{r['rule_fp_other_fault_active']}/{r['rule_fp']}` |"
        )

    ssd_r = mech[mech["fault"] == "SSD"].iloc[0]
    net_r = mech[mech["fault"] == "Network"].iloc[0]
    lines.extend([
        "",
        f"The in-distribution ML gain is concentrated in the Network and SSD labels. Most of the rule's false positives for these labels occur while another fault is active (Network `{net_r['rule_fp_other_fault_active']}/{net_r['rule_fp']}`, SSD `{ssd_r['rule_fp_other_fault_active']}/{ssd_r['rule_fp']}`), which is *consistent with* static mean-queue cutoffs being confounded by other faults' queue effects. This table does not show which features the ML models use to avoid those errors.",
        f"* **SSD Saturation:** ML improves **precision** (`{ssd_r['rule_precision']:.2f} -> {ssd_r['ml_precision']:.2f}`, false positives `{ssd_r['rule_fp']} -> {ssd_r['ml_fp']}`) while recall is essentially unchanged (`{ssd_r['rule_recall']:.2f} -> {ssd_r['ml_recall']:.2f}`, misses `{ssd_r['rule_fn']} -> {ssd_r['ml_fn']}`).",
        f"* **Network Congestion:** ML improves **recall** (`{net_r['rule_recall']:.2f} -> {net_r['ml_recall']:.2f}`, misses `{net_r['rule_fn']} -> {net_r['ml_fn']}`) and also reduces false positives (`{net_r['rule_fp']} -> {net_r['ml_fp']}`).",
        "",
        "### 3. Unseen-Combination Generalization & Stage-Restricted Feature Ablation (Headline Finding)",
        "When evaluated via strict run-disjoint **Leave-Combination-Out** (`GroupKFold` by `run_id`, with all windows containing the held-out combination stripped from training runs), full 63-feature models generalize poorly to unseen 2-fault pairs—succeeding only on the `CPU + PCIe + NoisyNeigh` triple—whereas the `Stage-Threshold Rule` maintains ~`0.91` Micro-F1 across all combinations:",
        "",
        "| Held-Out Unseen Combination | Model | Eval Windows | Micro-F1 | Exact-Match | Component Recalls |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ])

    for _, r in lco.iterrows():
        lines.append(
            f"| {r['held_out_combination']} | {r['model']} | {r['eval_windows']} | "
            f"`{r['micro_f1']:.4f}` | `{r['exact_match']:.4f}` | `{r['component_recalls']}` |"
        )

    lco_means = lco.groupby("model")[["micro_f1", "exact_match"]].mean()
    rule_lco_mf1 = lco_means.loc["Stage-Threshold Rule", "micro_f1"]
    cc_lco_mf1 = lco_means.loc["XGB Classifier Chain", "micro_f1"]

    lines.extend([
        "",
        f"Averaged across the four held-out combinations, `XGB Classifier Chain` (all 63 features) scores `{cc_lco_mf1:.4f}` Micro-F1 versus `{rule_lco_mf1:.4f}` for the `Stage-Threshold Rule`. This is *consistent with* the full-feature models learning combination-specific cross-stage patterns that do not transfer to unseen combinations; the add-back experiment below tests the role of cross-stage features directly. Which specific cross-stage features are responsible was not tested.",
    ])

    # Phase 2D: Stage-Restricted LCO
    if os.path.exists("output/phase2d_stage_restricted_lco.csv"):
        p2d_lco = pd.read_csv("output/phase2d_stage_restricted_lco.csv")
        p2d_means = p2d_lco.groupby("model")["micro_f1"].mean()
        try:
            sr_m = p2d_means["XGB Stage-Restricted"]
            rl_m = p2d_means["Stage-Threshold Rule"]
            al_m = p2d_means["XGB Binary Relevance (63 feat)"]
            p2d_summary = (
                f"Averaged over the four held-out combinations, mean Micro-F1 is `{sr_m:.4f}` (stage-restricted) versus `{al_m:.4f}` (all 63 features) and `{rl_m:.4f}` (rule). "
                f"Restriction therefore largely closes the gap to the rule; the remaining difference is not statistically significant (see Phase 2E)."
            )
        except KeyError:
            p2d_summary = ""
        lines.extend([
            "",
            "#### Phase 2D: Per-Label Stage-Restricted Feature Ablation (Unseen Combinations)",
            "Restricting each label's XGBoost classifier strictly to its own stage's 9 queue features (`18` for Noisy Neighbour across Target NIC and Target PCIe) removes the cross-stage inputs. " + p2d_summary,
            "",
            *df_to_markdown(p2d_lco),
        ])

    # Phase 2E: Off-Stage Add-Back Experiment
    if os.path.exists("output/phase2e_addback_curve.csv"):
        p2e_curve = pd.read_csv("output/phase2e_addback_curve.csv")
        lines.extend([
            "",
            "#### Phase 2E: Off-Stage Feature Add-Back Curve",
            "Adding off-stage feature groups back into each per-label classifier (`own` = own stage only, `own+1` / `own+3` = plus one / three other stages, `all` = all 7 stages) lowers unseen-combination Micro-F1 at each step, so off-stage features account for the generalization loss. 95% CIs resample whole runs (B = 5000).",
            "",
            *df_to_markdown(p2e_curve),
        ])
    if os.path.exists("output/phase2e_addback_paired_diffs.csv"):
        p2e_diffs = pd.read_csv("output/phase2e_addback_paired_diffs.csv")
        lines.extend([
            "",
            *df_to_markdown(p2e_diffs),
        ])

    # Phase 2F: In-Distribution Trade-Off CIs
    if os.path.exists("output/phase2f_cv_ci.csv"):
        p2f_ci = pd.read_csv("output/phase2f_cv_ci.csv")
        tradeoff = ""
        if os.path.exists("output/phase2f_cv_paired_diffs.csv"):
            d = pd.read_csv("output/phase2f_cv_paired_diffs.csv")
            row = d[(d["A"] == "stage_restricted") & (d["B"] == "all63_BR")]
            if len(row):
                cost = -float(row.iloc[0]["delta"]) * 100
                tradeoff = f" Stage restriction costs about `{cost:.1f}` Macro-F1 points in-distribution."
        lines.extend([
            "",
            "#### Phase 2F: In-Distribution Accuracy vs. Compositional Generalization Trade-Off (5-Fold CV)",
            "Stage restriction trades a small in-distribution reduction for much better generalization to unseen combinations (Phase 2D/2E)." + tradeoff + " *(Note: stage restriction encodes the same fault-to-stage mapping prior as the rule, so it is a design lesson about causal locality, not unsupervised stage discovery.)*",
            "",
            *df_to_markdown(p2f_ci),
        ])
    if os.path.exists("output/phase2f_cv_paired_diffs.csv"):
        p2f_diffs = pd.read_csv("output/phase2f_cv_paired_diffs.csv")
        lines.extend([
            "",
            *df_to_markdown(p2f_diffs),
        ])

    # Section 4: Sub-Saturation Intensity Sweep (summarised)
    if os.path.exists("output/phase2_intensity_sweep_models.csv"):
        sweep = pd.read_csv("output/phase2_intensity_sweep_models.csv")
        piv = sweep.groupby(["intensity", "model"])[["recall", "exact_match"]].mean().unstack("model")
        order = [("rule", "Rule"), ("chain_all63", "Chain (63 feat)"), ("stage_restricted", "Stage-Restricted")]
        order = [(k, n) for k, n in order if ("recall", k) in piv.columns]

        lines.extend([
            "",
            "### 4. Sub-Saturation Intensity Sensitivity (`0.25x – 1.00x`)",
            "All models were trained on intensities in `[0.65x, 1.00x]` and tested on single-fault scenarios at `0.25x`–`1.00x` (`36` windows per fault and intensity cell). The table averages over the five faults. Cell-level CIs are in `output/phase2_intensity_sweep_models.csv`; no paired significance test was run across models here, so this comparison is descriptive.",
            "",
            "| Intensity | " + " | ".join(f"{n} Recall" for _, n in order) + " | " + " | ".join(f"{n} Exact-Match" for _, n in order) + " |",
            "| :--- | " + " | ".join(":---:" for _ in order) + " | " + " | ".join(":---:" for _ in order) + " |",
        ])
        for inten in piv.index:
            rec = " | ".join(f"`{piv.loc[inten, ('recall', k)]:.3f}`" for k, _ in order)
            exm = " | ".join(f"`{piv.loc[inten, ('exact_match', k)]:.3f}`" for k, _ in order)
            lines.append(f"| `{inten:.2f}x` | {rec} | {exm} |")

        nn = sweep[(sweep["fault"] == "NoisyNeigh") & (sweep["intensity"] == 0.25)]["recall"]
        nn_txt = ""
        if len(nn):
            nn_txt = f" Noisy Neighbour recall at `0.25x` is `{nn.max():.2f}` for every model (undetected)."
        lines.extend([
            "",
            "At `0.25x` and `0.50x` (below the training range) the rule's mean recall is at least as high as the learned models'; at `0.75x` and `1.00x` the learned models are equal or slightly ahead." + nn_txt,
        ])

    # Phase 2G: CPU hold-slice sensitivity
    if os.path.exists("output/phase2_cpu_granularity.csv"):
        gran = pd.read_csv("output/phase2_cpu_granularity.csv")
        lines.extend([
            "",
            "#### Phase 2G: CPU Hold-Slice Sensitivity (CPU at `0.75x`, chain model)",
            "CPU-fault detectability depends on the hold-slice length (`2 ms` slices are detected poorly; `10–20 ms` slices well), which is why the slice length is fixed and documented in the Fault Taxonomy.",
            "",
            *df_to_markdown(gran),
        ])

    # Section 5: Phase 2H Zero-Completion Audit & High Baseline Utilization Sweep
    has_zero_audit = os.path.exists("output/phase2h_zero_completion_windows.csv")
    has_high_util = os.path.exists("output/phase2h_high_utilization.csv")
    if has_zero_audit or has_high_util:
        lines.extend([
            "",
            "### 5. Baseline Load Utilization Sensitivity & Zero-Completion Audit (Phase 2H)",
        ])

    if has_zero_audit:
        z_df = pd.read_csv("output/phase2h_zero_completion_windows.csv")
        reg_rows = z_df[z_df["group_type"] == "Regime (All 60 Runs)"]
        tot_w = int(reg_rows["total_windows"].sum())
        tot_z = int(reg_rows["zero_comp_windows"].sum())
        tot_pct = 100.0 * tot_z / max(1, tot_w)

        lines.extend([
            "#### Phase 2H-A: Zero-Completion `100 ms` Window Audit (`Latency-Only XGBoost` Blind Spot)",
            f"Across all `{tot_w:,}` primary windows, only `{tot_z}` (`{tot_pct:.2f}%`) record zero completed reads (`latency_mean == 0` and `latency_max == 0`). On held-out test windows with zero completions, `Latency-Only XGBoost` gets `0.0000` recall because a stalled path is indistinguishable from an idle window, though its overall collapse persists mainly on non-zero-completion windows:",
            "",
            "| Slice / Group | Category | Total Windows | Zero-Comp Windows | Zero-Comp (%) | Test Lat-XGB Recall (Zero-Comp) | Test Lat-XGB Recall (Non-Zero Comp) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for _, r in z_df.iterrows():
            rec_z = "—" if pd.isna(r["test_lat_xgb_recall_on_zero_comp"]) else f"`{r['test_lat_xgb_recall_on_zero_comp']:.4f}`"
            rec_nz = "—" if pd.isna(r["test_lat_xgb_recall_on_nonzero_comp"]) else f"`{r['test_lat_xgb_recall_on_nonzero_comp']:.4f}`"
            lines.append(
                f"| {r['group_type']} | {r['category']} | {int(r['total_windows'])} | "
                f"{int(r['zero_comp_windows'])} | `{r['zero_comp_pct']:.2f}%` | {rec_z} | {rec_nz} |"
            )

    if has_high_util:
        hu_df = pd.read_csv("output/phase2h_high_utilization.csv")
        model_cols = [
            ("Stage-Threshold Rule", "Rule"),
            ("Latency-Only XGBoost", "Lat-XGB"),
            ("Random Forest Multi-Output", "RF"),
            ("XGB Binary Relevance", "XGB BR"),
            ("XGB Classifier Chain", "XGB Chain"),
        ]
        lines.extend([
            "",
            "#### Phase 2H-B: Auxiliary High Baseline Utilization Sweep (`5% – 65%` SSD Bottleneck Load)",
            "Sweeping Poisson arrival rates from `50 req/s` (`5%` SSD utilization, `1,000 req/s` SSD service capacity) up to `300–650 req/s` (`30%–65%` SSD utilization, `12` train / `6` test runs per load level, `t = 0.50`) tests whether per-stage queue localization still outperforms static rules and scalar latency under standing baseline queues (`Macro-F1 / Exact-Match` shown below; full metrics in `output/phase2h_high_utilization.csv`):",
            "",
            "| Arrival Rate (SSD Load) | Baseline SSD Q / Lat | Zero-Comp | " + " | ".join(f"{lbl} (Macro-F1 / Exact)" for _, lbl in model_cols) + " |",
            "| :--- | :---: | :---: | " + " | ".join(":---:" for _ in model_cols) + " |",
        ])
        for rate, grp in hu_df.groupby("arrival_rate_rps", sort=True):
            first = grp.iloc[0]
            regime_lbl = str(first["utilization_regime"]).replace(" (Target 50-70%)", "")
            q_lat = f"`{first['baseline_ssd_q_mean']:.4f}` / `{first['baseline_latency_ms']:.2f} ms`"
            z_pct = f"`{first['test_zero_comp_pct']:.2f}%`"
            by_model = grp.set_index("model")
            cells = []
            for m_key, _ in model_cols:
                if m_key in by_model.index:
                    mr = by_model.loc[m_key]
                    cells.append(f"`{mr['macro_f1']:.4f} / {mr['exact_match']:.4f}`")
                else:
                    cells.append("—")
            lines.append(
                f"| `{int(rate)} req/s` ({regime_lbl}) | {q_lat} | {z_pct} | " + " | ".join(cells) + " |"
            )

        hi = hu_df[hu_df["arrival_rate_rps"].isin([500, 650])]
        hi_cc = hi[hi["model"] == "XGB Classifier Chain"]
        hi_rl = hi[hi["model"] == "Stage-Threshold Rule"]
        hi_lt = hi[hi["model"] == "Latency-Only XGBoost"]
        if len(hi_cc) > 0 and len(hi_rl) > 0:
            lines.extend([
                "",
                f"At `50%–65%` SSD utilization (`500–650 req/s`, `{hi['test_zero_comp_pct'].max():.2f}%` zero-completion windows), standing baseline queues (`ssd_q_mean = {hi['baseline_ssd_q_mean'].min():.2f}–{hi['baseline_ssd_q_mean'].max():.2f}`) degrade the static `Stage-Threshold Rule` to `{hi_rl['macro_f1'].min():.4f}–{hi_rl['macro_f1'].max():.4f}` Macro-F1 (`{hi_rl['exact_match'].min():.4f}–{hi_rl['exact_match'].max():.4f}` Exact-Match), whereas `XGB Classifier Chain` rises to `{hi_cc['macro_f1'].min():.4f}–{hi_cc['macro_f1'].max():.4f}` Macro-F1 (`{hi_cc['exact_match'].min():.4f}–{hi_cc['exact_match'].max():.4f}` Exact-Match). `Latency-Only XGBoost` remains at `{hi_lt['macro_f1'].min():.4f}–{hi_lt['macro_f1'].max():.4f}` Macro-F1 even with zero empty windows.",
            ])

    # Section 6: Independence Baseline
    lines.extend([
        "",
        "### 6. Concurrency Cost Beyond Independent Per-Label Errors",
        "To test whether multi-fault exact-match degradation exceeds independent per-label error accumulation, we compare observed exact-match accuracy on full-coverage windows against the independence baseline $\\prod_{i \\in S} r_i \\prod_{j \\notin S} (1 - \\alpha_j)$:",
        "",
        "| Evaluation Split | Regime | Windows | Observed Exact-Match (95% CI) | Expected Independent Exact-Match (95% CI) | Excess Concurrency Drop (95% CI) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])

    for split_name, idf in [("Held-Out Test (12 runs)", indep_test), ("Pooled 5-Fold CV OOF (60 runs)", indep_cv)]:
        for _, r in idf.iterrows():
            lines.append(
                f"| {split_name} | {r['regime']} | {r['windows']} | "
                f"`{r['observed_exact_match']:.4f} {r['obs_ci95']}` | "
                f"`{r['independence_expected_exact_match']:.4f} {r['exp_ci95']}` | "
                f"`{r['excess_concurrency_drop']:+.4f} {r['excess_drop_ci95']}` |"
            )

    lines.extend([
        "",
        "For concurrent **pairs**, the 95% confidence interval for excess concurrency drop includes zero in both the held-out test split and the pooled 60-run CV; for **triples**, any excess drop is small and borderline (the pooled lower bound is near zero and was below zero when re-run under a different XGBoost version). Thus, exact-match degradation under concurrency is explained mostly by multiplicative accumulation of per-label error rates rather than a clear super-additive failure.",
        "",
        "### 7. Pre-Specified Directional Signal Masking Analysis (Pooled 60-Run CV OOF)",
    ])

    sig_cv = mask_cv[(mask_cv["delta_recall"] < 0) & (mask_cv["q_bh_1sided_int_ctrl"] < 0.05)]
    if len(sig_cv) > 0:
        sig_items = [
            f"`{r['target_fault']} | {r['partner_fault']}` (`{r['recall_without']:.2f} -> {r['recall_with']:.2f}`, "
            f"$\\Delta$ = `{r['delta_recall']:+.4f}` `{r['ci95_delta']}`, 1-sided intensity-controlled BH `q = {r['q_bh_1sided_int_ctrl']:.4f}`)"
            for _, r in sig_cv.iterrows()
        ]
        if len(sig_cv) == 1:
            only = sig_cv.iloc[0]
            scope_txt = (
                f"Because the remaining {20 - len(sig_cv)} pairs do not survive multiple-testing correction, masking in this simulation is specific to "
                f"`{only['partner_fault']} -> {only['target_fault']}` rather than a general upstream-to-downstream rule."
            )
        else:
            scope_txt = f"The remaining {20 - len(sig_cv)} pairs do not survive multiple-testing correction."
        masking_verdict = (
            f"Using a **pre-specified one-sided** intensity-controlled test ($H_1$: target recall decreases when partner fault is active) "
            f"with Benjamini–Hochberg FDR correction across all 20 ordered fault pairs (`B = 10,000` bootstrap draws on pooled 60-run CV OOF windows), "
            f"**{len(sig_cv)} of 20 pairs survives**: {', '.join(sig_items)}. "
            f"A plausible but untested explanation is that backlog at an upstream stage delays and spreads request arrivals at downstream queues, weakening their signature. "
            f"{scope_txt}"
        )
    else:
        masking_verdict = (
            "Using a **pre-specified one-sided** intensity-controlled test with Benjamini–Hochberg FDR correction across all 20 ordered fault pairs, "
            "no pair survives at `q < 0.05` after intensity control."
        )

    lines.extend([
        masking_verdict,
        "",
        "| Target Fault | Active Partner | Pooled CV Windows ($N_{\\text{with}}$ / $N_{\\text{without}}$) | Recall With -> Without | $\\Delta$ Recall (95% CI) | 1-Sided Int-Ctrl BH $q$ | 2-Sided Int-Ctrl BH $q$ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    neg_cv = mask_cv[mask_cv["delta_recall"] < 0].head(5)
    for _, r in neg_cv.iterrows():
        lines.append(
            f"| {r['target_fault']} | {r['partner_fault']} | `{r['n_with']} / {r['n_without']}` | "
            f"`{r['recall_with']:.4f} -> {r['recall_without']:.4f}` | "
            f"`{r['delta_recall']:+.4f} {r['ci95_delta']}` | "
            f"`{r['q_bh_1sided_int_ctrl']:.4f}` | `{r['q_bh_2sided_int_ctrl']:.4f}` |"
        )

    cv_sum = cv_fold.groupby("model")[["macro_f1", "micro_f1", "exact_match", "hamming_loss"]].agg(["mean", "std"])
    cc_cv_m = cv_sum.loc["xgb_classifier_chain", ("macro_f1", "mean")]
    cc_cv_s = cv_sum.loc["xgb_classifier_chain", ("macro_f1", "std")]
    cc_cv_em = cv_sum.loc["xgb_classifier_chain", ("exact_match", "mean")]

    med_min = lat["median_latency_ms"].min()
    med_max = lat["median_latency_ms"].max()

    lines.extend([
        "",
        "### 8. Overall 5-Fold CV & Episode Diagnosis Latency",
        f"* **5-Fold Run-Grouped Cross-Validation (`N = 4,800` Windows, All 60 Runs):** `XGB Classifier Chain` achieves `{cc_cv_m:.4f} +/- {cc_cv_s:.4f}` Macro-F1 and `{cc_cv_em:.4f}` Exact-Match.",
        f"* **Episode Diagnosis Latency:** Enforcing both ground-truth overlap (`y_fault == 1`) and positive prediction (`pred == 1`), median diagnosis latency is `{med_min:.1f}–{med_max:.1f} ms` across isolated and concurrent episodes—governed by the `100 ms` telemetry window grid rather than model inference lag.",
        "",
        "---",
        "",
        "## Limitations & Reproducibility Notes",
        "1. **Discrete-Event Simulation Abstraction:** The SimPy model captures 7-stage FIFO queueing dynamics for a single initiator–target path, abstracting hardware NVMe queue-pair arbitration, RDMA congestion control (PFC/ECN), and SSD garbage-collection tails. Parameters are illustrative, not calibrated to a device.",
        "2. **Dataset Scale & Baseline Load:** Primary experiments span `60` simulated runs (`4,800` windows total; `12` held-out test runs in Phase 1) at a `50 req/s` baseline arrival rate (`5%` SSD utilization); higher baseline loads up to `65%` SSD utilization (`650 req/s`) are evaluated separately in Section 5.",
        "3. **Bounded Primary Intensity Regime:** Primary concurrent runs sample intensities in `[0.65, 1.0]` (`[0.75, 1.0]` for noisy neighbour); sub-saturation behaviour (`0.25x–0.50x`) is evaluated separately in Section 4 with descriptive comparisons only.",
        "4. **Shared Combination Mix in Val/Test:** Validation and test splits cycle over the same multi-fault combination schedule; combination generalization is isolated via the run-disjoint Leave-Combination-Out benchmark in Section 3.",
        "5. **CPU Fault Granularity Deviation:** `timed_cpu` uses `20 ms` slices at all intensities (`rest_ms = 0.0` at `1.0x`), differing from the `100 ms` full-strength blocks in our earlier single-label study (see Phase 2G).",
        "6. **XGBoost Version Sensitivity:** Reference Phase 1 XGBoost numbers were generated under `xgboost==3.2.0`; running under `xgboost==3.4.1` shifts XGBoost F1 scores by `~0.002–0.004` (well within the 95% bootstrap confidence intervals), while `Random Forest` and `Stage-Threshold Rule` reproduce identically.",
        "7. **Stage-Restricted Model Uses Prior Knowledge:** It relies on the known fault-to-stage mapping, as the rule does; it does not discover that mapping.",
        "8. **Simulation Only:** No physical NVMe-oF testbed, real telemetry noise, or multi-initiator topology was evaluated.",
        "",
        "---",
        "",
        "## Repository Structure",
        "",
        FENCE + "text",
        "├── common.py                           # Unified fault classes, XGB/RF hyperparameters & stage rule",
        "├── pipeline.py                         # 7-stage SimPy NVMe-oF storage pipeline model",
        "├── workload.py                         # Stochastic NVMe-oF I/O arrival generator",
        "├── telemetry.py                        # 1 ms queue depth & end-to-end latency collector",
        "├── random_faults.py                    # Parameterized interference injectors (unified 20 ms CPU slices)",
        "├── generate_multilabel_dataset.py      # 60-run concurrent fault episode simulator",
        "├── extract_multilabel_features.py      # 100 ms windowing, 63 queue features & exact overlap labels",
        "├── train_multilabel.py                 # Unified model training, threshold tuning & JSON rule export",
        "├── eval_extensions.py                  # BH intensity-controlled masking, independence CIs & error breakdown",
        "├── evaluate_multilabel.py              # Held-out test evaluation, bootstrap CIs & diagnosis latency",
        "├── analyze_multilabel_diagnostics.py   # Phase 1 publication figure generator",
        "├── generate_bonus_charts.py            # Run #60 timeline, feature importance & intensity comparison",
        "├── run_phase2_robustness.py            # 5-fold OOF CV, rule-included LCO, intensity & CPU slice sweeps",
        "├── run_masking_b10000.py               # Pooled masking test with 10,000 bootstrap draws",
        "├── run_stage_restricted_lco.py         # Phase 2D per-label stage-restricted LCO ablation",
        "├── run_stage_addback_lco.py            # Phase 2E off-stage feature add-back LCO sweep",
        "├── run_stage_addback_analysis.py       # Phase 2E paired bootstrap CIs for add-back curve",
        "├── run_stage_restricted_cv_ci.py       # Phase 2F in-distribution CIs for stage-restricted vs full ML",
        "├── run_intensity_sweep_models.py       # Intensity sweep: chain vs stage-restricted vs rule",
        "├── run_zero_completion_audit.py        # Phase 2H-A zero-completion 100 ms window audit",
        "├── run_phase2h_high_utilization.py     # Phase 2H-B 5%-65% SSD baseline utilization sweep",
        "├── plot_phase2_robustness.py           # Phase 2 robustness figure generator",
        "├── generate_readme.py                  # Auto-generates README.md directly from output/*.csv",
        "├── dashboard.py                        # Interactive Streamlit & Plotly observability console",
        "├── run_all.py                          # Cross-platform end-to-end pipeline runner (recommended)",
        "├── run_all.sh                          # Same pipeline for Linux/macOS/Git Bash",
        "├── requirements.txt                    # Pinned Python dependencies",
        "├── legacy/                             # Archived single-label scripts from earlier baseline study",
        "└── output/                             # Saved summary metrics (.csv), thresholds (.json) & figures (.png)",
        FENCE,
        "",
        "---",
        "",
        "## Quickstart",
        "",
        "### 1. Environment Setup",
        FENCE + "bash",
        "python -m venv venv",
        "source venv/bin/activate        # Windows PowerShell: venv\\Scripts\\activate",
        "pip install -r requirements.txt",
        FENCE,
        "",
        "### 2. Reproduce Full Experimental Pipeline (about 20 minutes)",
        "Works on Windows, macOS and Linux:",
        FENCE + "bash",
        "python run_all.py",
        "python -u run_zero_completion_audit.py",
        "python -u run_phase2h_high_utilization.py",
        "python -u generate_readme.py",
        FENCE,
        "",
        "If a step fails, the runner prints the step number; resume with `python run_all.py --from <step>`. (`bash run_all.sh` runs the core steps on Linux, macOS or Git Bash.)",
        "",
        "### 3. Launch Interactive Telemetry Console",
        FENCE + "bash",
        "streamlit run dashboard.py",
        FENCE,
    ])

    with open("README.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("README.md regenerated directly from output/*.csv.")


if __name__ == "__main__":
    main()