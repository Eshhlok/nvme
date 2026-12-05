import pandas as pd

FENCE = chr(96) * 3


def main():
    overall = pd.read_csv("output/multilabel_overall_summary.csv")
    diffs = pd.read_csv("output/multilabel_paired_model_diffs.csv")
    mech = pd.read_csv("output/multilabel_rule_vs_ml_mechanisms.csv")
    indep_test = pd.read_csv("output/multilabel_independence_baseline.csv")
    indep_cv = pd.read_csv("output/phase2_cv_independence_baseline.csv")
    mask_test = pd.read_csv("output/multilabel_masking_bh_controlled.csv")
    mask_cv = pd.read_csv("output/phase2_cv_masking_bh_controlled.csv")
    cv_fold = pd.read_csv("output/phase2_grouped_cv_results.csv")
    lco = pd.read_csv("output/phase2_leave_combination_out.csv")
    lat = pd.read_csv("output/multilabel_diagnosis_latency.csv")

    lines = [
        "# Multi-Label Telemetry Fingerprinting for Concurrent Resource Interference in Disaggregated NVMe-oF Storage",
        "",
        "Discrete-event simulation, multi-label machine learning localization, causal masking diagnostics, and interactive observability console for diagnosing **concurrent resource interference** across a 7-stage disaggregated NVMe-over-Fabrics (NVMe-oF) storage pipeline.",
        "",
        "## Overview",
        "",
        "In shared NVMe-oF storage infrastructure, multiple resource bottlenecks frequently overlap in time—such as initiator CPU contention colliding with fabric congestion or target SSD saturation. Single-label classifiers assume at most one fault is active per window, forcing false either/or predictions during concurrent episodes.",
        "",
        "This framework models a **7-stage end-to-end NVMe-oF pipeline** (`Host CPU -> Host PCIe -> Host NIC -> Network Fabric -> Target NIC -> Target PCIe -> NVMe SSD`) in SimPy and evaluates multi-label classifiers trained on 63 multi-scale queue features extracted from `100 ms` telemetry windows (`1 ms` polling resolution) using a unified hyperparameter and rule configuration (`common.py`).",
        "",
        "### Fault Taxonomy & Deviation from Prior Single-Label Paper",
        "1. **CPU Contention (`cpu_contention`):** Initiator host CPU core saturation delaying I/O submission. *Methodological deviation from single-label journal baseline:* `timed_cpu` now uses uniform `20 ms` hold slices across all intensities (`rest_ms = 0.0` at `1.0x`), whereas the prior single-label paper used `100 ms` holds at full strength (`1.0x`). This eliminates the intensity-vs-granularity confound in `host_cpu_q_transitions`.",
        "2. **PCIe Contention (`pcie_contention`):** Initiator host PCIe root-complex bus contention (`10 ms` holds, `2` hogs).",
        "3. **Network Congestion (`network_congestion`):** Fabric switch/link bandwidth saturation (`3 ms` holds, `1` hog).",
        "4. **Noisy Neighbour (`noisy_neighbour`):** Competing tenant traffic flooding Target NIC and Target PCIe queues (`1500 req/s` scaled by intensity).",
        "5. **SSD Saturation (`ssd_saturation`):** Backend NVMe flash controller queue saturation (`5 ms` holds, `1` hog).",
        "",
        "---",
        "",
        "## Key Benchmark Results (Unified Configuration, Primary Untuned Threshold `t = 0.50`)",
        "",
        "### 1. Held-Out Test Set Performance (Runs 49–60, `N = 960` Windows)",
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
        f"The three learned tree ensembles (`XGB Classifier Chain`, `XGB Binary Relevance`, and `Random Forest`) are statistically tied within run-clustered confidence intervals, while `XGB Classifier Chain` outperforms the train-fitted `Stage-Threshold Rule` by `{rule_diff['delta_macro_f1']:+.4f}` Macro-F1 (`{rule_diff['ci95']}`).",
        "",
        "### 2. Why ML Outperforms the Stage-Threshold Rule (Per-Label Error Mechanism)",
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
        "The mechanism behind the ML gain differs by bottleneck stage:",
        f"* **SSD Saturation:** ML improves **precision** (`{ssd_r['rule_precision']:.2f} -> {ssd_r['ml_precision']:.2f}`, cutting false positives from `{ssd_r['rule_fp']}` to `{ssd_r['ml_fp']}`) while recall moves from `{ssd_r['rule_recall']:.2f}` to `{ssd_r['ml_recall']:.2f}` (`{ssd_r['rule_fn']} -> {ssd_r['ml_fn']}` misses)—filtering out false threshold crossings triggered when other faults are active.",
        f"* **Network Congestion:** ML improves primarily **recall** (`{net_r['rule_recall']:.2f} -> {net_r['ml_recall']:.2f}`, cutting missed detections from `{net_r['rule_fn']}` to `{net_r['ml_fn']}`) alongside reducing false positives (`{net_r['rule_fp']} -> {net_r['ml_fp']}`, precision `{net_r['rule_precision']:.2f} -> {net_r['ml_precision']:.2f}`), capturing temporal burst patterns (`_transitions`, `_nonzero`) that static mean-queue thresholds miss.",
        "",
        "### 3. Concurrency Cost Beyond Independent Per-Label Errors",
        "To test whether multi-fault degradation is merely the product of isolated per-label error rates or a genuine concurrency interaction, we compare observed exact-match accuracy on full-coverage windows against the independence baseline $\\prod_{i \\in S} r_i \\prod_{j \\notin S} (1 - \\alpha_j)$:",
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

    ssd_pcie_test = mask_test[(mask_test["target_fault"] == "SSD") & (mask_test["partner_fault"] == "PCIe")].iloc[0]
    sig_cv = mask_cv[(mask_cv["delta_recall"] < 0) & (mask_cv["q_bh_1sided_int_ctrl"] < 0.05)]

    if len(sig_cv) > 0:
        sig_items = [
            f"`{r['target_fault']} | {r['partner_fault']}` (`{r['delta_recall']:+.4f}`, 1-sided BH `q = {r['q_bh_1sided_int_ctrl']:.4f}`)"
            for _, r in sig_cv.iterrows()
        ]
        masking_verdict = (
            f"On the 12-run test split alone (`N = {ssd_pcie_test['n_with']}` with-partner windows), `SSD | PCIe` shows a directional drop "
            f"(`{ssd_pcie_test['delta_recall']:+.4f}`) that does not survive 2-sided intensity-controlled BH correction (`q = {ssd_pcie_test['q_bh_2sided_int_ctrl']:.4f}`). "
            f"Pooling out-of-fold predictions across all 60 runs (~5x sample size) confirms statistically significant 1-sided intensity-controlled masking drops for "
            f"{', '.join(sig_items)}, whereas positive deltas in the full 20-pair matrix (such as `PCIe | CPU` at `1.00` recall) reflect upper-bound ceiling effects rather than masking."
        )
    else:
        ssd_pcie_cv = mask_cv[(mask_cv["target_fault"] == "SSD") & (mask_cv["partner_fault"] == "PCIe")].iloc[0]
        masking_verdict = (
            f"On the 12-run test split (`N = {ssd_pcie_test['n_with']}`), `SSD | PCIe` shows a directional drop (`{ssd_pcie_test['delta_recall']:+.4f}`, "
            f"2-sided intensity-controlled BH `q = {ssd_pcie_test['q_bh_2sided_int_ctrl']:.4f}`). Across all 60 runs (`N = {ssd_pcie_cv['n_with']}` pooled OOF windows), "
            f"`SSD | PCIe` remains a directional downstream drop (`{ssd_pcie_cv['delta_recall']:+.4f}`, 1-sided BH `q = {ssd_pcie_cv['q_bh_1sided_int_ctrl']:.4f}`), "
            f"while positive deltas in the 20-pair matrix reflect upper-bound ceiling effects rather than masking."
        )

    lines.extend([
        "",
        "Both on the held-out test set and across all 60 runs (`5-fold CV OOF`), concurrent pairs and triples exhibit a statistically significant **excess exact-match drop** beyond independent single-fault error accumulation.",
        "",
        "### 4. Directional Signal Masking Analysis (Pooled 60-Run CV OOF & Intensity-Controlled)",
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

    lco_means = lco.groupby("model")[["micro_f1", "exact_match"]].mean()
    rule_lco_mf1 = lco_means.loc["Stage-Threshold Rule", "micro_f1"]
    cc_lco_mf1 = lco_means.loc["XGB Classifier Chain", "micro_f1"]
    rule_lco_em = lco_means.loc["Stage-Threshold Rule", "exact_match"]
    cc_lco_em = lco_means.loc["XGB Classifier Chain", "exact_match"]

    med_min = lat["median_latency_ms"].min()
    med_max = lat["median_latency_ms"].max()

    lines.extend([
        "",
        "### 5. Robustness & Generalization Suite",
        f"* **5-Fold Run-Grouped Cross-Validation (`N = 4,800` Windows, All 60 Runs):** `XGB Classifier Chain` achieves `{cc_cv_m:.4f} +/- {cc_cv_s:.4f}` Macro-F1 and `{cc_cv_em:.4f}` Exact-Match.",
        f"* **Episode Diagnosis Latency:** Valid positive-window median diagnosis latency is `{med_min:.1f}–{med_max:.1f} ms` across isolated and concurrent episodes.",
        f"* **Run-Disjoint Leave-Combination-Out Generalization:** Evaluated via 5-fold `GroupKFold` by `run_id` with all windows of the held-out combination stripped from training runs. Across the four held-out combinations, `XGB Classifier Chain` averages `{cc_lco_mf1:.4f}` Micro-F1 (`{cc_lco_em:.4f}` Exact-Match) versus `{rule_lco_mf1:.4f}` Micro-F1 (`{rule_lco_em:.4f}` Exact-Match) for the `Stage-Threshold Rule`:",
        "",
        "| Held-Out Unseen Combination | Model | Eval Windows | Micro-F1 | Exact-Match | Component Recalls |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ])

    for _, r in lco.iterrows():
        lines.append(
            f"| {r['held_out_combination']} | {r['model']} | {r['eval_windows']} | "
            f"`{r['micro_f1']:.4f}` | `{r['exact_match']:.4f}` | `{r['component_recalls']}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Limitations",
        "1. **Discrete-Event Simulation Abstraction:** The SimPy model captures 7-stage FIFO queueing dynamics for a single initiator–target path, abstracting hardware NVMe queue-pair arbitration, RDMA congestion control (PFC/ECN), and SSD garbage-collection tails.",
        "2. **Dataset Scale:** Experiments span `60` simulated runs (`4,800` windows total; `12` held-out test runs in Phase 1).",
        "3. **Bounded Detectable Intensity Regime:** Primary concurrent runs sample intensities in `[0.65, 1.0]` (`[0.75, 1.0]` for noisy neighbour) to stay above physical queue-buildup thresholds; sub-saturation degradation (`0.25x–0.50x`) is evaluated separately in Phase 2C.",
        "4. **Shared Combination Mix in Val/Test:** Validation and test splits cycle over the same multi-fault combination schedule; zero-shot combination generalization is explicitly isolated via the run-disjoint Leave-Combination-Out benchmark above.",
        "5. **CPU Fault Granularity Deviation:** `timed_cpu` uses `20 ms` slices at all intensities (`rest_ms = 0.0` at `1.0x`), differing from the `100 ms` full-strength blocks in our prior single-label study.",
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
        "├── plot_phase2_robustness.py           # Phase 2 robustness figure generator",
        "├── generate_readme.py                  # Auto-generates README.md directly from output/*.csv",
        "├── dashboard.py                        # Interactive Streamlit & Plotly observability console",
        "├── run_all.sh                          # End-to-end pipeline reproduction script",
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
        "source venv/bin/activate        # Windows: venv\\Scripts\\activate",
        "pip install -r requirements.txt",
        FENCE,
        "",
        "### 2. Reproduce Full Experimental Pipeline",
        FENCE + "bash",
        "bash run_all.sh",
        FENCE,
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