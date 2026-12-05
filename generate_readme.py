import pandas as pd

FENCE = "`" * 3

eval_df = pd.read_csv("output/multilabel_eval_summary.csv")
diff_df = pd.read_csv("output/multilabel_paired_model_diffs.csv")
regime_df = pd.read_csv("output/multilabel_regime_breakdown.csv")
indep_df = pd.read_csv("output/multilabel_independence_baseline.csv")
mask_df = pd.read_csv("output/multilabel_masking_bh_controlled.csv")
lat_df = pd.read_csv("output/multilabel_diagnosis_latency.csv")
cv_df = pd.read_csv("output/phase2_cv_summary.csv")
lco_df = pd.read_csv("output/phase2_leave_combo_out.csv")

# 1. Primary Phase 1 Benchmark Table (t = 0.50 + rule baseline)
primary_eval = eval_df[~eval_df["model"].str.contains("val-tuned")].copy()
p1_lines = [
    "| Model | Macro-F1 (95% Run-Clustered CI) | Micro-F1 (95% CI) | Exact-Match (95% CI) | Hamming Loss |",
    "| :--- | :---: | :---: | :---: | :---: |",
]
for _, r in primary_eval.iterrows():
    p1_lines.append(
        f"| {r['model']} | `{r['macro_f1_95ci']}` | `{r['micro_f1_95ci']}` | `{r['exact_match_95ci']}` | `{r['hamming_loss']:.4f}` |"
    )

# 2. Paired Model Difference Table
diff_lines = [
    "| Model Pair Comparison | Δ Macro-F1 | 95% Run-Clustered CI | Statistically Distinct? |",
    "| :--- | :---: | :---: | :---: |",
]
for _, r in diff_df.iterrows():
    sig = "Yes (ML > Rule)" if r["significant"] else "No (Indistinguishable)"
    diff_lines.append(f"| {r['comparison']} | `{r['delta_macro_f1']:+.4f}` | `{r['ci95']}` | {sig} |")

# 3. Unconfounded Regime Breakdown (XGB Classifier Chain t = 0.50)
cc_regime = regime_df[regime_df["model"].str.contains("Classifier Chain")].copy()
reg_lines = [
    "| Full-Coverage Test Slice | Windows | Macro-F1 | Exact-Match | Window FPR (0-Fault) |",
    "| :--- | :---: | :---: | :---: | :---: |",
]
for _, r in cc_regime.iterrows():
    mf1_str = "—" if pd.isna(r["macro_f1"]) else f"`{r['macro_f1']:.4f}`"
    fpr_str = "—" if pd.isna(r.get("window_fpr", float("nan"))) else f"`{r['window_fpr']:.4f}`"
    reg_lines.append(
        f"| {r['slice']} | {int(r['windows'])} | {mf1_str} | `{r['exact_match']:.4f}` | {fpr_str} |"
    )

# 4. Independence Baseline Table
indep_lines = [
    "| Full-Coverage Regime | Windows | Observed Exact-Match | Independence Baseline | Excess Concurrency Drop |",
    "| :--- | :---: | :---: | :---: | :---: |",
]
for _, r in indep_df.iterrows():
    indep_lines.append(
        f"| {r['regime']} | {int(r['windows'])} | `{r['observed_exact_match']:.4f}` | `{r['independence_expected_exact_match']:.4f}` | `{r['excess_concurrency_drop']:+.4f}` |"
    )

# 5. Benjamini-Hochberg & Intensity-Controlled Signal Masking (Top 4 Pairs)
sig_mask = mask_df.sort_values("q_bh_unadjusted").head(4)
mask_lines = [
    "| Target Fault | Active Partner | Recall (With / Without) | Δ Recall (95% CI) | BH q (Unadj.) | BH q (Intensity-Ctrl.) |",
    "| :--- | :--- | :---: | :---: | :---: | :---: |",
]
for _, r in sig_mask.iterrows():
    mask_lines.append(
        f"| {r['target_fault']} | {r['partner_fault']} | `{r['recall_with']:.2f}` / `{r['recall_without']:.2f}` | `{r['delta_recall']:+.2f} {r['ci95_delta']}` | `{r['q_bh_unadjusted']:.3f}` | `{r['q_bh_intensity_ctrl']:.3f}` |"
    )

# 6. Episode Diagnosis Latency (All Episodes)
lat_all = lat_df[lat_df["episode_slice"] == "all_episodes"]
lat_lines = [
    "| Model | Episode Recall | 1st-Valid-Window Hit | Median Latency (ms) | IQR (ms) | P95 (ms) |",
    "| :--- | :---: | :---: | :---: | :---: | :---: |",
]
for _, r in lat_all.iterrows():
    lat_lines.append(
        f"| {r['model']} | `{r['episode_recall']:.4f}` | `{r['first_valid_win_hit']:.4f}` | `{r['median_latency_ms']:.1f}` | `{r['iqr_ms']}` | `{r['p95_latency_ms']:.1f}` |"
    )

# 7. 5-Fold Run-Grouped CV Across All 60 Runs
cv_lines = [
    "| Model | 5-Fold Macro-F1 (Mean ± SD) | Pooled Macro-F1 (95% CI) | Pooled Exact-Match (95% CI) | Hamming Loss |",
    "| :--- | :---: | :---: | :---: | :---: |",
]
for _, r in cv_df.iterrows():
    cv_lines.append(
        f"| {r['model']} | `{r['cv_macro_f1_mean_sd']}` | `{r['pooled_macro_f1_95ci']}` | `{r['pooled_exact_match_95ci']}` | `{r['pooled_hamming']:.4f}` |"
    )

# 8. Run-Disjoint Leave-Combination-Out (All 4 Combinations)
lco_cc = lco_df[lco_df["model"].str.contains("Classifier Chain")]
lco_lines = [
    "| Held-Out Combination | Test Windows | Zero-Shot Exact-Match | Zero-Shot Micro-F1 | Hamming Loss | Component Recalls |",
    "| :--- | :---: | :---: | :---: | :---: | :---: |",
]
for _, r in lco_cc.iterrows():
    lco_lines.append(
        f"| `{r['held_out_combination']}` | {int(r['test_windows'])} | `{r['zero_shot_exact_match']:.4f}` | `{r['zero_shot_micro_f1']:.4f}` | `{r['zero_shot_hamming']:.4f}` | `{r['component_recalls']}` |"
    )

sections = [
    "# Multi-Label Telemetry Fingerprinting for Concurrent Resource Interference in Disaggregated NVMe-oF Storage",
    "",
    "Discrete-event simulation, multi-label machine learning localization, causal masking diagnostics, and interactive observability console for diagnosing **concurrent resource interference** across a 7-stage disaggregated NVMe-over-Fabrics (NVMe-oF) storage pipeline.",
    "",
    "## Key Findings & Benchmark Results (Primary Untuned Threshold `t = 0.50`)",
    "",
    "### 1. Held-Out Test Set Performance (Runs 49–60, `N = 960` Windows)",
    *p1_lines,
    "",
    "#### Paired Run-Clustered Bootstrap Macro-F1 Differences",
    *diff_lines,
    "",
    "The three learned tree ensembles are **statistically indistinguishable** from one another (all pairwise 95% CIs span zero). The substantive finding is that supervised multi-label ML outperforms the train-fitted per-stage queue threshold rule by **~0.03 Macro-F1**, driven primarily by downstream **SSD** and **Network** where upstream cascade bursts trigger false alarms in single-stage thresholds, whereas **CPU**, **PCIe**, and **Noisy Neighbour** are already near ceiling under the rule.",
    "",
    "---",
    "",
    "### 2. Unconfounded Concurrency Scaling & Independence Baseline (Full-Coverage `100 ms` Windows)",
    *reg_lines,
    "",
    *indep_lines,
    "",
    "---",
    "",
    "### 3. Upstream-to-Downstream Signal Masking (20 Ordered Pairs, Benjamini–Hochberg FDR)",
    *mask_lines,
    "",
    "After restricting to full-coverage windows and applying Benjamini–Hochberg FDR correction across all 20 ordered pairs, **only SSD masked by PCIe** remains statistically significant; **Network | CPU** (CI includes zero) and **Network | PCIe** do not survive multiple-testing correction.",
    "",
    "---",
    "",
    "### 4. Episode Diagnosis Latency (Valid Positive Window Rule: `y_fault == 1` & `pred == 1`)",
    *lat_lines,
    "",
    "---",
    "",
    "### 5. All-Dataset 5-Fold Run-Grouped Cross-Validation (Runs 1–60, `N = 4,800` Windows)",
    *cv_lines,
    "",
    "---",
    "",
    "### 6. Run-Disjoint Leave-Combination-Out Zero-Shot Generalization (`XGB Classifier Chain, t = 0.50`)",
    *lco_lines,
    "",
    "---",
    "",
    "## Repository Structure",
    "",
    f"{FENCE}text",
    "├── common.py                           # Shared fault taxonomy, XGB/RF hyperparameters & JSON threshold rule",
    "├── pipeline.py                         # 7-stage SimPy NVMe-oF storage pipeline model",
    "├── workload.py                         # Stochastic NVMe-oF I/O arrival generator",
    "├── telemetry.py                        # 1 ms queue depth & end-to-end latency collector",
    "├── random_faults.py                    # Parameterized interference injectors (0.65x–1.0x intensity)",
    "├── generate_multilabel_dataset.py      # 60-run concurrent fault scheduler (writes raw 1 ms logs)",
    "├── extract_multilabel_features.py      # 100 ms windowing, coverage tracking & 63-feature extractor",
    "├── train_multilabel.py                 # Run-split model training & JSON threshold calibration",
    "├── evaluate_multilabel.py              # Bootstrap CIs, BH-corrected masking, independence & error breakdown",
    "├── analyze_multilabel_diagnostics.py   # Phase 1 publication figure generator",
    "├── generate_bonus_charts.py            # Run #60 timeline, feature importance & intensity comparison",
    "├── run_phase2_robustness.py            # 5-fold CV, run-disjoint LCO, intensity & CPU slice sweeps",
    "├── plot_phase2_robustness.py            # Phase 2 robustness figure generator",
    "├── generate_readme.py                  # Auto-generates README benchmark tables directly from output/*.csv",
    "├── dashboard.py                        # Interactive Streamlit & Plotly observability console",
    "├── run_all.sh                          # End-to-end reproduction script",
    "├── requirements.txt                    # Pinned Python dependencies",
    "├── legacy/                             # Archived single-label baseline & Granger/GNN scripts",
    "└── output/                             # Saved summary metrics (.csv), JSON thresholds & figures (.png)",
    f"{FENCE}",
    "",
    "## Quickstart",
    "",
    f"{FENCE}bash",
    "python -m venv venv",
    "source venv/bin/activate        # Windows: venv\\Scripts\\activate",
    "pip install -r requirements.txt",
    "bash run_all.sh",
    "streamlit run dashboard.py",
    f"{FENCE}",
]

with open("README.md", "w", encoding="utf-8") as f:
    f.write("\n".join(sections) + "\n")

print("README.md generated cleanly from output/*.csv.")