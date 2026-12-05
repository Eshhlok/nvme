import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("output", exist_ok=True)


def _parse_ci_bounds(ci_series):
    lows, highs = [], []
    for val in ci_series.astype(str):
        nums = re.findall(r"[-+]?\d*\.\d+|\d+", val)
        if len(nums) >= 2:
            lows.append(float(nums[0]))
            highs.append(float(nums[1]))
        else:
            lows.append(np.nan)
            highs.append(np.nan)
    return np.array(lows, dtype=float), np.array(highs, dtype=float)


def _find_label_col(df, exclude_cols):
    for cand in ["scenario", "combination", "combo", "fault_combination", "fault_scenario", "fault"]:
        if cand in df.columns and cand not in exclude_cols:
            return cand
    for c in df.columns:
        if c not in exclude_cols and df[c].dtype == object and "ci" not in c.lower():
            return c
    raise KeyError(f"Could not find scenario/combination column in {list(df.columns)}")


def main():
    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 150})

    # Figure P2-1: Run-Disjoint Leave-Combination-Out Generalization
    lco_path = (
        "output/phase2_leave_combination_out.csv"
        if os.path.exists("output/phase2_leave_combination_out.csv")
        else "output/phase2_leave_combo_out.csv"
    )
    lco_df = pd.read_csv(lco_path)
    mf1_col = "micro_f1" if "micro_f1" in lco_df.columns else "zero_shot_micro_f1"
    em_col = "exact_match" if "exact_match" in lco_df.columns else "zero_shot_exact_match"

    combos = lco_df["held_out_combination"].unique().tolist()
    model_specs = [
        ("Stage-Threshold Rule", "#7f7f7f"),
        ("Random Forest", "#2ca02c"),
        ("XGB Binary Relevance", "#2b5c8f"),
        ("XGB Classifier Chain", "#d95f02"),
    ]
    present_models = [(m, c) for m, c in model_specs if (lco_df["model"] == m).any()]
    if not present_models:
        present_models = [(m, None) for m in lco_df["model"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), sharey=True)
    x = np.arange(len(combos))
    n_m = len(present_models)
    w = 0.80 / max(n_m, 1)

    for ax, metric_col, ylabel, title in [
        (axes[0], mf1_col, "Micro-F1 on Unseen Combination", "Run-Disjoint Leave-Combination-Out: Micro-F1"),
        (axes[1], em_col, "Exact-Match Subset Accuracy", "Run-Disjoint Leave-Combination-Out: Exact-Match"),
    ]:
        for idx, (m_name, color) in enumerate(present_models):
            vals = []
            for c in combos:
                sub = lco_df[(lco_df["held_out_combination"] == c) & (lco_df["model"] == m_name)]
                vals.append(float(sub[metric_col].iloc[0]) if len(sub) else 0.0)
            offset = (idx - (n_m - 1) / 2.0) * w
            bars = ax.bar(x + offset, vals, w * 0.92, label=m_name, color=color)
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.015,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace(" + ", "\n+ ").replace("+", "\n+ ") for c in combos], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.12)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig("output/phase2_leave_combo_out.png")
    plt.close()

    # Figure P2-2: Low-Intensity Sensitivity Curve (0.25x to 1.00x)
    int_df = pd.read_csv("output/phase2_intensity_sweep.csv")
    int_label_col = _find_label_col(int_df, {"intensity", "windows", "regime"})
    if "regime" not in int_df.columns:
        int_df["regime"] = np.where(
            int_df[int_label_col].astype(str).str.contains(r"\+"),
            "Concurrent Pair",
            "Isolated",
        )

    y_col = next(
        c for c in ["active_fault_recall", "mean_recall", "recall", "micro_f1", "exact_match"]
        if c in int_df.columns
    )
    ci_col = next(
        (c for c in ["recall_95ci", "ci95", "recall_ci95", "ci_95"] if c in int_df.columns),
        None,
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), sharey=True)
    for ax, regime, title in [
        (axes[0], "Isolated", "Isolated Single-Fault Intensity Sensitivity"),
        (axes[1], "Concurrent Pair", "Concurrent 2-Fault Intensity Sensitivity"),
    ]:
        sub = int_df[int_df["regime"] == regime]
        for scen, grp in sub.groupby(int_label_col):
            grp = grp.sort_values("intensity")
            line = ax.plot(grp["intensity"], grp[y_col], marker="o", linewidth=2, label=scen)[0]
            if ci_col is not None:
                lo, hi = _parse_ci_bounds(grp[ci_col])
                if np.isfinite(lo).any():
                    ax.fill_between(grp["intensity"], lo, hi, color=line.get_color(), alpha=0.14)

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Fault Intensity Multiplier")
        ax.set_xticks(sorted(int_df["intensity"].unique()))
        ax.set_ylim(0, 1.08)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.5)

    axes[0].set_ylabel("Active-Fault Recall (t=0.50)")
    plt.tight_layout()
    plt.savefig("output/phase2_intensity_sweep.png")
    plt.close()

    # Figure P2-3: timed_cpu Duty-Cycle Hold Granularity Sweep
    gran_df = pd.read_csv("output/phase2_cpu_granularity.csv")
    slice_col = next(
        c for c in ["cpu_hold_slice_ms", "slice_ms", "hold_ms", "hold_slice_ms"]
        if c in gran_df.columns
    )
    gran_label_col = _find_label_col(gran_df, {slice_col, "windows"})
    cpu_col = next(
        c for c in ["cpu_recall", "active_fault_recall", "recall"]
        if c in gran_df.columns
    )
    partner_col = next(
        (c for c in ["downstream_partner_recall", "partner_recall", "downstream_recall"] if c in gran_df.columns),
        None,
    )

    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for scen, grp in gran_df.groupby(gran_label_col):
        grp = grp.sort_values(slice_col)
        ax.plot(grp[slice_col], grp[cpu_col], marker="s", linewidth=2, label=f"{scen} — CPU Recall")
        if partner_col is not None:
            p_vals = pd.to_numeric(grp[partner_col], errors="coerce")
            if p_vals.notna().any():
                ax.plot(
                    grp[slice_col],
                    p_vals,
                    marker="^",
                    linestyle="--",
                    linewidth=1.8,
                    label=f"{scen} — Downstream Recall",
                )

    ax.set_xticks(sorted(gran_df[slice_col].unique()))
    ax.set_xlabel("timed_cpu Hold Slice Duration (ms) at 0.75x Intensity", fontweight="bold")
    ax.set_ylabel("Detection Recall (t=0.50)")
    ax.set_ylim(0, 1.08)
    ax.set_title("Effect of CPU Contention Preemption Granularity on Upstream & Downstream Recall", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig("output/phase2_cpu_granularity.png")
    plt.close()

    print("Phase 2 robustness figures saved to output/:")
    print("  - output/phase2_leave_combo_out.png")
    print("  - output/phase2_intensity_sweep.png")
    print("  - output/phase2_cpu_granularity.png")


if __name__ == "__main__":
    main()