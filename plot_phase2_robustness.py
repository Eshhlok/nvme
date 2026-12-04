import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("output", exist_ok=True)


def main():
    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 150})

    # Figure P2-1: Leave-Combination-Out Zero-Shot Generalization
    lco_df = pd.read_csv("output/phase2_leave_combo_out.csv")
    combos = lco_df["held_out_combination"].unique().tolist()
    br_vals = [
        lco_df[(lco_df["held_out_combination"] == c) & (lco_df["model"].str.contains("Binary"))]["zero_shot_micro_f1"].iloc[0]
        for c in combos
    ]
    cc_vals = [
        lco_df[(lco_df["held_out_combination"] == c) & (lco_df["model"].str.contains("Chain"))]["zero_shot_micro_f1"].iloc[0]
        for c in combos
    ]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(combos))
    w = 0.34
    b1 = ax.bar(x - w / 2, br_vals, w, label="XGB Binary Relevance (Zero-Shot)", color="#2b5c8f")
    b2 = ax.bar(x + w / 2, cc_vals, w, label="XGB Classifier Chain (Zero-Shot)", color="#d95f02")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("+", "\n+ ") for c in combos], fontsize=9)
    ax.set_ylabel("Zero-Shot Micro-F1 on Unseen Combination")
    ax.set_ylim(0, 1.12)
    ax.set_title("Leave-Combination-Out Generalization (Unseen Fault Combinations, t=0.50)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("output/phase2_leave_combo_out.png")
    plt.close()

    # Figure P2-2: Low-Intensity Sensitivity Curve (0.25x to 1.00x)
    int_df = pd.read_csv("output/phase2_intensity_sweep.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), sharey=True)

    for ax, regime, title in [
        (axes[0], "Isolated", "Isolated Single-Fault Intensity Sensitivity"),
        (axes[1], "Concurrent Pair", "Concurrent 2-Fault Intensity Sensitivity"),
    ]:
        sub = int_df[int_df["regime"] == regime]
        for scen, grp in sub.groupby("scenario"):
            grp = grp.sort_values("intensity")
            ax.plot(grp["intensity"], grp["active_fault_recall"], marker="o", linewidth=2, label=scen)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Fault Intensity Multiplier")
        ax.set_xticks([0.25, 0.50, 0.75, 1.00])
        ax.set_ylim(0, 1.08)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.5)

    axes[0].set_ylabel("Active-Fault Recall (t=0.50)")
    plt.tight_layout()
    plt.savefig("output/phase2_intensity_sweep.png")
    plt.close()

    # Figure P2-3: timed_cpu Duty-Cycle Hold Granularity Sweep
    gran_df = pd.read_csv("output/phase2_cpu_granularity.csv")
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for scen, grp in gran_df.groupby("scenario"):
        grp = grp.sort_values("cpu_hold_slice_ms")
        ax.plot(grp["cpu_hold_slice_ms"], grp["cpu_recall"], marker="s", linewidth=2, label=f"{scen} — CPU Recall")
        if grp["downstream_partner_recall"].notna().any():
            ax.plot(
                grp["cpu_hold_slice_ms"],
                grp["downstream_partner_recall"],
                marker="^",
                linestyle="--",
                linewidth=1.8,
                label=f"{scen} — Downstream Recall",
            )
    ax.set_xticks([2.0, 5.0, 10.0, 20.0])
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