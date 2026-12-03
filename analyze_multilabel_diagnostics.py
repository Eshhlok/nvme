import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)

os.makedirs("output", exist_ok=True)

PRED_FILE = "output/multilabel_test_predictions.csv"
GT_FILE = "output/multilabel_fault_ground_truth.csv"
EP_FILE = "output/multilabel_episode_detections.csv"

FAULT_CLASSES = [
    "cpu_contention",
    "pcie_contention",
    "network_congestion",
    "noisy_neighbour",
    "ssd_saturation",
]

SHORT_NAMES = {
    "cpu_contention": "CPU",
    "pcie_contention": "PCIe",
    "network_congestion": "Network",
    "noisy_neighbour": "Noisy Neigh.",
    "ssd_saturation": "SSD",
}

TARGET_COLUMNS = [f"y_{f}" for f in FAULT_CLASSES]


def get_pred_matrix(df, model_name, mode="tuned"):
    cols = [f"{model_name}_pred_{mode}_{f}" for f in FAULT_CLASSES]
    return df[cols].values


def analyze_pairwise_combinations(pred_df, model_name="xgb_classifier_chain", mode="tuned"):
    """
    Evaluates exact-match accuracy, sample F1, and per-fault recall
    across each of the 10 two-fault concurrent pairs on the test set.
    """
    pairs_df = pred_df[pred_df["active_fault_count"] == 2].copy()
    Y_true = pairs_df[TARGET_COLUMNS].values
    Y_pred = get_pred_matrix(pairs_df, model_name, mode)

    rows = []
    for combo in sorted(pairs_df["combo_label"].unique()):
        mask = (pairs_df["combo_label"] == combo).values
        yt = Y_true[mask]
        yp = Y_pred[mask]

        f1_a, f1_b = combo.split("+")
        idx_a = FAULT_CLASSES.index(f1_a)
        idx_b = FAULT_CLASSES.index(f1_b)

        rec_a = recall_score(yt[:, idx_a], yp[:, idx_a], zero_division=0)
        rec_b = recall_score(yt[:, idx_b], yp[:, idx_b], zero_division=0)

        rows.append({
            "pair": f"{SHORT_NAMES[f1_a]} + {SHORT_NAMES[f1_b]}",
            "combo_label": combo,
            "windows": int(mask.sum()),
            "exact_match": round(accuracy_score(yt, yp), 4),
            "micro_f1": round(f1_score(yt, yp, average="micro", zero_division=0), 4),
            "hamming_loss": round(hamming_loss(yt, yp), 4),
            "fault_A": SHORT_NAMES[f1_a],
            "recall_A": round(rec_a, 4),
            "fault_B": SHORT_NAMES[f1_b],
            "recall_B": round(rec_b, 4),
        })

    out_df = pd.DataFrame(rows).sort_values("exact_match", ascending=True)
    out_df.to_csv("output/multilabel_pairwise_breakdown.csv", index=False)
    return out_df


def analyze_intensity_sensitivity(pred_df, gt_df, model_name="xgb_classifier_chain", mode="tuned"):
    """
    Compares test runs with full 1.0 intensity against runs with variable < 1.0 intensity.
    """
    test_gt = gt_df[gt_df["run_id"].isin(pred_df["run_id"].unique())]
    run_mean_int = test_gt.groupby("run_id")["intensity"].mean()
    full_runs = set(run_mean_int[run_mean_int >= 0.999].index)

    results = []
    for label, mask in [
        ("Full Intensity (1.0x runs)", pred_df["run_id"].isin(full_runs)),
        ("Variable Intensity (0.65-1.0x runs)", ~pred_df["run_id"].isin(full_runs)),
    ]:
        sub = pred_df[mask]
        yt = sub[TARGET_COLUMNS].values
        yp = get_pred_matrix(sub, model_name, mode)
        results.append({
            "intensity_group": label,
            "runs": int(sub["run_id"].nunique()),
            "windows": len(sub),
            "macro_f1": round(f1_score(yt, yp, average="macro", zero_division=0), 4),
            "micro_f1": round(f1_score(yt, yp, average="micro", zero_division=0), 4),
            "hamming_loss": round(hamming_loss(yt, yp), 4),
            "exact_match": round(accuracy_score(yt, yp), 4),
        })

    int_df = pd.DataFrame(results)
    int_df.to_csv("output/multilabel_intensity_breakdown.csv", index=False)
    return int_df


def generate_plots(pred_df, ep_df, pairwise_df):
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    # --------------------------------------------------
    # Figure 1: Model & Regime Comparison (Macro-F1 & Exact Match)
    # --------------------------------------------------
    model_specs = [
        ("Latency-Only\nXGBoost", "latency_xgb", "tuned"),
        ("Random Forest\n(Multi-Output)", "rf_multilabel", "tuned"),
        ("XGBoost\nBinary Relevance", "xgb_binary_relevance", "tuned"),
        ("XGBoost\nClassifier Chain", "xgb_classifier_chain", "tuned"),
    ]

    regimes = [
        ("Overall (N=960)", np.ones(len(pred_df), dtype=bool)),
        ("Isolated 1-Fault (N=324)", (pred_df["active_fault_count"] == 1).values),
        ("Concurrent >=2 (N=277)", (pred_df["active_fault_count"] >= 2).values),
    ]

    Y_true = pred_df[TARGET_COLUMNS].values
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    x = np.arange(len(model_specs))
    width = 0.25

    for r_idx, (reg_label, mask) in enumerate(regimes):
        macro_scores = []
        exact_scores = []
        for _, m_key, mode in model_specs:
            yp = get_pred_matrix(pred_df, m_key, mode)
            macro_scores.append(f1_score(Y_true[mask], yp[mask], average="macro", zero_division=0))
            exact_scores.append(accuracy_score(Y_true[mask], yp[mask]))

        offset = (r_idx - 1) * width
        b1 = axes[0].bar(x + offset, macro_scores, width, label=reg_label)
        b2 = axes[1].bar(x + offset, exact_scores, width, label=reg_label)

        for bar in b1:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        for bar in b2:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    for ax, title, ylabel in [
        (axes[0], "Macro-F1 Across Interference Regimes", "Macro-F1 Score"),
        (axes[1], "Exact-Match Subset Accuracy Across Regimes", "Exact-Match Accuracy"),
    ]:
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in model_specs])
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("output/multilabel_model_comparison.png")
    plt.close()

    # --------------------------------------------------
    # Figure 2: Per-Label F1 & Recall (Isolated vs. Concurrent)
    # --------------------------------------------------
    yp_cc = get_pred_matrix(pred_df, "xgb_classifier_chain", "tuned")
    iso_mask = (pred_df["active_fault_count"] == 1).values
    con_mask = (pred_df["active_fault_count"] >= 2).values

    iso_f1 = [f1_score(Y_true[iso_mask, j], yp_cc[iso_mask, j]) for j in range(5)]
    con_f1 = [f1_score(Y_true[con_mask, j], yp_cc[con_mask, j]) for j in range(5)]
    iso_rec = [recall_score(Y_true[iso_mask, j], yp_cc[iso_mask, j]) for j in range(5)]
    con_rec = [recall_score(Y_true[con_mask, j], yp_cc[con_mask, j]) for j in range(5)]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    x_f = np.arange(len(FAULT_CLASSES))
    w = 0.34

    for ax, vals_iso, vals_con, title, ylabel in [
        (axes[0], iso_f1, con_f1, "Per-Fault F1: Isolated vs. Concurrent (XGB Classifier Chain)", "F1 Score"),
        (axes[1], iso_rec, con_rec, "Per-Fault Recall: Upstream Masking Effect on Downstream Stages", "Recall"),
    ]:
        b_i = ax.bar(x_f - w / 2, vals_iso, w, label="Isolated (1 Fault)", color="#2b5c8f")
        b_c = ax.bar(x_f + w / 2, vals_con, w, label="Concurrent (>=2 Faults)", color="#d95f02")
        for bar in list(b_i) + list(b_c):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_f)
        ax.set_xticklabels([SHORT_NAMES[f] for f in FAULT_CLASSES])
        ax.set_ylim(0, 1.10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig("output/multilabel_regime_per_label.png")
    plt.close()

    # --------------------------------------------------
    # Figure 3: Pairwise Concurrent Exact-Match Breakdown
    # --------------------------------------------------
    pw_sorted = pairwise_df.sort_values("exact_match", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bars = ax.barh(pw_sorted["pair"], pw_sorted["exact_match"], color="#386cb0", height=0.6)
    for bar, (_, r) in zip(bars, pw_sorted.iterrows()):
        w_val = bar.get_width()
        ax.text(
            w_val + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{w_val:.2f} (Rec: {r['recall_A']:.2f}/{r['recall_B']:.2f})",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, 1.25)
    ax.set_xlabel("Exact-Match Subset Accuracy (with Individual Fault Recalls)")
    ax.set_title("Pairwise Concurrent Fault Localization (XGBoost Classifier Chain)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("output/multilabel_pairwise_breakdown.png")
    plt.close()

    # --------------------------------------------------
    # Figure 4: Diagnosis Latency Distribution (Isolated vs. Concurrent)
    # --------------------------------------------------
    cc_ep = ep_df[ep_df["model"] == "xgb_classifier_chain (tuned)"].dropna(subset=["diagnosis_latency_ms"])
    fig, ax = plt.subplots(figsize=(9.5, 4.5))

    iso_lat = [
        cc_ep[(cc_ep["fault"] == f) & (cc_ep["episode_regime"] == "isolated")]["diagnosis_latency_ms"].values
        for f in FAULT_CLASSES
    ]
    con_lat = [
        cc_ep[(cc_ep["fault"] == f) & (cc_ep["episode_regime"] == "concurrent")]["diagnosis_latency_ms"].values
        for f in FAULT_CLASSES
    ]

    pos_iso = np.arange(len(FAULT_CLASSES)) - 0.18
    pos_con = np.arange(len(FAULT_CLASSES)) + 0.18

    bp1 = ax.boxplot(iso_lat, positions=pos_iso, widths=0.3, patch_artist=True)
    bp2 = ax.boxplot(con_lat, positions=pos_con, widths=0.3, patch_artist=True)

    for patch in bp1["boxes"]:
        patch.set_facecolor("#2b5c8f")
        patch.set_alpha(0.8)
    for patch in bp2["boxes"]:
        patch.set_facecolor("#d95f02")
        patch.set_alpha(0.8)

    ax.axhline(100.0, color="gray", linestyle="--", linewidth=1, label="100 ms Window Boundary")
    ax.plot([], [], color="#2b5c8f", linewidth=6, label="Isolated Episodes")
    ax.plot([], [], color="#d95f02", linewidth=6, label="Concurrent Episodes")
    ax.set_xticks(np.arange(len(FAULT_CLASSES)))
    ax.set_xticklabels([SHORT_NAMES[f] for f in FAULT_CLASSES])
    ax.set_ylabel("Diagnosis Latency (ms)")
    ax.set_title("Episode Diagnosis Latency by Interference Source & Regime", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig("output/multilabel_diagnosis_latency.png")
    plt.close()


def main():
    pred_df = pd.read_csv(PRED_FILE)
    gt_df = pd.read_csv(GT_FILE)
    ep_df = pd.read_csv(EP_FILE)

    pairwise_df = analyze_pairwise_combinations(pred_df)
    intensity_df = analyze_intensity_sensitivity(pred_df, gt_df)
    generate_plots(pred_df, ep_df, pairwise_df)

    print("=" * 75)
    print("1. PAIRWISE CONCURRENT FAULT BREAKDOWN (XGB CLASSIFIER CHAIN - TUNED)")
    print("=" * 75)
    print(pairwise_df.drop(columns=["combo_label"]).to_string(index=False))

    print("\n" + "=" * 75)
    print("2. FULL (1.0x) VS. VARIABLE (0.65-1.0x) INTENSITY SENSITIVITY")
    print("=" * 75)
    print(intensity_df.to_string(index=False))

    print("\nSaved diagnostic tables and figures to output/:")
    print("  - output/multilabel_pairwise_breakdown.csv")
    print("  - output/multilabel_intensity_breakdown.csv")
    print("  - output/multilabel_model_comparison.png")
    print("  - output/multilabel_regime_per_label.png")
    print("  - output/multilabel_pairwise_breakdown.png")
    print("  - output/multilabel_diagnosis_latency.png")


if __name__ == "__main__":
    main()