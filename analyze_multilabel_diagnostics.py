import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score, recall_score

os.makedirs("output", exist_ok=True)

PRED_FILE = "output/multilabel_test_predictions.csv"
MASK_FILE = "output/multilabel_signal_masking_matrix.csv"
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
    "noisy_neighbour": "NoisyNeigh",
    "ssd_saturation": "SSD",
}
TARGET_COLUMNS = [f"y_{f}" for f in FAULT_CLASSES]


def boot_macro_exact_err(run_ids, Y_true, Y_pred, n_boot=2000, seed=42):
    groups = [np.where(run_ids == r)[0] for r in np.unique(run_ids)]
    n_runs = len(groups)

    def _calc(yt, yp):
        tp = np.sum((yt == 1) & (yp == 1), axis=0)
        fp = np.sum((yt == 0) & (yp == 1), axis=0)
        fn = np.sum((yt == 1) & (yp == 0), axis=0)
        denom = 2 * tp + fp + fn
        macro = float(np.mean(np.where(denom > 0, (2.0 * tp) / denom, 0.0)))
        exact = float(np.mean(np.all(yt == yp, axis=1)))
        return macro, exact

    pt_m, pt_e = _calc(Y_true, Y_pred)
    rng = np.random.default_rng(seed)
    bm = np.empty(n_boot)
    be = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([groups[r] for r in rng.integers(0, n_runs, size=n_runs)])
        bm[b], be[b] = _calc(Y_true[idx], Y_pred[idx])

    m_lo, m_hi = np.percentile(bm, [2.5, 97.5])
    e_lo, e_hi = np.percentile(be, [2.5, 97.5])
    return (pt_m, max(0.0, pt_m - m_lo), max(0.0, m_hi - pt_m)), (pt_e, max(0.0, pt_e - e_lo), max(0.0, e_hi - pt_e))


def generate_plots(pred_df, mask_df, ep_df):
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
    order_short = [SHORT_NAMES[f] for f in FAULT_CLASSES]

    # Figure 1 (Headline): 5x5 Conditional Signal-Masking Heatmap
    mat = np.zeros((5, 5))
    annot = np.empty((5, 5), dtype=object)

    for i, t_name in enumerate(order_short):
        for j, p_name in enumerate(order_short):
            row = mask_df[
                (mask_df["target_fault"] == t_name) & (mask_df["partner_fault"] == p_name)
            ].iloc[0]
            val = row["recall_with_partner"]
            n_sup = row["n_with_partner"]
            mat[i, j] = val
            if i == j:
                annot[i, j] = f"{val:.2f}\n(Iso, n={n_sup})"
            else:
                delta = row["delta_recall"]
                annot[i, j] = f"{val:.2f}\n({delta:+.2f}, n={n_sup})"

    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.45, vmax=1.0)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Conditional Recall on Full-Coverage Windows")

    ax.set_xticks(np.arange(5))
    ax.set_yticks(np.arange(5))
    ax.set_xticklabels(order_short)
    ax.set_yticklabels(order_short)
    ax.set_xlabel("Active Partner Fault P (Diagonal = Isolated Baseline)", fontweight="bold")
    ax.set_ylabel("Target Fault X Being Detected", fontweight="bold")
    ax.set_title(
        "Asymmetric Upstream-to-Downstream Signal Masking\n"
        "Recall(Target X | Partner P Active) with Delta vs. Inactive (XGB Chain, t=0.50)",
        fontweight="bold",
    )

    for i in range(5):
        for j in range(5):
            color = "white" if mat[i, j] < 0.62 else "black"
            weight = "bold" if (i == j or mat[i, j] < 0.75) else "normal"
            ax.text(j, i, annot[i, j], ha="center", va="center", color=color, fontsize=8.5, fontweight=weight)

    plt.tight_layout()
    plt.savefig("output/multilabel_signal_masking_heatmap.png")
    plt.close()

    # Figure 2: Model & Rule Baseline Comparison with 95% Bootstrap CIs
    model_specs = [
        ("Stage-Threshold\nRule (Train-Fit)", "stage_threshold_rule", "default"),
        ("Latency-Only\nXGBoost (t=0.50)", "latency_xgb", "default"),
        ("Random Forest\n(t=0.50)", "rf_multilabel", "default"),
        ("XGB Binary\nRelevance (t=0.50)", "xgb_binary_relevance", "default"),
        ("XGB Classifier\nChain (t=0.50)", "xgb_classifier_chain", "default"),
    ]

    full_cov = (pred_df["is_pure_full_coverage"].values == 1)
    act_cnt = pred_df["active_fault_count"].values
    slices = [
        ("Overall Test (N=960)", np.ones(len(pred_df), dtype=bool)),
        ("Isolated Full-Cov (N=204)", full_cov & (act_cnt == 1)),
        ("Concurrent Full-Cov (N=204)", full_cov & (act_cnt >= 2)),
    ]

    Y_true = pred_df[TARGET_COLUMNS].values
    run_ids = pred_df["run_id"].values

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    x = np.arange(len(model_specs))
    width = 0.26

    for s_idx, (s_label, mask) in enumerate(slices):
        mf1_pts, mf1_lo, mf1_hi = [], [], []
        em_pts, em_lo, em_hi = [], [], []

        for _, m_key, mode in model_specs:
            p_cols = [f"{m_key}_pred_{mode}_{f}" for f in FAULT_CLASSES]
            Y_pred = pred_df[p_cols].values
            (pt_m, lo_m, hi_m), (pt_e, lo_e, hi_e) = boot_macro_exact_err(
                run_ids[mask], Y_true[mask], Y_pred[mask]
            )
            mf1_pts.append(pt_m); mf1_lo.append(lo_m); mf1_hi.append(hi_m)
            em_pts.append(pt_e); em_lo.append(lo_e); em_hi.append(hi_e)

        offset = (s_idx - 1) * width
        axes[0].bar(x + offset, mf1_pts, width, yerr=[mf1_lo, mf1_hi], capsize=3, label=s_label)
        axes[1].bar(x + offset, em_pts, width, yerr=[em_lo, em_hi], capsize=3, label=s_label)

    for ax, title, ylabel in [
        (axes[0], "Macro-F1 (with 95% Run-Clustered Bootstrap CIs)", "Macro-F1 Score"),
        (axes[1], "Exact-Match Subset Accuracy (with 95% Bootstrap CIs)", "Exact-Match Accuracy"),
    ]:
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in model_specs], fontsize=9)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("output/multilabel_model_comparison.png")
    plt.close()

    # Figure 3: Unconfounded Full-Coverage Per-Label Recall & F1
    iso_rec, con_rec, iso_f1, con_f1 = [], [], [], []
    for fname in FAULT_CLASSES:
        f_full = pred_df[f"is_full_coverage_{fname}"] == 1
        f_zero = pred_df[f"overlap_ms_{fname}"] == 0.0
        p_col = f"xgb_classifier_chain_pred_default_{fname}"

        iso_pos = pred_df[f_full & (pred_df["active_fault_count"] == 1)]
        con_pos = pred_df[f_full & (pred_df["active_fault_count"] >= 2)]
        iso_rec.append(iso_pos[p_col].mean())
        con_rec.append(con_pos[p_col].mean())

        iso_eval = pred_df[(f_full & (pred_df["active_fault_count"] == 1)) | (f_zero & (pred_df["active_fault_count"] == 0))]
        con_eval = pred_df[(f_full & (pred_df["active_fault_count"] >= 2)) | (f_zero & (pred_df["active_fault_count"] >= 1))]
        iso_f1.append(f1_score(iso_eval[f"y_{fname}"], iso_eval[p_col]))
        con_f1.append(f1_score(con_eval[f"y_{fname}"], con_eval[p_col]))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x_f = np.arange(5)
    w = 0.34

    for ax, v_iso, v_con, title, ylabel in [
        (axes[0], iso_rec, con_rec, "Unconfounded Recall: Full-Coverage (100 ms) Windows Only", "Recall"),
        (axes[1], iso_f1, con_f1, "Unconfounded F1: Full-Coverage (100 ms) Windows Only", "F1 Score"),
    ]:
        bi = ax.bar(x_f - w / 2, v_iso, w, label="Isolated (Full-Cov)", color="#2b5c8f")
        bc = ax.bar(x_f + w / 2, v_con, w, label="Concurrent (Full-Cov)", color="#d95f02")
        for bar in list(bi) + list(bc):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_f)
        ax.set_xticklabels(order_short)
        ax.set_ylim(0, 1.10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig("output/multilabel_regime_per_label.png")
    plt.close()

    # Figure 4: Corrected Diagnosis Latency Distribution
    cc_ep = ep_df[ep_df["model"] == "XGB Classifier Chain (t=0.50)"].dropna(subset=["diagnosis_latency_ms"])
    fig, ax = plt.subplots(figsize=(9.5, 4.6))

    iso_lat = [
        cc_ep[(cc_ep["fault"] == f) & (cc_ep["episode_regime"] == "isolated")]["diagnosis_latency_ms"].values
        for f in FAULT_CLASSES
    ]
    con_lat = [
        cc_ep[(cc_ep["fault"] == f) & (cc_ep["episode_regime"] == "concurrent")]["diagnosis_latency_ms"].values
        for f in FAULT_CLASSES
    ]

    pos_iso = np.arange(5) - 0.18
    pos_con = np.arange(5) + 0.18

    bp1 = ax.boxplot(iso_lat, positions=pos_iso, widths=0.3, patch_artist=True)
    bp2 = ax.boxplot(con_lat, positions=pos_con, widths=0.3, patch_artist=True)

    for patch in bp1["boxes"]:
        patch.set_facecolor("#2b5c8f"); patch.set_alpha(0.8)
    for patch in bp2["boxes"]:
        patch.set_facecolor("#d95f02"); patch.set_alpha(0.8)

    ax.axhline(100.0, color="gray", linestyle="--", linewidth=1, label="100 ms Window Boundary")
    ax.plot([], [], color="#2b5c8f", linewidth=6, label="Isolated Episodes")
    ax.plot([], [], color="#d95f02", linewidth=6, label="Concurrent Episodes")
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels(order_short)
    ax.set_ylabel("Corrected Diagnosis Latency (ms)")
    ax.set_title("Episode Diagnosis Latency (Valid Positive Window Rule: y_fault=1 & pred=1)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig("output/multilabel_diagnosis_latency.png")
    plt.close()


def main():
    pred_df = pd.read_csv(PRED_FILE)
    mask_df = pd.read_csv(MASK_FILE)
    ep_df = pd.read_csv(EP_FILE)

    generate_plots(pred_df, mask_df, ep_df)
    print("Updated Phase 1 diagnostic figures saved to output/:")
    print("  - output/multilabel_signal_masking_heatmap.png")
    print("  - output/multilabel_model_comparison.png")
    print("  - output/multilabel_regime_per_label.png")
    print("  - output/multilabel_diagnosis_latency.png")


if __name__ == "__main__":
    main()