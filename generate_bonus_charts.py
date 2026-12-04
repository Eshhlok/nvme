import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, hamming_loss

os.makedirs("output", exist_ok=True)


class PerStageThresholdRule:
    """Stub required for unpickling stage_threshold_rule from multilabel_models.joblib."""
    pass


FAULT_CLASSES = [
    "cpu_contention",
    "pcie_contention",
    "network_congestion",
    "noisy_neighbour",
    "ssd_saturation",
]
SHORT_NAMES = {
    "cpu_contention": "CPU Contention",
    "pcie_contention": "PCIe Contention",
    "network_congestion": "Network Congestion",
    "noisy_neighbour": "Noisy Neighbour",
    "ssd_saturation": "SSD Saturation",
}
COLORS = {
    "cpu_contention": "#1f77b4",
    "pcie_contention": "#ff7f0e",
    "network_congestion": "#2ca02c",
    "noisy_neighbour": "#d62728",
    "ssd_saturation": "#9467bd",
}


def plot_concurrent_timeline(queues_df, gt_df, pred_df, run_id=60):
    q_run = queues_df[queues_df["run_id"] == run_id].sort_values("time")
    gt_run = gt_df[gt_df["run_id"] == run_id]
    p_run = pred_df[pred_df["run_id"] == run_id].sort_values("window_start")

    fig, axes = plt.subplots(
        3, 1, figsize=(13, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.1, 1.35]}
    )
    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 150})

    # Panel 1: Host / Upstream Queues
    axes[0].plot(q_run["time"], q_run["host_cpu_q"], label="Host CPU Q", color="#1f77b4", linewidth=1.1)
    axes[0].plot(q_run["time"], q_run["host_pcie_q"], label="Host PCIe Q", color="#ff7f0e", linewidth=1.1)
    axes[0].plot(q_run["time"], q_run["host_nic_q"], label="Host NIC Q", color="#7f7f7f", linewidth=0.9, alpha=0.8)
    axes[0].set_ylabel("Queue Depth")
    axes[0].set_title(
        f"Real-Time Concurrent Fault Detection Walkthrough (Test Run #{run_id}, XGB Chain t=0.50)",
        fontweight="bold",
    )
    axes[0].legend(loc="upper right", ncol=3, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Fabric & Target Queues
    axes[1].plot(q_run["time"], q_run["network_q"], label="Network Q", color="#2ca02c", linewidth=1.1)
    axes[1].plot(q_run["time"], q_run["target_nic_q"], label="Target NIC Q", color="#d62728", linewidth=1.1)
    axes[1].plot(q_run["time"], q_run["target_pcie_q"], label="Target PCIe Q", color="#e377c2", linewidth=1.0)
    axes[1].plot(q_run["time"], q_run["ssd_q"], label="SSD Q", color="#9467bd", linewidth=1.1)
    axes[1].set_ylabel("Queue Depth")
    axes[1].legend(loc="upper right", ncol=4, fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Ground Truth Intervals vs. AI Predictions (100 ms windows)
    ax3 = axes[2]
    midpoints = 0.5 * (p_run["window_start"].values + p_run["window_end"].values)

    for idx, fname in enumerate(FAULT_CLASSES):
        sub_gt = gt_run[gt_run["fault"] == fname]
        for _, ep in sub_gt.iterrows():
            ax3.axvspan(
                ep["start_time"],
                ep["end_time"],
                ymin=(4 - idx + 0.12) / 5.0,
                ymax=(4 - idx + 0.88) / 5.0,
                color=COLORS[fname],
                alpha=0.25,
            )
        pred_col = f"xgb_classifier_chain_pred_default_{fname}"
        active_mid = midpoints[p_run[pred_col].values == 1]
        ax3.scatter(
            active_mid,
            np.full(len(active_mid), idx),
            color=COLORS[fname],
            marker="s",
            s=28,
            label=f"{SHORT_NAMES[fname]} (AI Det.)",
        )

    ax3.set_yticks(range(len(FAULT_CLASSES)))
    ax3.set_yticklabels([SHORT_NAMES[f] for f in FAULT_CLASSES])
    ax3.invert_yaxis()
    ax3.set_xlabel("Simulation Time (ms)", fontweight="bold")
    ax3.set_ylabel("Active Faults")
    ax3.set_xlim(0, 8000)
    ax3.grid(axis="x", linestyle="--", alpha=0.35)
    ax3.text(
        0.01,
        0.04,
        "Shaded bands = Ground-truth fault episodes  |  Squares = AI detections (100 ms windows, t=0.50)",
        transform=ax3.transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="#cccccc"),
    )

    plt.tight_layout()
    plt.savefig("output/bonus_concurrent_timeline.png", dpi=150)
    plt.close()


def plot_feature_importance(bundle_path="output/multilabel_models.joblib", top_k=12):
    artifacts = joblib.load(bundle_path)
    cc_bundle = artifacts["xgb_classifier_chain"]
    cc_model = cc_bundle["model"]
    feature_cols = cc_bundle["feature_columns"]
    n_feats = len(feature_cols)

    importances = np.zeros(n_feats)
    for est in cc_model.estimators_:
        importances += est.feature_importances_[:n_feats]
    importances /= len(cc_model.estimators_)

    top_idx = np.argsort(importances)[-top_k:]
    top_names = [feature_cols[i] for i in top_idx]
    top_vals = importances[top_idx]

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    bars = ax.barh(range(top_k), top_vals, color="#2b5c8f", height=0.68)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(top_names, fontsize=9)
    ax.set_xlabel("Mean Gain Importance Across Classifier Chain Estimators", fontweight="bold")
    ax.set_title(f"Top {top_k} Telemetry Features Driving Concurrent Fault Localization", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_xlim(0, max(top_vals) * 1.16)

    for bar in bars:
        w = bar.get_width()
        ax.text(w + max(top_vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("output/bonus_feature_importance.png", dpi=150)
    plt.close()


def plot_intensity_comparison(pred_df):
    target_cols = [f"y_{f}" for f in FAULT_CLASSES]
    pred_cols = [f"xgb_classifier_chain_pred_default_{f}" for f in FAULT_CLASSES]

    full_cov = pred_df["is_pure_full_coverage"] == 1
    full_int = pred_df["is_full_intensity_window"] == 1
    active = pred_df["active_fault_count"] >= 1

    slices = [
        (f"Full Strength (1.0x, N={(full_cov & full_int & active).sum()})", full_cov & full_int & active),
        (f"Variable Strength (0.65-0.99x, N={(full_cov & (~full_int) & active).sum()})", full_cov & (~full_int) & active),
    ]

    metrics = ["Macro-F1", "Bit Accuracy\n(1 - Hamming)", "Exact-Match\nAccuracy"]
    vals = []
    for _, mask in slices:
        yt = pred_df.loc[mask, target_cols].values
        yp = pred_df.loc[mask, pred_cols].values
        vals.append([
            f1_score(yt, yp, average="macro", zero_division=0),
            1.0 - hamming_loss(yt, yp),
            accuracy_score(yt, yp),
        ])

    x = np.arange(len(metrics))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    b1 = ax.bar(x - w / 2, vals[0], w, label=slices[0][0], color="#1f77b4")
    b2 = ax.bar(x + w / 2, vals[1], w, label=slices[1][0], color="#ff7f0e")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight="bold")
    ax.set_ylabel("Score (Full-Coverage Active Windows)")
    ax.set_ylim(0, 1.12)
    ax.set_title("Model Robustness: Full (1.0x) vs. Fluctuating (0.65-0.99x) Fault Strength", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig("output/bonus_intensity_comparison.png", dpi=150)
    plt.close()


def main():
    queues_df = pd.read_csv("output/multilabel_fault_queues.csv")
    gt_df = pd.read_csv("output/multilabel_fault_ground_truth.csv")
    pred_df = pd.read_csv("output/multilabel_test_predictions.csv")

    plot_concurrent_timeline(queues_df, gt_df, pred_df, run_id=60)
    plot_feature_importance("output/multilabel_models.joblib", top_k=12)
    plot_intensity_comparison(pred_df)

    print("Synced bonus charts saved to output/:")
    print("  - output/bonus_concurrent_timeline.png")
    print("  - output/bonus_feature_importance.png")
    print("  - output/bonus_intensity_comparison.png")


if __name__ == "__main__":
    main()