import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, f1_score, hamming_loss

from common import FAULT_CLASSES, TARGET_COLUMNS

os.makedirs("output", exist_ok=True)

QUEUES_FILE = "output/multilabel_fault_queues.csv"
GT_FILE = "output/multilabel_fault_ground_truth.csv"
PRED_FILE = "output/multilabel_test_predictions.csv"
MODELS_FILE = "output/multilabel_models.joblib"

FAULT_LABELS = {
    "cpu_contention": "CPU Contention",
    "pcie_contention": "PCIe Contention",
    "network_congestion": "Network Congestion",
    "noisy_neighbour": "Noisy Neighbour",
    "ssd_saturation": "SSD Saturation",
}

FAULT_COLORS = {
    "cpu_contention": "#1f77b4",
    "pcie_contention": "#ff7f0e",
    "network_congestion": "#2ca02c",
    "noisy_neighbour": "#d62728",
    "ssd_saturation": "#9467bd",
}


def plot_concurrent_timeline(queues_df, gt_df, pred_df):
    test_runs = sorted(pred_df["run_id"].unique())
    best_run = max(
        test_runs,
        key=lambda r: (pred_df[pred_df["run_id"] == r]["active_fault_count"] >= 2).sum(),
    )

    q_run = queues_df[queues_df["run_id"] == best_run].sort_values("time")
    gt_run = gt_df[gt_df["run_id"] == best_run].sort_values("start_time")
    p_run = pred_df[pred_df["run_id"] == best_run].sort_values("window_start")

    fig, axes = plt.subplots(
        3, 1, figsize=(13, 8.2), sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1.1, 1.35]}
    )

    axes[0].plot(q_run["time"], q_run["host_cpu_q"], label="Host CPU Q", color="#1f77b4", linewidth=0.9)
    axes[0].plot(q_run["time"], q_run["host_pcie_q"], label="Host PCIe Q", color="#ff7f0e", linewidth=0.9, alpha=0.85)
    axes[0].plot(q_run["time"], q_run["host_nic_q"], label="Host NIC Q", color="#7f7f7f", linewidth=0.8, alpha=0.7)
    axes[0].set_ylabel("Queue Depth")
    axes[0].set_title(
        f"Real-Time Concurrent Fault Detection Timeline (Untouched Test Run #{best_run})",
        fontweight="bold",
        fontsize=12,
    )
    axes[0].legend(loc="upper right", ncol=3, fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].plot(q_run["time"], q_run["network_q"], label="Network Q", color="#2ca02c", linewidth=0.9)
    axes[1].plot(q_run["time"], q_run["target_nic_q"], label="Target NIC Q", color="#d62728", linewidth=0.85, alpha=0.85)
    axes[1].plot(q_run["time"], q_run["target_pcie_q"], label="Target PCIe Q", color="#8c564b", linewidth=0.85, alpha=0.8)
    axes[1].plot(q_run["time"], q_run["ssd_q"], label="SSD Q", color="#9467bd", linewidth=0.9)
    axes[1].set_ylabel("Queue Depth")
    axes[1].legend(loc="upper right", ncol=4, fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    y_positions = np.arange(len(FAULT_CLASSES))
    for idx, fname in enumerate(FAULT_CLASSES):
        color = FAULT_COLORS[fname]
        ep_sub = gt_run[gt_run["fault"] == fname]
        for _, ep in ep_sub.iterrows():
            axes[2].barh(
                y=idx,
                width=ep["end_time"] - ep["start_time"],
                left=ep["start_time"],
                height=0.52,
                color=color,
                alpha=0.28,
                edgecolor=color,
                linewidth=1.0,
            )

        pred_col = f"xgb_classifier_chain_pred_default_{fname}"
        det_win = p_run[p_run[pred_col] == 1]
        if not det_win.empty:
            midpoints = 0.5 * (det_win["window_start"].values + det_win["window_end"].values)
            axes[2].scatter(
                midpoints,
                np.full(len(midpoints), idx),
                color=color,
                s=26,
                zorder=4,
                marker="s",
            )

    axes[2].barh([], [], color="gray", alpha=0.28, edgecolor="gray", label="Ground-Truth Fault Episode")
    axes[2].scatter([], [], color="black", s=26, marker="s", label="AI Detection (100 ms Window)")
    axes[2].set_yticks(y_positions)
    axes[2].set_yticklabels([FAULT_LABELS[f] for f in FAULT_CLASSES])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Simulation Time (ms)")
    axes[2].set_xlim(0, 8000)
    axes[2].legend(loc="lower right", ncol=2, fontsize=8.5)
    axes[2].grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig("output/bonus_concurrent_timeline.png", dpi=150)
    plt.close()
    print(f"Saved output/bonus_concurrent_timeline.png (plotted Test Run #{best_run})", flush=True)


def plot_feature_importance(artifacts):
    cc_bundle = artifacts["xgb_classifier_chain"]
    clf = cc_bundle["model"]
    feature_cols = cc_bundle["feature_columns"]
    n_features = len(feature_cols)

    importances = np.mean(
        [est.feature_importances_[:n_features] for est in clf.estimators_],
        axis=0,
    )

    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances,
    }).sort_values("importance", ascending=False)

    imp_df.to_csv("output/multilabel_feature_importance.csv", index=False)
    top_df = imp_df.head(12).iloc[::-1]

    stage_palette = {
        "host_cpu_q": "#1f77b4",
        "host_pcie_q": "#ff7f0e",
        "host_nic_q": "#7f7f7f",
        "network_q": "#2ca02c",
        "target_nic_q": "#d62728",
        "target_pcie_q": "#8c564b",
        "ssd_q": "#9467bd",
    }
    colors = []
    for feat in top_df["feature"]:
        matched = "#386cb0"
        for prefix, col in stage_palette.items():
            if feat.startswith(prefix):
                matched = col
                break
        colors.append(matched)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.barh(top_df["feature"], top_df["importance"], color=colors, height=0.65)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.5)

    ax.set_xlim(0, top_df["importance"].max() * 1.16)
    ax.set_xlabel("Mean Gain Importance Across All 5 Chain Classifiers")
    ax.set_title("Top 12 Telemetry Features Driving Multi-Label Fault Localization", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("output/bonus_feature_importance.png", dpi=150)
    plt.close()
    print("Saved output/bonus_feature_importance.png", flush=True)


def plot_intensity_comparison(pred_df, gt_df):
    test_gt = gt_df[gt_df["run_id"].isin(pred_df["run_id"].unique())]
    run_min_int = test_gt.groupby("run_id")["intensity"].min()
    full_runs = set(run_min_int[run_min_int >= 0.999].index)

    pred_cols = [f"xgb_classifier_chain_pred_default_{f}" for f in FAULT_CLASSES]
    rows = []
    for label, mask in [
        ("Full Strength 1.0x", pred_df["run_id"].isin(full_runs)),
        ("Variable Strength 0.65-1.0x", ~pred_df["run_id"].isin(full_runs)),
    ]:
        sub = pred_df[mask]
        yt = sub[TARGET_COLUMNS].values
        yp = sub[pred_cols].values
        rows.append({
            "label": label,
            "windows": len(sub),
            "macro_f1": f1_score(yt, yp, average="macro", zero_division=0),
            "micro_f1": f1_score(yt, yp, average="micro", zero_division=0),
            "bit_acc": 1.0 - hamming_loss(yt, yp),
            "exact_match": accuracy_score(yt, yp),
        })

    full_row, var_row = rows[0], rows[1]
    metrics = ["Macro-F1", "Micro-F1", "Bit Accuracy\n(1 - Hamming)", "Exact-Match\nAccuracy"]
    full_vals = [full_row["macro_f1"], full_row["micro_f1"], full_row["bit_acc"], full_row["exact_match"]]
    var_vals = [var_row["macro_f1"], var_row["micro_f1"], var_row["bit_acc"], var_row["exact_match"]]

    x = np.arange(len(metrics))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    b1 = ax.bar(
        x - width / 2, full_vals, width,
        label=f"{full_row['label']} (N={full_row['windows']} windows)",
        color="#2b5c8f",
    )
    b2 = ax.bar(
        x + width / 2, var_vals, width,
        label=f"{var_row['label']} (N={var_row['windows']} windows)",
        color="#d95f02",
    )

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_ylabel("Score")
    ax.set_title("Robustness to Fluctuating Fault Intensities (XGBoost Classifier Chain, t=0.50)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig("output/bonus_intensity_comparison.png", dpi=150)
    plt.close()
    print("Saved output/bonus_intensity_comparison.png", flush=True)


def main():
    queues_df = pd.read_csv(QUEUES_FILE)
    gt_df = pd.read_csv(GT_FILE)
    pred_df = pd.read_csv(PRED_FILE)
    artifacts = joblib.load(MODELS_FILE)

    plot_concurrent_timeline(queues_df, gt_df, pred_df)
    plot_feature_importance(artifacts)
    plot_intensity_comparison(pred_df, gt_df)
    print("Synced bonus charts saved to output/.", flush=True)


if __name__ == "__main__":
    main()