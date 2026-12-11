import os
import numpy as np
import pandas as pd
from common import FAULT_CLASSES, SHORT_NAMES, TARGET_COLUMNS

os.makedirs("output", exist_ok=True)

FEATURES_FILE = "output/multilabel_fault_features.csv"
TEST_PREDS_FILE = "output/multilabel_test_predictions.csv"
OUT_CSV = "output/phase2h_zero_completion_windows.csv"


def main():
    df = pd.read_csv(FEATURES_FILE)
    test_preds = pd.read_csv(TEST_PREDS_FILE)

    df["is_zero_completion"] = (
        (df["latency_max"] == 0.0) & (df["latency_mean"] == 0.0)
    ).astype(int)

    print("=" * 78)
    print("ZERO-COMPLETION 100 ms WINDOW AUDIT (POINT 3)")
    print("=" * 78)
    print(
        f"Overall zero-completion windows : {df['is_zero_completion'].sum()} / {len(df)} "
        f"({100.0 * df['is_zero_completion'].mean():.2f}%)"
    )

    rows = []

    # 1. Breakdown by regime (all 4,800 windows)
    for regime in ["baseline", "isolated", "concurrent"]:
        sub = df[df["regime"] == regime]
        n_tot = len(sub)
        n_zero = int(sub["is_zero_completion"].sum())
        rows.append({
            "group_type": "Regime (All 60 Runs)",
            "category": regime,
            "total_windows": n_tot,
            "zero_comp_windows": n_zero,
            "zero_comp_pct": round(100.0 * n_zero / max(1, n_tot), 2),
            "test_lat_xgb_recall_on_zero_comp": np.nan,
            "test_lat_xgb_recall_on_nonzero_comp": np.nan,
        })

    # 2. Breakdown by fault class (isolated vs. any-active, plus test Latency-XGB recall)
    test_merged = pd.merge(
        test_preds,
        df[["run_id", "window_start", "is_zero_completion"]],
        on=["run_id", "window_start"],
        how="left",
    )

    for fault in FAULT_CLASSES:
        col = f"y_{fault}"
        short = SHORT_NAMES[fault]

        # All active windows across 60 runs
        sub_all = df[df[col] == 1]
        n_all = len(sub_all)
        z_all = int(sub_all["is_zero_completion"].sum())

        # Isolated active windows across 60 runs
        sub_iso = df[(df[col] == 1) & (df["active_fault_count"] == 1)]
        n_iso = len(sub_iso)
        z_iso = int(sub_iso["is_zero_completion"].sum())

        # Held-out test recall split by zero-completion vs completed windows
        t_pos = test_merged[test_merged[col] == 1]
        pred_col = f"latency_xgb_pred_default_{fault}"
        t_zero = t_pos[t_pos["is_zero_completion"] == 1]
        t_nz = t_pos[t_pos["is_zero_completion"] == 0]

        rec_zero = float(t_zero[pred_col].mean()) if len(t_zero) > 0 else np.nan
        rec_nz = float(t_nz[pred_col].mean()) if len(t_nz) > 0 else np.nan

        rows.append({
            "group_type": "Fault (All Active Windows)",
            "category": short,
            "total_windows": n_all,
            "zero_comp_windows": z_all,
            "zero_comp_pct": round(100.0 * z_all / max(1, n_all), 2),
            "test_lat_xgb_recall_on_zero_comp": round(rec_zero, 4) if not np.isnan(rec_zero) else np.nan,
            "test_lat_xgb_recall_on_nonzero_comp": round(rec_nz, 4) if not np.isnan(rec_nz) else np.nan,
        })
        rows.append({
            "group_type": "Fault (Isolated Only)",
            "category": short,
            "total_windows": n_iso,
            "zero_comp_windows": z_iso,
            "zero_comp_pct": round(100.0 * z_iso / max(1, n_iso), 2),
            "test_lat_xgb_recall_on_zero_comp": np.nan,
            "test_lat_xgb_recall_on_nonzero_comp": np.nan,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)

    print("\n--- Zero-Completion Breakdown & Latency-XGB Blind Spot ---")
    print(out_df.to_string(index=False))
    print(f"\nSaved audit table to {OUT_CSV}")


if __name__ == "__main__":
    main()