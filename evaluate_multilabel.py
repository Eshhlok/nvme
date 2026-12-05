import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_score,
    recall_score,
)

from common import FAULT_CLASSES, SHORT_NAMES, TARGET_COLUMNS
from eval_extensions import run_all_extensions

os.makedirs("output", exist_ok=True)
PRED_FILE = "output/multilabel_test_predictions.csv"
GROUND_TRUTH_FILE = "output/multilabel_fault_ground_truth.csv"

PRIMARY_MODELS = [
    ("stage_threshold_rule", "default", "Stage-Threshold Rule (train-fit)"),
    ("latency_xgb", "default", "Latency-Only XGBoost (t=0.50)"),
    ("rf_multilabel", "default", "Random Forest Multi-Output (t=0.50)"),
    ("xgb_binary_relevance", "default", "XGB Binary Relevance (t=0.50)"),
    ("xgb_classifier_chain", "default", "XGB Classifier Chain (t=0.50)"),
]

SECONDARY_TUNED_MODELS = [
    ("rf_multilabel", "tuned", "Random Forest (val-tuned)"),
    ("xgb_binary_relevance", "tuned", "XGB Binary Relevance (val-tuned)"),
    ("xgb_classifier_chain", "tuned", "XGB Classifier Chain (val-tuned)"),
]


def get_pred_matrix(df, model_name, mode):
    cols = [f"{model_name}_pred_{mode}_{f}" for f in FAULT_CLASSES]
    return df[cols].values


def _run_groups(run_ids):
    unique_runs = np.unique(run_ids)
    return [np.where(run_ids == r)[0] for r in unique_runs]


def fmt_ci(pt, lo, hi):
    return f"{pt:.4f} [{lo:.4f}, {hi:.4f}]"


def boot_multilabel_metrics(run_ids, Y_true, Y_pred, n_boot=2000, seed=42):
    groups = _run_groups(run_ids)
    n_runs = len(groups)

    def _stats(yt, yp):
        tp = np.sum((yt == 1) & (yp == 1), axis=0)
        fp = np.sum((yt == 0) & (yp == 1), axis=0)
        fn = np.sum((yt == 1) & (yp == 0), axis=0)
        denom = 2 * tp + fp + fn
        f1_c = np.where(denom > 0, (2.0 * tp) / denom, 0.0)
        macro = float(np.mean(f1_c))
        micro = float((2.0 * tp.sum()) / denom.sum()) if denom.sum() > 0 else 0.0
        exact = float(np.mean(np.all(yt == yp, axis=1)))
        return macro, micro, exact

    pt_macro, pt_micro, pt_exact = _stats(Y_true, Y_pred)
    rng = np.random.default_rng(seed)
    b_macro = np.empty(n_boot)
    b_micro = np.empty(n_boot)
    b_exact = np.empty(n_boot)

    for b in range(n_boot):
        idx = np.concatenate([groups[r] for r in rng.integers(0, n_runs, size=n_runs)])
        b_macro[b], b_micro[b], b_exact[b] = _stats(Y_true[idx], Y_pred[idx])

    return (
        (pt_macro, float(np.percentile(b_macro, 2.5)), float(np.percentile(b_macro, 97.5))),
        (pt_micro, float(np.percentile(b_micro, 2.5)), float(np.percentile(b_micro, 97.5))),
        (pt_exact, float(np.percentile(b_exact, 2.5)), float(np.percentile(b_exact, 97.5))),
    )


def boot_mean_ci(run_ids, values, n_boot=2000, seed=42):
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    pt = float(np.mean(values))
    groups = _run_groups(run_ids)
    n_runs = len(groups)
    if n_runs <= 1:
        return pt, pt, pt
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([groups[r] for r in rng.integers(0, n_runs, size=n_runs)])
        boot[b] = float(np.mean(values[idx]))
    return pt, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def boot_delta_ci(run_ids, with_mask, without_mask, values, n_boot=2000, seed=42):
    pt = float(np.mean(values[with_mask]) - np.mean(values[without_mask]))
    groups = _run_groups(run_ids)
    n_runs = len(groups)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[r] for r in rng.integers(0, n_runs, size=n_runs)])
        wm = with_mask[idx]
        wom = without_mask[idx]
        if np.any(wm) and np.any(wom):
            diffs.append(float(np.mean(values[idx][wm]) - np.mean(values[idx][wom])))
    diffs = np.array(diffs)
    return pt, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def compute_overall_summary(pred_df):
    Y_true = pred_df[TARGET_COLUMNS].values
    run_ids = pred_df["run_id"].values
    rows = []

    for model_name, mode, display in PRIMARY_MODELS + SECONDARY_TUNED_MODELS:
        Y_pred = get_pred_matrix(pred_df, model_name, mode)
        (mf1, mf1_lo, mf1_hi), (mif1, mif1_lo, mif1_hi), (em, em_lo, em_hi) = boot_multilabel_metrics(
            run_ids, Y_true, Y_pred
        )
        rows.append({
            "model": display,
            "model_key": model_name,
            "threshold_mode": mode,
            "macro_f1": round(mf1, 4),
            "macro_f1_ci": fmt_ci(mf1, mf1_lo, mf1_hi),
            "micro_f1": round(mif1, 4),
            "micro_f1_ci": fmt_ci(mif1, mif1_lo, mif1_hi),
            "exact_match": round(em, 4),
            "exact_match_ci": fmt_ci(em, em_lo, em_hi),
            "hamming_loss": round(float(hamming_loss(Y_true, Y_pred)), 4),
            "jaccard_samples": round(float(jaccard_score(Y_true, Y_pred, average="samples", zero_division=1)), 4),
        })

    out = pd.DataFrame(rows)
    out.to_csv("output/multilabel_overall_summary.csv", index=False)
    return out


def compute_regime_breakdown(pred_df):
    Y_true = pred_df[TARGET_COLUMNS].values
    full_cov = pred_df["is_pure_full_coverage"].values == 1
    act = pred_df["active_fault_count"].values
    rows = []

    slices = [
        ("Baseline (0 faults, full-cov)", full_cov & (act == 0), True),
        ("Isolated (1 fault, full-cov)", full_cov & (act == 1), False),
        ("Concurrent (2+ faults, full-cov)", full_cov & (act >= 2), False),
        ("Partial-overlap edge (50-99 ms)", (~full_cov) & (act >= 1), False),
    ]

    for model_name, mode, display in PRIMARY_MODELS:
        Y_pred = get_pred_matrix(pred_df, model_name, mode)
        for slice_name, mask, is_zero_fault in slices:
            yt = Y_true[mask]
            yp = Y_pred[mask]
            em = float(accuracy_score(yt, yp))
            rows.append({
                "model": display,
                "slice": slice_name,
                "windows": int(np.sum(mask)),
                "macro_f1": np.nan if is_zero_fault else round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
                "micro_f1": np.nan if is_zero_fault else round(float(f1_score(yt, yp, average="micro", zero_division=0)), 4),
                "exact_match": round(em, 4),
                "window_fpr": round(1.0 - em, 4) if is_zero_fault else np.nan,
            })

    out = pd.DataFrame(rows)
    out.to_csv("output/multilabel_regime_breakdown.csv", index=False)
    return out


def compute_per_fault_unconfounded(pred_df):
    full_cov = pred_df["is_pure_full_coverage"].values == 1
    act = pred_df["active_fault_count"].values
    run_ids = pred_df["run_id"].values
    rows = []

    for model_name, mode, display in [("stage_threshold_rule", "default", "Stage-Threshold Rule (train-fit)"), ("xgb_classifier_chain", "default", "XGB Classifier Chain (t=0.50)")]:
        for regime_label, mask in [("Isolated (full-cov)", full_cov & (act == 1)), ("Concurrent (full-cov)", full_cov & (act >= 2))]:
            sub = pred_df[mask]
            r_sub = run_ids[mask]
            for f in FAULT_CLASSES:
                yt = sub[f"y_{f}"].values
                yp = sub[f"{model_name}_pred_{mode}_{f}"].values
                pos = yt == 1
                rec, lo, hi = boot_mean_ci(r_sub[pos], yp[pos].astype(float))
                rows.append({
                    "model": display,
                    "regime": regime_label,
                    "fault": SHORT_NAMES[f],
                    "support": int(np.sum(pos)),
                    "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
                    "recall": round(rec, 4),
                    "recall_ci95": fmt_ci(rec, lo, hi),
                    "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
                })

    out = pd.DataFrame(rows)
    out.to_csv("output/multilabel_per_fault_metrics.csv", index=False)
    return out


def compute_signal_masking_matrix(pred_df, model_name="xgb_classifier_chain", mode="default"):
    run_ids = pred_df["run_id"].values
    rows = []

    for target in FAULT_CLASSES:
        t_full = pred_df[f"is_full_coverage_{target}"].values == 1
        p_vals = pred_df[f"{model_name}_pred_{mode}_{target}"].values.astype(float)

        other_zero = np.ones(len(pred_df), dtype=bool)
        for other in FAULT_CLASSES:
            if other != target:
                other_zero &= pred_df[f"overlap_ms_{other}"].values == 0.0

        iso_mask = t_full & other_zero
        iso_rec, iso_lo, iso_hi = boot_mean_ci(run_ids[iso_mask], p_vals[iso_mask])

        for partner in FAULT_CLASSES:
            if partner == target:
                rows.append({
                    "target_fault": SHORT_NAMES[target],
                    "partner_fault": SHORT_NAMES[partner],
                    "condition": "ISOLATED_BASELINE",
                    "n_with_partner": int(np.sum(iso_mask)),
                    "recall_with_partner": round(iso_rec, 4),
                    "ci95_with_partner": fmt_ci(iso_rec, iso_lo, iso_hi),
                    "n_without_partner": int(np.sum(iso_mask)),
                    "recall_without_partner": round(iso_rec, 4),
                    "delta_recall": 0.0,
                    "ci95_delta": "0.0000 [0.0000, 0.0000]",
                })
                continue

            pt_full = pred_df[f"is_full_coverage_{partner}"].values == 1
            pt_zero = pred_df[f"overlap_ms_{partner}"].values == 0.0

            with_mask = t_full & pt_full
            without_mask = t_full & pt_zero

            rec_w, lo_w, hi_w = boot_mean_ci(run_ids[with_mask], p_vals[with_mask])
            rec_wo, lo_wo, hi_wo = boot_mean_ci(run_ids[without_mask], p_vals[without_mask])

            union_mask = with_mask | without_mask
            d_val, d_lo, d_hi = boot_delta_ci(
                run_ids[union_mask],
                with_mask[union_mask],
                without_mask[union_mask],
                p_vals[union_mask],
            )

            rows.append({
                "target_fault": SHORT_NAMES[target],
                "partner_fault": SHORT_NAMES[partner],
                "condition": "PARTNER_ACTIVE",
                "n_with_partner": int(np.sum(with_mask)),
                "recall_with_partner": round(rec_w, 4),
                "ci95_with_partner": fmt_ci(rec_w, lo_w, hi_w),
                "n_without_partner": int(np.sum(without_mask)),
                "recall_without_partner": round(rec_wo, 4),
                "delta_recall": round(d_val, 4),
                "ci95_delta": fmt_ci(d_val, d_lo, d_hi),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv("output/multilabel_signal_masking_matrix.csv", index=False)
    return out_df


def compute_diagnosis_latency(pred_df, model_name="xgb_classifier_chain", mode="default"):
    gt = pd.read_csv(GROUND_TRUTH_FILE)
    test_runs = set(pred_df["run_id"].unique())
    gt_test = gt[gt["run_id"].isin(test_runs)].copy()

    rows = []
    for _, ep in gt_test.iterrows():
        r = ep["run_id"]
        f = ep["fault"]
        ep_start = float(ep["start_time"])
        ep_end = float(ep["end_time"])

        rw = pred_df[pred_df["run_id"] == r]
        pos_wins = rw[(rw[f"y_{f}"] == 1) & (rw["window_end"] > ep_start) & (rw["window_start"] < ep_end)]
        det_wins = pos_wins[pos_wins[f"{model_name}_pred_{mode}_{f}"] == 1]

        detected = len(det_wins) > 0
        lat_ms = float(det_wins.iloc[0]["window_end"] - ep_start) if detected else np.nan
        first_valid = bool(detected and (det_wins.iloc[0]["window_start"] == pos_wins.iloc[0]["window_start"]))

        # Check if episode overlapped any concurrent fault
        other_gt = gt_test[(gt_test["run_id"] == r) & (gt_test["fault"] != f)]
        is_conc = any((other_gt["start_time"] < ep_end) & (other_gt["end_time"] > ep_start))

        rows.append({
            "model": "XGB Classifier Chain (t=0.50)",
            "run_id": int(r),
            "fault": f,
            "fault_short": SHORT_NAMES[f],
            "episode_regime": "concurrent" if is_conc else "isolated",
            "detected": detected,
            "first_valid_window_hit": first_valid,
            "diagnosis_latency_ms": lat_ms,
        })

    ep_df = pd.DataFrame(rows)
    ep_df.to_csv("output/multilabel_episode_detections.csv", index=False)

    summary = []
    for (etype, fault_short), grp in ep_df.groupby(["episode_regime", "fault_short"]):
        lats = grp["diagnosis_latency_ms"].dropna().values
        summary.append({
            "episode_type": etype.capitalize(),
            "fault": fault_short,
            "episodes": len(grp),
            "episode_recall": round(float(grp["detected"].mean()), 4),
            "first_window_rate": round(float(grp["first_valid_window_hit"].mean()), 4),
            "median_latency_ms": round(float(np.median(lats)), 1) if len(lats) else np.nan,
            "iqr_latency_ms": f"{np.percentile(lats, 25):.1f}-{np.percentile(lats, 75):.1f}" if len(lats) else "N/A",
            "mean_latency_ms": round(float(np.mean(lats)), 1) if len(lats) else np.nan,
        })

    sum_df = pd.DataFrame(summary)
    sum_df.to_csv("output/multilabel_diagnosis_latency.csv", index=False)
    return sum_df


def main():
    pred_df = pd.read_csv(PRED_FILE)
    overall = compute_overall_summary(pred_df)
    regime = compute_regime_breakdown(pred_df)
    per_fault = compute_per_fault_unconfounded(pred_df)
    masking = compute_signal_masking_matrix(pred_df)
    latency = compute_diagnosis_latency(pred_df)
    run_all_extensions(pred_df)

    print("=" * 88)
    print("1. OVERALL HELD-OUT TEST SUMMARY (RUNS 49-60, N=960)")
    print("=" * 88)
    print(overall[["model", "macro_f1_ci", "micro_f1", "exact_match_ci", "hamming_loss"]].to_string(index=False))

    print("\n" + "=" * 88)
    print("2. UNCONFOUNDED REGIME BREAKDOWN")
    print("=" * 88)
    print(regime.to_string(index=False))

    print("\n" + "=" * 88)
    print("3. DIAGNOSIS LATENCY (VALID POSITIVE WINDOWS ONLY)")
    print("=" * 88)
    print(latency.to_string(index=False))
    print("\nAll Phase 1 evaluation and extension CSVs written to output/.")


if __name__ == "__main__":
    main()