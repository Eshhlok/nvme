import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_score,
    recall_score,
)
from common import FAULT_CLASSES, SHORT_NAMES, TARGET_COLUMNS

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


def boot_multilabel_metrics(run_ids, Y_true, Y_pred, n_boot=2000, seed=42):
    """Fast NumPy run-clustered bootstrap for Macro-F1, Micro-F1, and Exact-Match."""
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
        sampled = rng.integers(0, n_runs, size=n_runs)
        idx = np.concatenate([groups[r] for r in sampled])
        b_macro[b], b_micro[b], b_exact[b] = _stats(Y_true[idx], Y_pred[idx])

    return (
        (pt_macro, float(np.percentile(b_macro, 2.5)), float(np.percentile(b_macro, 97.5))),
        (pt_micro, float(np.percentile(b_micro, 2.5)), float(np.percentile(b_micro, 97.5))),
        (pt_exact, float(np.percentile(b_exact, 2.5)), float(np.percentile(b_exact, 97.5))),
    )


def boot_mean_ci(run_ids, values, n_boot=2000, seed=42):
    """Fast NumPy run-clustered bootstrap for binary recall means."""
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
        sampled = rng.integers(0, n_runs, size=n_runs)
        idx = np.concatenate([groups[r] for r in sampled])
        boot[b] = float(np.mean(values[idx]))
    return pt, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def boot_delta_ci(run_ids, is_with, is_without, pred_vals, n_boot=2000, seed=42):
    """Fast NumPy paired run-clustered bootstrap for Recall(X|P=1) - Recall(X|P=0)."""
    if np.sum(is_with) == 0 or np.sum(is_without) == 0:
        return np.nan, np.nan, np.nan
    pt = float(np.mean(pred_vals[is_with]) - np.mean(pred_vals[is_without]))
    groups = _run_groups(run_ids)
    n_runs = len(groups)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_runs, size=n_runs)
        idx = np.concatenate([groups[r] for r in sampled])
        w_sub = is_with[idx]
        wo_sub = is_without[idx]
        if np.any(w_sub) and np.any(wo_sub):
            p_sub = pred_vals[idx]
            boot.append(float(np.mean(p_sub[w_sub]) - np.mean(p_sub[wo_sub])))
    if not boot:
        return pt, np.nan, np.nan
    return pt, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def fmt_ci(val, lo, hi):
    if np.isnan(val):
        return "N/A"
    return f"{val:.4f} [{lo:.4f}, {hi:.4f}]"


def compute_subset_metrics(y_true, y_pred):
    has_positives = bool(np.sum(y_true) > 0)
    exact = float(accuracy_score(y_true, y_pred))
    return {
        "windows": int(len(y_true)),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4) if has_positives else np.nan,
        "micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4) if has_positives else np.nan,
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4) if has_positives else np.nan,
        "hamming_loss": round(float(hamming_loss(y_true, y_pred)), 4),
        "exact_match": round(exact, 4),
        "window_fpr": round(1.0 - exact, 4) if not has_positives else np.nan,
        "jaccard_samples": round(float(jaccard_score(y_true, y_pred, average="samples", zero_division=1)), 4),
    }


def compute_diagnosis_latency(pred_df, gt_df, model_name, mode, display_label):
    test_runs = sorted(pred_df["run_id"].unique())
    test_gt = gt_df[gt_df["run_id"].isin(test_runs)].copy()

    records = []
    for _, ep in test_gt.iterrows():
        run_id = ep["run_id"]
        fault = ep["fault"]
        ep_start = ep["start_time"]
        ep_end = ep["end_time"]
        regime_tag = "isolated" if ep["block_type"] == "isolated" else "concurrent"

        gt_col = f"y_{fault}"
        pred_col = f"{model_name}_pred_{mode}_{fault}"

        valid_pos_windows = pred_df[
            (pred_df["run_id"] == run_id)
            & (pred_df["window_end"] > ep_start)
            & (pred_df["window_start"] < ep_end)
            & (pred_df[gt_col] == 1)
        ].sort_values("window_start")

        detected_windows = valid_pos_windows[valid_pos_windows[pred_col] == 1]

        if len(detected_windows) > 0:
            first_detect_end = detected_windows.iloc[0]["window_end"]
            latency_ms = max(0.0, float(first_detect_end - ep_start))
            detected = 1
            first_valid_hit = int(
                len(valid_pos_windows) > 0
                and detected_windows.index[0] == valid_pos_windows.index[0]
            )
        else:
            latency_ms = np.nan
            detected = 0
            first_valid_hit = 0

        records.append({
            "model": display_label,
            "run_id": run_id,
            "episode_id": ep["episode_id"],
            "fault": fault,
            "episode_regime": regime_tag,
            "intensity": ep["intensity"],
            "detected": detected,
            "first_valid_window_hit": first_valid_hit,
            "diagnosis_latency_ms": latency_ms,
        })

    return pd.DataFrame(records)


def build_signal_masking_matrix(pred_df, model_name="xgb_classifier_chain", mode="default"):
    run_ids = pred_df["run_id"].values
    rows = []

    for target in FAULT_CLASSES:
        t_full = (pred_df[f"is_full_coverage_{target}"].values == 1)
        p_vals = pred_df[f"{model_name}_pred_{mode}_{target}"].values.astype(float)

        other_zero = np.ones(len(pred_df), dtype=bool)
        for other in FAULT_CLASSES:
            if other != target:
                other_zero &= (pred_df[f"overlap_ms_{other}"].values == 0.0)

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

            pt_full = (pred_df[f"is_full_coverage_{partner}"].values == 1)
            pt_zero = (pred_df[f"overlap_ms_{partner}"].values == 0.0)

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


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q_ordered = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n, dtype=float)
    q[order] = np.clip(q_ordered, 0.0, 1.0)
    return q


def _fit_logit_beta1(y, partner, intensity):
    X = np.column_stack([np.ones(len(y)), partner, intensity])

    def loss(beta):
        z = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-9
        return -np.sum(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)) + 1e-4 * np.sum(beta[1:] ** 2)

    res = minimize(loss, np.zeros(3), method="BFGS")
    return float(res.x[1])


def intensity_controlled_masking(pred_df, model_name="xgb_classifier_chain", mode="default", n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []

    for target in FAULT_CLASSES:
        t_full = pred_df[f"is_full_coverage_{target}"].values == 1
        y_pred = pred_df[f"{model_name}_pred_{mode}_{target}"].values.astype(float)
        t_int = pred_df[f"intensity_{target}"].values.astype(float)

        for partner in FAULT_CLASSES:
            if partner == target:
                continue
            pt_full = pred_df[f"is_full_coverage_{partner}"].values == 1
            pt_zero = pred_df[f"overlap_ms_{partner}"].values == 0.0

            with_m = t_full & pt_full
            wo_m = t_full & pt_zero
            sub_m = with_m | wo_m

            sub_df = pred_df[sub_m]
            y_sub = y_pred[sub_m]
            p_ind = with_m[sub_m].astype(float)
            int_sub = t_int[sub_m]
            runs = sub_df["run_id"].values

            rec_w = float(np.mean(y_pred[with_m]))
            rec_wo = float(np.mean(y_pred[wo_m]))
            delta = rec_w - rec_wo
            beta_partner = _fit_logit_beta1(y_sub, p_ind, int_sub)

            unique_runs = np.unique(runs)
            groups = [np.where(runs == r)[0] for r in unique_runs]
            boot_deltas, boot_betas = [], []

            for _ in range(n_boot):
                idx = np.concatenate([groups[r] for r in rng.integers(0, len(groups), size=len(groups))])
                pw = p_ind[idx] == 1.0
                if np.any(pw) and np.any(~pw):
                    boot_deltas.append(float(np.mean(y_sub[idx][pw]) - np.mean(y_sub[idx][~pw])))
                    boot_betas.append(_fit_logit_beta1(y_sub[idx], p_ind[idx], int_sub[idx]))

            boot_deltas = np.array(boot_deltas)
            boot_betas = np.array(boot_betas)
            d_lo, d_hi = np.percentile(boot_deltas, [2.5, 97.5])
            p_raw = 2.0 * min(np.mean(boot_deltas <= 0), np.mean(boot_deltas >= 0))
            p_logit = 2.0 * min(np.mean(boot_betas <= 0), np.mean(boot_betas >= 0))

            rows.append({
                "target_fault": SHORT_NAMES[target],
                "partner_fault": SHORT_NAMES[partner],
                "n_with": int(np.sum(with_m)),
                "n_without": int(np.sum(wo_m)),
                "recall_with": round(rec_w, 4),
                "recall_without": round(rec_wo, 4),
                "delta_recall": round(delta, 4),
                "ci95_delta": f"[{d_lo:+.4f}, {d_hi:+.4f}]",
                "p_unadjusted": float(np.clip(p_raw, 1.0 / n_boot, 1.0)),
                "logit_beta_partner": round(beta_partner, 4),
                "p_intensity_ctrl": float(np.clip(p_logit, 1.0 / n_boot, 1.0)),
            })

    df_out = pd.DataFrame(rows)
    df_out["q_bh_unadjusted"] = np.round(benjamini_hochberg(df_out["p_unadjusted"].values), 4)
    df_out["q_bh_intensity_ctrl"] = np.round(benjamini_hochberg(df_out["p_intensity_ctrl"].values), 4)
    df_out.to_csv("output/multilabel_masking_bh_controlled.csv", index=False)
    return df_out


def paired_model_diffs(pred_df, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    Y_true = pred_df[TARGET_COLUMNS].values
    runs = pred_df["run_id"].values
    groups = [np.where(runs == r)[0] for r in np.unique(runs)]

    def get_yp(m):
        return pred_df[[f"{m}_pred_default_{f}" for f in FAULT_CLASSES]].values

    yp_cc = get_yp("xgb_classifier_chain")
    yp_br = get_yp("xgb_binary_relevance")
    yp_rf = get_yp("rf_multilabel")
    yp_rule = get_yp("stage_threshold_rule")

    pairs = [
        ("XGB Classifier Chain - XGB Binary Relevance", yp_cc, yp_br),
        ("XGB Classifier Chain - Random Forest", yp_cc, yp_rf),
        ("XGB Classifier Chain - Stage-Threshold Rule", yp_cc, yp_rule),
    ]

    rows = []
    for label, ya, yb in pairs:
        pt = f1_score(Y_true, ya, average="macro", zero_division=0) - f1_score(Y_true, yb, average="macro", zero_division=0)
        diffs = np.empty(n_boot)
        for b in range(n_boot):
            idx = np.concatenate([groups[r] for r in rng.integers(0, len(groups), size=len(groups))])
            diffs[b] = f1_score(Y_true[idx], ya[idx], average="macro", zero_division=0) - f1_score(
                Y_true[idx], yb[idx], average="macro", zero_division=0
            )
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({
            "comparison": label,
            "delta_macro_f1": round(float(pt), 4),
            "ci95": f"[{lo:+.4f}, {hi:+.4f}]",
            "significant": bool(lo > 0 or hi < 0),
        })

    out = pd.DataFrame(rows)
    out.to_csv("output/multilabel_paired_model_diffs.csv", index=False)
    return out


def independence_exact_match_baseline(pred_df, model_name="xgb_classifier_chain", mode="default"):
    full_cov = pred_df["is_pure_full_coverage"].values == 1
    act = pred_df["active_fault_count"].values
    Y_true = pred_df[TARGET_COLUMNS].values
    Y_pred = pred_df[[f"{model_name}_pred_{mode}_{f}" for f in FAULT_CLASSES]].values

    base_df = pred_df[full_cov & (act == 0)]
    iso_df = pred_df[full_cov & (act == 1)]

    rec_iso = np.zeros(len(FAULT_CLASSES))
    fpr_base = np.zeros(len(FAULT_CLASSES))
    for j, f in enumerate(FAULT_CLASSES):
        p_col = f"{model_name}_pred_{mode}_{f}"
        rec_iso[j] = iso_df[iso_df[f"y_{f}"] == 1][p_col].mean()
        fpr_base[j] = base_df[p_col].mean()

    rows = []
    for label, k in [("Isolated (1 fault)", 1), ("Concurrent Pairs (2 faults)", 2), ("Concurrent Triples (3 faults)", 3)]:
        mask = full_cov & (act == k)
        yt = Y_true[mask]
        yp = Y_pred[mask]
        obs_em = float(accuracy_score(yt, yp))
        indep_probs = [
            float(np.prod(np.where(row == 1, rec_iso, 1.0 - fpr_base)))
            for row in yt
        ]
        exp_em = float(np.mean(indep_probs))
        rows.append({
            "regime": label,
            "windows": int(np.sum(mask)),
            "observed_exact_match": round(obs_em, 4),
            "independence_expected_exact_match": round(exp_em, 4),
            "excess_concurrency_drop": round(exp_em - obs_em, 4),
        })

    out = pd.DataFrame(rows)
    out.to_csv("output/multilabel_independence_baseline.csv", index=False)
    return out


def residual_error_breakdown(pred_df, model_name="xgb_classifier_chain", mode="default"):
    Y_true = pred_df[TARGET_COLUMNS].values
    Y_pred = pred_df[[f"{model_name}_pred_{mode}_{f}" for f in FAULT_CLASSES]].values
    int_mat = pred_df[[f"intensity_{f}" for f in FAULT_CLASSES]].values
    full_cov_mat = pred_df[[f"is_full_coverage_{f}" for f in FAULT_CLASSES]].values == 1
    act = pred_df["active_fault_count"].values

    fn_mask = (Y_true == 1) & (Y_pred == 0)
    fp_mask = (Y_true == 0) & (Y_pred == 1)
    fn_intensities = int_mat[fn_mask]

    rows = [
        {"category": "Total label errors (FN + FP)", "count": int(fn_mask.sum() + fp_mask.sum())},
        {"category": "False Negatives (all)", "count": int(fn_mask.sum())},
        {"category": "  FN on full-coverage fault windows (100 ms)", "count": int((fn_mask & full_cov_mat).sum())},
        {"category": "  FN on partial-overlap edge windows (50-99 ms)", "count": int((fn_mask & (~full_cov_mat)).sum())},
        {"category": "  FN fault intensity [0.65, 0.80)", "count": int(np.sum((fn_intensities >= 0.65) & (fn_intensities < 0.80)))},
        {"category": "  FN fault intensity [0.80, 0.95)", "count": int(np.sum((fn_intensities >= 0.80) & (fn_intensities < 0.95)))},
        {"category": "  FN fault intensity [0.95, 1.00]", "count": int(np.sum(fn_intensities >= 0.95))},
        {"category": "False Positives (all)", "count": int(fp_mask.sum())},
        {"category": "  FP on active/edge fault windows", "count": int(fp_mask[act >= 1].sum())},
        {"category": "  FP on 0-fault baseline windows", "count": int(fp_mask[act == 0].sum())},
    ]
    out = pd.DataFrame(rows)
    out.to_csv("output/multilabel_error_breakdown.csv", index=False)
    return out


def run_all_extensions(pred_df):
    mask_bh = intensity_controlled_masking(pred_df)
    diffs = paired_model_diffs(pred_df)
    indep = independence_exact_match_baseline(pred_df)
    err = residual_error_breakdown(pred_df)

    print("\n" + "=" * 95)
    print("6. PAIRED RUN-CLUSTERED BOOTSTRAP MODEL DIFFERENCES (MACRO-F1)")
    print("=" * 95)
    print(diffs.to_string(index=False))

    print("\n" + "=" * 95)
    print("7. EXACT-MATCH INDEPENDENCE BASELINE VS. OBSERVED CONCURRENT ACCURACY")
    print("=" * 95)
    print(indep.to_string(index=False))

    print("\n" + "=" * 95)
    print("8. BH-CORRECTED & INTENSITY-CONTROLLED SIGNAL MASKING (TOP 5 PAIRS)")
    print("=" * 95)
    print(mask_bh.sort_values("q_bh_unadjusted").head(5).to_string(index=False))

    print("\n" + "=" * 95)
    print("9. RESIDUAL ERROR TAXONOMY (XGB CLASSIFIER CHAIN t=0.50)")
    print("=" * 95)
    print(err.to_string(index=False))


def main():
    pred_df = pd.read_csv(PRED_FILE)
    gt_df = pd.read_csv(GROUND_TRUTH_FILE)
    Y_true = pred_df[TARGET_COLUMNS].values
    run_ids = pred_df["run_id"].values

    # 1. Overall Test Set Comparison with 95% Run-Clustered Bootstrap CIs
    overall_rows = []
    for model_name, mode, display_label in PRIMARY_MODELS + SECONDARY_TUNED_MODELS:
        Y_pred = get_pred_matrix(pred_df, model_name, mode)
        (mf1, mf1_lo, mf1_hi), (mif1, mif1_lo, mif1_hi), (em, em_lo, em_hi) = boot_multilabel_metrics(
            run_ids, Y_true, Y_pred
        )
        hl = hamming_loss(Y_true, Y_pred)
        overall_rows.append({
            "model": display_label,
            "macro_f1_95ci": fmt_ci(mf1, mf1_lo, mf1_hi),
            "micro_f1_95ci": fmt_ci(mif1, mif1_lo, mif1_hi),
            "exact_match_95ci": fmt_ci(em, em_lo, em_hi),
            "hamming_loss": round(hl, 4),
        })

    overall_df = pd.DataFrame(overall_rows)
    overall_df.to_csv("output/multilabel_eval_summary.csv", index=False)

    print("=" * 95)
    print("1. OVERALL TEST SET PERFORMANCE WITH 95% RUN-CLUSTERED BOOTSTRAP CIs (N=960 WINDOWS, 12 RUNS)")
    print("=" * 95)
    print(overall_df.to_string(index=False))

    # 2. Unconfounded Full-Coverage & Intensity-Matched Regime Comparison
    full_cov = pred_df["is_pure_full_coverage"] == 1
    full_int = pred_df["is_full_intensity_window"] == 1

    unconfounded_slices = [
        ("Baseline (0 faults, full-cov)", full_cov & (pred_df["active_fault_count"] == 0)),
        ("Isolated (1 fault, full-cov all int)", full_cov & (pred_df["active_fault_count"] == 1)),
        ("Concurrent Pairs (2 faults, full-cov all int)", full_cov & (pred_df["active_fault_count"] == 2)),
        ("Concurrent Triples (3 faults, full-cov all int)", full_cov & (pred_df["active_fault_count"] == 3)),
        ("Concurrent All (>=2, full-cov all int)", full_cov & (pred_df["active_fault_count"] >= 2)),
        ("Isolated (full-cov, 1.0x intensity only)", full_cov & full_int & (pred_df["active_fault_count"] == 1)),
        ("Concurrent All (full-cov, 1.0x intensity only)", full_cov & full_int & (pred_df["active_fault_count"] >= 2)),
        ("Isolated (full-cov, 0.65-0.99x variable int)", full_cov & (~full_int) & (pred_df["active_fault_count"] == 1)),
        ("Concurrent All (full-cov, 0.65-0.99x variable int)", full_cov & (~full_int) & (pred_df["active_fault_count"] >= 2)),
    ]

    regime_rows = []
    for model_name, mode, display_label in [
        ("stage_threshold_rule", "default", "Stage-Threshold Rule"),
        ("rf_multilabel", "default", "Random Forest (t=0.50)"),
        ("xgb_binary_relevance", "default", "XGB Binary Relevance (t=0.50)"),
        ("xgb_classifier_chain", "default", "XGB Classifier Chain (t=0.50)"),
    ]:
        Y_pred = get_pred_matrix(pred_df, model_name, mode)
        for slice_name, mask in unconfounded_slices:
            idx = mask.values
            row = {"model": display_label, "slice": slice_name}
            row.update(compute_subset_metrics(Y_true[idx], Y_pred[idx]))
            regime_rows.append(row)

    regime_df = pd.DataFrame(regime_rows)
    regime_df.to_csv("output/multilabel_regime_breakdown.csv", index=False)

    print("\n" + "=" * 95)
    print("2. UNCONFOUNDED FULL-COVERAGE & INTENSITY-MATCHED REGIME COMPARISON")
    print("=" * 95)
    print(regime_df.to_string(index=False))

    print("\n--- Edge-Window Confound Diagnostic (Isolated 1-Fault Windows, XGB Classifier Chain t=0.50) ---")
    yp_cc = get_pred_matrix(pred_df, "xgb_classifier_chain", "default")
    for tag, m in [
        ("Edge Windows (50-99 ms overlap)", (~full_cov) & (pred_df["active_fault_count"] == 1)),
        ("Full-Coverage Windows (100 ms overlap)", full_cov & (pred_df["active_fault_count"] == 1)),
    ]:
        sub_yt = Y_true[m.values]
        sub_yp = yp_cc[m.values]
        print(
            f"  {tag:<42}: N={m.sum():<3} | Micro-Recall={recall_score(sub_yt, sub_yp, average='micro'):.4f} "
            f"| Exact-Match={accuracy_score(sub_yt, sub_yp):.4f}"
        )

    # 3. Unconfounded Per-Label Metrics (Full-Coverage Windows with Support)
    per_label_rows = []
    for model_name, mode, display_label in [
        ("stage_threshold_rule", "default", "Stage-Threshold Rule"),
        ("xgb_binary_relevance", "default", "XGB Binary Relevance (t=0.50)"),
        ("xgb_classifier_chain", "default", "XGB Classifier Chain (t=0.50)"),
    ]:
        for fname in FAULT_CLASSES:
            f_full = (pred_df[f"is_full_coverage_{fname}"].values == 1)
            f_zero = (pred_df[f"overlap_ms_{fname}"].values == 0.0)
            p_vals = pred_df[f"{model_name}_pred_{mode}_{fname}"].values.astype(float)
            y_vals = pred_df[f"y_{fname}"].values
            act_cnt = pred_df["active_fault_count"].values
            f_int = full_int.values

            for slice_label, pos_mask, neg_mask in [
                ("Isolated (full-cov)", f_full & (act_cnt == 1), f_zero & (act_cnt == 0)),
                ("Concurrent (full-cov)", f_full & (act_cnt >= 2), f_zero & (act_cnt >= 1)),
                ("Isolated (full-cov, 1.0x)", f_full & f_int & (act_cnt == 1), f_zero & (act_cnt == 0)),
                ("Concurrent (full-cov, 1.0x)", f_full & f_int & (act_cnt >= 2), f_zero & (act_cnt >= 1)),
            ]:
                eval_mask = pos_mask | neg_mask
                yt_sub = y_vals[eval_mask]
                yp_sub = p_vals[eval_mask]

                rec, r_lo, r_hi = boot_mean_ci(run_ids[pos_mask], p_vals[pos_mask])

                per_label_rows.append({
                    "model": display_label,
                    "slice": slice_label,
                    "fault": SHORT_NAMES[fname],
                    "pos_support": int(np.sum(pos_mask)),
                    "precision": round(precision_score(yt_sub, yp_sub, zero_division=0), 4),
                    "recall_95ci": fmt_ci(rec, r_lo, r_hi),
                    "f1": round(f1_score(yt_sub, yp_sub, zero_division=0), 4),
                })

    per_label_df = pd.DataFrame(per_label_rows)
    per_label_df.to_csv("output/multilabel_per_label_metrics.csv", index=False)

    print("\n" + "=" * 95)
    print("3. UNCONFOUNDED PER-LABEL METRICS (FULL-COVERAGE WINDOWS, WITH SUPPORT & 95% RECALL CIs)")
    print("=" * 95)
    print(per_label_df.to_string(index=False))

    # 4. Headline 5x5 Conditional Signal-Masking Matrix
    masking_df = build_signal_masking_matrix(pred_df, "xgb_classifier_chain", "default")

    print("\n" + "=" * 95)
    print("4. HEADLINE FINDING: 5x5 CONDITIONAL SIGNAL-MASKING MATRIX (XGB CLASSIFIER CHAIN t=0.50)")
    print("   Entry (Row X, Col P) = Recall(Target X | Partner P active) on full-coverage windows")
    print("=" * 95)
    piv = masking_df.pivot(index="target_fault", columns="partner_fault", values="ci95_with_partner")
    order_short = [SHORT_NAMES[f] for f in FAULT_CLASSES]
    piv = piv.reindex(index=order_short, columns=order_short)
    print(piv.to_string())

    print("\n--- Significant Downstream Masking Drops (Delta = Recall(X | P active) - Recall(X | P inactive)) ---")
    sig_drops = masking_df[masking_df["condition"] == "PARTNER_ACTIVE"].sort_values("delta_recall")
    print(
        sig_drops[
            [
                "target_fault",
                "partner_fault",
                "n_with_partner",
                "recall_with_partner",
                "n_without_partner",
                "recall_without_partner",
                "ci95_delta",
            ]
        ].to_string(index=False)
    )

    # 5. Corrected Episode Diagnosis Latency (Requires y_fault == 1 & pred == 1)
    latency_records = []
    latency_summary_rows = []

    for model_name, mode, display_label in PRIMARY_MODELS:
        ep_df = compute_diagnosis_latency(pred_df, gt_df, model_name, mode, display_label)
        latency_records.append(ep_df)

        for slice_name, sub in [
            ("all_episodes", ep_df),
            ("isolated_episodes", ep_df[ep_df["episode_regime"] == "isolated"]),
            ("concurrent_episodes", ep_df[ep_df["episode_regime"] == "concurrent"]),
        ]:
            valid = sub["diagnosis_latency_ms"].dropna()
            q25, q75 = (np.percentile(valid, [25, 75]) if len(valid) else (np.nan, np.nan))
            latency_summary_rows.append({
                "model": display_label,
                "episode_slice": slice_name,
                "episodes": len(sub),
                "episode_recall": round(sub["detected"].mean(), 4),
                "first_valid_win_hit": round(sub["first_valid_window_hit"].mean(), 4),
                "median_latency_ms": round(float(valid.median()), 2) if len(valid) else np.nan,
                "iqr_ms": f"{q25:.1f}-{q75:.1f}" if len(valid) else "N/A",
                "mean_latency_ms": round(float(valid.mean()), 2) if len(valid) else np.nan,
                "p95_latency_ms": round(float(np.percentile(valid, 95)), 2) if len(valid) else np.nan,
            })

    all_ep_df = pd.concat(latency_records, ignore_index=True)
    lat_summary_df = pd.DataFrame(latency_summary_rows)

    all_ep_df.to_csv("output/multilabel_episode_detections.csv", index=False)
    lat_summary_df.to_csv("output/multilabel_diagnosis_latency.csv", index=False)

    print("\n" + "=" * 95)
    print("5. CORRECTED EPISODE DIAGNOSIS LATENCY (REQUIRES y_fault == 1 & pred == 1)")
    print("=" * 95)
    print(lat_summary_df.to_string(index=False))

    # 6-9. Audit Extensions (Paired Model Diffs, Independence Baseline, BH Masking, Error Taxonomy)
    run_all_extensions(pred_df)


if __name__ == "__main__":
    main()