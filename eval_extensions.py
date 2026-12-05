import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from common import FAULT_CLASSES, SHORT_NAMES, TARGET_COLUMNS


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q_ordered = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n, dtype=float)
    q[order] = np.clip(q_ordered, 0.0, 1.0)
    return q


def _fast_macro_f1(yt, yp):
    tp = np.sum((yt == 1) & (yp == 1), axis=0)
    fp = np.sum((yt == 0) & (yp == 1), axis=0)
    fn = np.sum((yt == 1) & (yp == 0), axis=0)
    denom = 2 * tp + fp + fn
    return float(np.mean(np.where(denom > 0, (2.0 * tp) / denom, 0.0)))


def _fit_logit_beta1(y, partner, intensity):
    """Exact 3x3 Newton-Raphson solver for L2-regularized logistic regression."""
    X = np.column_stack([np.ones(len(y)), partner, intensity])
    beta = np.zeros(3)
    reg_diag = np.array([0.0, 2e-2, 2e-2])
    reg_mat = np.diag(reg_diag)

    for _ in range(8):
        z = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = p * (1.0 - p)
        g = X.T @ (p - y) + reg_diag * beta
        H = X.T @ (w[:, None] * X) + reg_mat
        step = np.linalg.solve(H, g)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(beta[1])


def intensity_controlled_masking(
    pred_df,
    model_name="xgb_classifier_chain",
    mode="default",
    n_boot=2000,
    seed=42,
    out_csv="output/multilabel_masking_bh_controlled.csv",
):
    rng = np.random.default_rng(seed)
    rows = []

    for target in FAULT_CLASSES:
        t_full = pred_df[f"is_full_coverage_{target}"].values == 1
        y_pred = pred_df[f"{model_name}_pred_{mode}_{target}"].values.astype(float)
        t_int = (
            pred_df[f"intensity_{target}"].values.astype(float)
            if f"intensity_{target}" in pred_df.columns
            else pred_df["mean_active_intensity"].values.astype(float)
        )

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

            p_2s_raw = 2.0 * min(np.mean(boot_deltas <= 0), np.mean(boot_deltas >= 0))
            p_1s_raw = float(np.mean(boot_deltas >= 0))

            p_2s_logit = 2.0 * min(np.mean(boot_betas <= 0), np.mean(boot_betas >= 0))
            p_1s_logit = float(np.mean(boot_betas >= 0))

            rows.append({
                "target_fault": SHORT_NAMES[target],
                "partner_fault": SHORT_NAMES[partner],
                "direction": "masking_drop" if delta < 0 else "ceiling_or_positive",
                "n_with": int(np.sum(with_m)),
                "n_without": int(np.sum(wo_m)),
                "recall_with": round(rec_w, 4),
                "recall_without": round(rec_wo, 4),
                "delta_recall": round(delta, 4),
                "ci95_delta": f"[{d_lo:+.4f}, {d_hi:+.4f}]",
                "p_1sided_raw": float(np.clip(p_1s_raw, 1.0 / n_boot, 1.0)),
                "p_2sided_raw": float(np.clip(p_2s_raw, 1.0 / n_boot, 1.0)),
                "logit_beta_partner": round(beta_partner, 4),
                "p_1sided_int_ctrl": float(np.clip(p_1s_logit, 1.0 / n_boot, 1.0)),
                "p_2sided_int_ctrl": float(np.clip(p_2s_logit, 1.0 / n_boot, 1.0)),
            })

    df_out = pd.DataFrame(rows)
    df_out["q_bh_1sided_raw"] = np.round(benjamini_hochberg(df_out["p_1sided_raw"].values), 4)
    df_out["q_bh_2sided_raw"] = np.round(benjamini_hochberg(df_out["p_2sided_raw"].values), 4)
    df_out["q_bh_1sided_int_ctrl"] = np.round(benjamini_hochberg(df_out["p_1sided_int_ctrl"].values), 4)
    df_out["q_bh_2sided_int_ctrl"] = np.round(benjamini_hochberg(df_out["p_2sided_int_ctrl"].values), 4)
    df_out = df_out.sort_values(["delta_recall", "q_bh_1sided_int_ctrl"]).reset_index(drop=True)
    df_out.to_csv(out_csv, index=False)
    return df_out


def paired_model_diffs(
    pred_df,
    n_boot=2000,
    seed=42,
    out_csv="output/multilabel_paired_model_diffs.csv",
):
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
        pt = _fast_macro_f1(Y_true, ya) - _fast_macro_f1(Y_true, yb)
        diffs = np.empty(n_boot)
        for b in range(n_boot):
            idx = np.concatenate([groups[r] for r in rng.integers(0, len(groups), size=len(groups))])
            diffs[b] = _fast_macro_f1(Y_true[idx], ya[idx]) - _fast_macro_f1(Y_true[idx], yb[idx])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({
            "comparison": label,
            "delta_macro_f1": round(float(pt), 4),
            "ci95": f"[{lo:+.4f}, {hi:+.4f}]",
            "significant": bool(lo > 0 or hi < 0),
        })

    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    return out


def _compute_indep_stats(full_cov, act, Y_true, Y_pred):
    base_m = full_cov & (act == 0)
    iso_m = full_cov & (act == 1)

    rec_iso = np.zeros(len(FAULT_CLASSES))
    fpr_base = np.zeros(len(FAULT_CLASSES))
    for j in range(len(FAULT_CLASSES)):
        pos_j = iso_m & (Y_true[:, j] == 1)
        rec_iso[j] = np.mean(Y_pred[pos_j, j]) if np.any(pos_j) else 1.0
        fpr_base[j] = np.mean(Y_pred[base_m, j]) if np.any(base_m) else 0.0

    res = {}
    for k in [1, 2, 3]:
        m = full_cov & (act == k)
        yt = Y_true[m]
        yp = Y_pred[m]
        obs_em = float(np.mean(np.all(yt == yp, axis=1)))
        probs = np.where(yt == 1, rec_iso[None, :], 1.0 - fpr_base[None, :])
        exp_em = float(np.mean(np.prod(probs, axis=1)))
        res[k] = (obs_em, exp_em, exp_em - obs_em)
    return res


def independence_exact_match_baseline(
    pred_df,
    model_name="xgb_classifier_chain",
    mode="default",
    n_boot=2000,
    seed=42,
    out_csv="output/multilabel_independence_baseline.csv",
):
    rng = np.random.default_rng(seed)
    full_cov = pred_df["is_pure_full_coverage"].values == 1
    act = pred_df["active_fault_count"].values
    Y_true = pred_df[TARGET_COLUMNS].values
    Y_pred = pred_df[[f"{model_name}_pred_{mode}_{f}" for f in FAULT_CLASSES]].values
    runs = pred_df["run_id"].values
    groups = [np.where(runs == r)[0] for r in np.unique(runs)]

    pt_stats = _compute_indep_stats(full_cov, act, Y_true, Y_pred)

    boot_obs = {1: [], 2: [], 3: []}
    boot_exp = {1: [], 2: [], 3: []}
    boot_drop = {1: [], 2: [], 3: []}

    for _ in range(n_boot):
        idx = np.concatenate([groups[r] for r in rng.integers(0, len(groups), size=len(groups))])
        fc_b = full_cov[idx]
        act_b = act[idx]
        if not (np.any(fc_b & (act_b == 0)) and np.any(fc_b & (act_b == 1)) and np.any(fc_b & (act_b == 2)) and np.any(fc_b & (act_b == 3))):
            continue
        st_b = _compute_indep_stats(fc_b, act_b, Y_true[idx], Y_pred[idx])
        for k in [1, 2, 3]:
            boot_obs[k].append(st_b[k][0])
            boot_exp[k].append(st_b[k][1])
            boot_drop[k].append(st_b[k][2])

    rows = []
    for label, k in [
        ("Isolated (1 fault)", 1),
        ("Concurrent Pairs (2 faults)", 2),
        ("Concurrent Triples (3 faults)", 3),
    ]:
        obs_pt, exp_pt, drop_pt = pt_stats[k]
        o_lo, o_hi = np.percentile(boot_obs[k], [2.5, 97.5])
        e_lo, e_hi = np.percentile(boot_exp[k], [2.5, 97.5])
        d_lo, d_hi = np.percentile(boot_drop[k], [2.5, 97.5])
        p_gt0 = float(np.clip(np.mean(np.array(boot_drop[k]) <= 0.0), 1.0 / len(boot_drop[k]), 1.0))
        rows.append({
            "regime": label,
            "windows": int(np.sum(full_cov & (act == k))),
            "observed_exact_match": round(obs_pt, 4),
            "obs_ci95": f"[{o_lo:.4f}, {o_hi:.4f}]",
            "independence_expected_exact_match": round(exp_pt, 4),
            "exp_ci95": f"[{e_lo:.4f}, {e_hi:.4f}]",
            "excess_concurrency_drop": round(drop_pt, 4),
            "excess_drop_ci95": f"[{d_lo:+.4f}, {d_hi:+.4f}]",
            "p_excess_gt0": round(p_gt0, 4),
        })

    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    return out


def residual_error_breakdown(
    pred_df,
    model_name="xgb_classifier_chain",
    mode="default",
    out_csv="output/multilabel_error_breakdown.csv",
):
    Y_true = pred_df[TARGET_COLUMNS].values
    Y_pred = pred_df[[f"{model_name}_pred_{mode}_{f}" for f in FAULT_CLASSES]].values
    full_cov = pred_df["is_pure_full_coverage"].values == 1
    act = pred_df["active_fault_count"].values

    int_cols = [f"intensity_{f}" for f in FAULT_CLASSES]
    if all(c in pred_df.columns for c in int_cols):
        F_int = pred_df[int_cols].values
    else:
        F_int = np.repeat(pred_df["mean_active_intensity"].values[:, None], len(FAULT_CLASSES), axis=1)

    fn_mask = (Y_true == 1) & (Y_pred == 0)
    fp_mask = (Y_true == 0) & (Y_pred == 1)

    rows = [
        {"category": "Total label errors (FN + FP)", "count": int(fn_mask.sum() + fp_mask.sum())},
        {"category": "False Negatives (all)", "count": int(fn_mask.sum())},
        {"category": "  FN on full-coverage windows (100 ms)", "count": int(fn_mask[full_cov].sum())},
        {"category": "  FN on partial-overlap edge windows (50-99 ms)", "count": int(fn_mask[~full_cov].sum())},
        {"category": "  FN fault intensity [0.65, 0.80)", "count": int((fn_mask & (F_int >= 0.65) & (F_int < 0.80)).sum())},
        {"category": "  FN fault intensity [0.80, 0.95)", "count": int((fn_mask & (F_int >= 0.80) & (F_int < 0.95)).sum())},
        {"category": "  FN fault intensity [0.95, 1.00]", "count": int((fn_mask & (F_int >= 0.95)).sum())},
        {"category": "False Positives (all)", "count": int(fp_mask.sum())},
        {"category": "  FP on active/edge fault windows", "count": int(fp_mask[act >= 1].sum())},
        {"category": "  FP on 0-fault baseline windows", "count": int(fp_mask[act == 0].sum())},
    ]
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    return out


def rule_vs_ml_error_mechanism(
    pred_df,
    ml_model="xgb_classifier_chain",
    rule_model="stage_threshold_rule",
    mode="default",
    out_csv="output/multilabel_rule_vs_ml_mechanisms.csv",
):
    act = pred_df["active_fault_count"].values
    upstream_map = {
        "cpu_contention": [],
        "pcie_contention": ["cpu_contention"],
        "network_congestion": ["cpu_contention", "pcie_contention"],
        "noisy_neighbour": ["cpu_contention", "pcie_contention", "network_congestion"],
        "ssd_saturation": ["cpu_contention", "pcie_contention", "network_congestion"],
    }

    rows = []
    for f in FAULT_CLASSES:
        yt = pred_df[f"y_{f}"].values
        yp_rule = pred_df[f"{rule_model}_pred_default_{f}"].values
        yp_ml = pred_df[f"{ml_model}_pred_{mode}_{f}"].values

        rule_fp_m = (yt == 0) & (yp_rule == 1)
        rule_fn_m = (yt == 1) & (yp_rule == 0)
        ml_fp_m = (yt == 0) & (yp_ml == 1)
        ml_fn_m = (yt == 1) & (yp_ml == 0)

        up_faults = upstream_map[f]
        if up_faults:
            up_active = np.zeros(len(pred_df), dtype=bool)
            for uf in up_faults:
                up_active |= pred_df[f"y_{uf}"].values == 1
        else:
            up_active = np.zeros(len(pred_df), dtype=bool)

        rows.append({
            "fault": SHORT_NAMES[f],
            "rule_precision": round(float(precision_score(yt, yp_rule, zero_division=0)), 4),
            "ml_precision": round(float(precision_score(yt, yp_ml, zero_division=0)), 4),
            "rule_recall": round(float(recall_score(yt, yp_rule, zero_division=0)), 4),
            "ml_recall": round(float(recall_score(yt, yp_ml, zero_division=0)), 4),
            "rule_f1": round(float(f1_score(yt, yp_rule, zero_division=0)), 4),
            "ml_f1": round(float(f1_score(yt, yp_ml, zero_division=0)), 4),
            "rule_fp": int(rule_fp_m.sum()),
            "ml_fp": int(ml_fp_m.sum()),
            "rule_fn": int(rule_fn_m.sum()),
            "ml_fn": int(ml_fn_m.sum()),
            "rule_fp_upstream_active": int((rule_fp_m & up_active).sum()),
            "rule_fp_other_fault_active": int((rule_fp_m & (act >= 1)).sum()),
            "rule_fp_baseline_0fault": int((rule_fp_m & (act == 0)).sum()),
        })

    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    return out


def run_all_extensions(pred_df):
    print("  [1/5] Running intensity-controlled masking + BH FDR...", flush=True)
    intensity_controlled_masking(pred_df)
    print("  [2/5] Running paired model bootstrap diffs...", flush=True)
    paired_model_diffs(pred_df)
    print("  [3/5] Running independence exact-match baseline...", flush=True)
    independence_exact_match_baseline(pred_df)
    print("  [4/5] Running residual error breakdown...", flush=True)
    residual_error_breakdown(pred_df)
    print("  [5/5] Running Rule vs. ML error mechanism analysis...", flush=True)
    rule_vs_ml_error_mechanism(pred_df)