import os
import random
import joblib
import numpy as np
import pandas as pd
import simpy
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from xgboost import XGBClassifier

from common import (
    FAULT_CLASSES,
    RF_PARAMS,
    SHORT_NAMES,
    TARGET_COLUMNS,
    XGB_PARAMS,
    PerStageThresholdRule,
)
from eval_extensions import (
    independence_exact_match_baseline,
    intensity_controlled_masking,
    paired_model_diffs,
    rule_vs_ml_error_mechanism,
)
from pipeline import Pipeline
from random_faults import (
    timed_cpu,
    timed_network,
    timed_noisy_neighbour,
    timed_pcie,
    timed_ssd,
)
from telemetry import sample_queues
from workload import generate_requests

os.makedirs("output", exist_ok=True)
DATASET_FILE = "output/multilabel_fault_features.csv"
MODEL_BUNDLE = "output/multilabel_models.joblib"

FAULT_FN_MAP = {
    "cpu_contention": timed_cpu,
    "pcie_contention": timed_pcie,
    "network_congestion": timed_network,
    "noisy_neighbour": timed_noisy_neighbour,
    "ssd_saturation": timed_ssd,
}

QUEUE_STAGES = [
    "host_cpu_q",
    "host_pcie_q",
    "host_nic_q",
    "network_q",
    "target_nic_q",
    "target_pcie_q",
    "ssd_q",
]


def _longest_nonzero_run(arr):
    max_r, cur = 0, 0
    for v in arr:
        if v > 0:
            cur += 1
            if cur > max_r:
                max_r = cur
        else:
            cur = 0
    return float(max_r)


def extract_window_features_from_queues(q_df, sim_time_ms=2000, window_ms=100):
    rows = []
    for ws in range(0, sim_time_ms, window_ms):
        we = ws + window_ms
        sub = q_df[(q_df["time"] >= ws) & (q_df["time"] < we)]
        feat = {"window_start": ws, "window_end": we}
        for stg in QUEUE_STAGES:
            vals = sub[stg].values.astype(float) if len(sub) > 0 else np.zeros(window_ms)
            mean_v = float(np.mean(vals))
            feat[f"{stg}_mean"] = mean_v
            feat[f"{stg}_max"] = float(np.max(vals))
            feat[f"{stg}_std"] = float(np.std(vals))
            feat[f"{stg}_nonzero"] = float(np.mean(vals > 0))
            feat[f"{stg}_p95"] = float(np.percentile(vals, 95))
            feat[f"{stg}_p99"] = float(np.percentile(vals, 99))
            feat[f"{stg}_max_nonzero_run"] = _longest_nonzero_run(vals)
            feat[f"{stg}_transitions"] = float(np.sum(np.diff(vals) != 0)) if len(vals) > 1 else 0.0
            feat[f"{stg}_above_mean"] = float(np.mean(vals > mean_v))
        rows.append(feat)
    return pd.DataFrame(rows)


def run_5fold_grouped_cv(df, queue_cols):
    print("\n" + "=" * 88)
    print("PHASE 2A: 5-FOLD RUN-GROUPED CROSS-VALIDATION (ALL 60 RUNS, N=4,800)")
    print("=" * 88)

    X = df[queue_cols]
    Y = df[TARGET_COLUMNS].values
    groups = df["run_id"].values
    gkf = GroupKFold(n_splits=5)

    oof_preds = {
        "stage_threshold_rule": np.zeros_like(Y),
        "rf_multilabel": np.zeros_like(Y),
        "xgb_binary_relevance": np.zeros_like(Y),
        "xgb_classifier_chain": np.zeros_like(Y),
    }
    fold_rows = []

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X, Y, groups), start=1):
        tr_df = df.iloc[tr_idx]
        X_tr, Y_tr = X.iloc[tr_idx], Y[tr_idx]
        X_te, Y_te = X.iloc[te_idx], Y[te_idx]

        rule = PerStageThresholdRule().fit(tr_df, Y_tr)
        rf = MultiOutputClassifier(RandomForestClassifier(**RF_PARAMS)).fit(X_tr, Y_tr)
        br = MultiOutputClassifier(XGBClassifier(**XGB_PARAMS)).fit(X_tr, Y_tr)
        cc = ClassifierChain(XGBClassifier(**XGB_PARAMS), order=[0, 1, 2, 3, 4], random_state=42).fit(X_tr, Y_tr)

        preds = {
            "stage_threshold_rule": rule.predict(df.iloc[te_idx]),
            "rf_multilabel": rf.predict(X_te),
            "xgb_binary_relevance": br.predict(X_te),
            "xgb_classifier_chain": cc.predict(X_te),
        }

        for m_key, yp in preds.items():
            oof_preds[m_key][te_idx] = yp
            fold_rows.append({
                "fold": fold,
                "model": m_key,
                "macro_f1": round(float(f1_score(Y_te, yp, average="macro", zero_division=0)), 4),
                "micro_f1": round(float(f1_score(Y_te, yp, average="micro", zero_division=0)), 4),
                "exact_match": round(float(accuracy_score(Y_te, yp)), 4),
                "hamming_loss": round(float(hamming_loss(Y_te, yp)), 4),
            })

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv("output/phase2_grouped_cv_results.csv", index=False)

    # Save full 60-run OOF predictions + metadata
    meta_cols = [
        "run_id", "window_start", "window_end", "regime",
        "active_fault_count", "combo_label", "is_pure_full_coverage",
        "mean_active_intensity",
    ]
    for f in FAULT_CLASSES:
        meta_cols.extend([f"y_{f}", f"overlap_ms_{f}", f"is_full_coverage_{f}", f"intensity_{f}"])
    meta_cols = [c for c in meta_cols if c in df.columns]

    oof_df = df[meta_cols].copy()
    for m_key, yp_mat in oof_preds.items():
        for j, f in enumerate(FAULT_CLASSES):
            oof_df[f"{m_key}_pred_default_{f}"] = yp_mat[:, j]

    oof_df.to_csv("output/phase2_cv_oof_predictions.csv", index=False)

    # Pooled 60-run analyses (masking, independence baseline, paired diffs, rule vs ML mechanisms)
    cv_mask = intensity_controlled_masking(
        oof_df,
        model_name="xgb_classifier_chain",
        mode="default",
        out_csv="output/phase2_cv_masking_bh_controlled.csv",
    )
    cv_indep = independence_exact_match_baseline(
        oof_df,
        model_name="xgb_classifier_chain",
        mode="default",
        out_csv="output/phase2_cv_independence_baseline.csv",
    )
    paired_model_diffs(oof_df, out_csv="output/phase2_cv_paired_model_diffs.csv")
    rule_vs_ml_error_mechanism(oof_df, out_csv="output/phase2_cv_rule_vs_ml_mechanisms.csv")

    print(fold_df.groupby("model")[["macro_f1", "micro_f1", "exact_match", "hamming_loss"]].agg(["mean", "std"]).round(4))
    print("\n--- Pooled 60-Run OOF Independence Baseline ---")
    print(cv_indep.to_string(index=False))
    print("\n--- Pooled 60-Run OOF Masking (Top Drops by Delta Recall) ---")
    print(cv_mask.head(6)[["target_fault", "partner_fault", "n_with", "recall_with", "recall_without", "delta_recall", "q_bh_1sided_int_ctrl", "q_bh_2sided_int_ctrl"]].to_string(index=False))


def run_leave_combination_out(df, queue_cols):
    print("\n" + "=" * 88)
    print("PHASE 2B: RUN-DISJOINT LEAVE-COMBINATION-OUT (INCLUDING RULE BASELINE)")
    print("=" * 88)

    target_combos = [
        ("CPU + Network", ["cpu_contention", "network_congestion"]),
        ("Network + SSD", ["network_congestion", "ssd_saturation"]),
        ("PCIe + SSD", ["pcie_contention", "ssd_saturation"]),
        ("CPU + PCIe + NoisyNeigh", ["cpu_contention", "pcie_contention", "noisy_neighbour"]),
    ]

    groups = df["run_id"].values
    Y_all = df[TARGET_COLUMNS].values
    gkf = GroupKFold(n_splits=5)
    rows = []

    for label, faults in target_combos:
        # Exact combination match mask (full-coverage windows of this combination)
        is_combo = np.ones(len(df), dtype=bool)
        for f in FAULT_CLASSES:
            if f in faults:
                is_combo &= df[f"y_{f}"].values == 1
            else:
                is_combo &= df[f"y_{f}"].values == 0

        # Also identify any window containing the held-out subset to strip from training runs
        contains_subset = np.ones(len(df), dtype=bool)
        for f in faults:
            contains_subset &= df[f"y_{f}"].values == 1

        oof_preds = {
            "Stage-Threshold Rule": [],
            "Random Forest": [],
            "XGB Binary Relevance": [],
            "XGB Classifier Chain": [],
        }
        eval_y = []

        for tr_idx, te_idx in gkf.split(df, Y_all, groups):
            # Clean training: only training runs, AND drop any window containing the held-out combination
            clean_tr = tr_idx[~contains_subset[tr_idx]]
            eval_te = te_idx[is_combo[te_idx] & (df.iloc[te_idx]["is_pure_full_coverage"].values == 1)]
            if len(eval_te) == 0:
                continue

            tr_df = df.iloc[clean_tr]
            X_tr, Y_tr = tr_df[queue_cols], Y_all[clean_tr]
            te_df = df.iloc[eval_te]
            X_te, Y_te = te_df[queue_cols], Y_all[eval_te]

            rule = PerStageThresholdRule().fit(tr_df, Y_tr)
            rf = MultiOutputClassifier(RandomForestClassifier(**RF_PARAMS)).fit(X_tr, Y_tr)
            br = MultiOutputClassifier(XGBClassifier(**XGB_PARAMS)).fit(X_tr, Y_tr)
            cc = ClassifierChain(XGBClassifier(**XGB_PARAMS), order=[0, 1, 2, 3, 4], random_state=42).fit(X_tr, Y_tr)

            oof_preds["Stage-Threshold Rule"].append(rule.predict(te_df))
            oof_preds["Random Forest"].append(rf.predict(X_te))
            oof_preds["XGB Binary Relevance"].append(br.predict(X_te))
            oof_preds["XGB Classifier Chain"].append(cc.predict(X_te))
            eval_y.append(Y_te)

        Y_eval = np.vstack(eval_y)
        for m_name, pred_list in oof_preds.items():
            Y_hat = np.vstack(pred_list)
            em = float(accuracy_score(Y_eval, Y_hat))
            mif1 = float(f1_score(Y_eval, Y_hat, average="micro", zero_division=0))
            per_rec = {
                SHORT_NAMES[f]: round(float(recall_score(Y_eval[:, FAULT_CLASSES.index(f)], Y_hat[:, FAULT_CLASSES.index(f)], zero_division=0)), 4)
                for f in faults
            }
            rows.append({
                "held_out_combination": label,
                "model": m_name,
                "eval_windows": len(Y_eval),
                "micro_f1": round(mif1, 4),
                "exact_match": round(em, 4),
                "component_recalls": str(per_rec),
            })

    out = pd.DataFrame(rows)
    out.to_csv("output/phase2_leave_combination_out.csv", index=False)
    print(out.to_string(index=False))


def run_intensity_sweep(cc_model, queue_cols):
    print("\n" + "=" * 88)
    print("PHASE 2C: INTENSITY SWEEP (0.25x - 1.00x) WITH SEED-CLUSTERED 95% CIs")
    print("=" * 88)

    intensities = [0.25, 0.50, 0.75, 1.00]
    seeds = [5001, 5002, 5003, 5004, 5005, 5006]
    rows = []

    for fault in FAULT_CLASSES:
        j = FAULT_CLASSES.index(fault)
        fn = FAULT_FN_MAP[fault]
        for inten in intensities:
            seed_recs, seed_ems = [], []
            total_wins = 0
            for s in seeds:
                random.seed(s)
                np.random.seed(s)
                env = simpy.Environment()
                pipe = Pipeline(env)
                lat, queues = [], []
                env.process(generate_requests(env, pipe, lat, rate_per_sec=50))
                env.process(sample_queues(env, pipe, queues, interval_ms=1))

                def _run_fault(e=env, p=pipe, f_fn=fn, iv=inten):
                    yield e.timeout(400)
                    yield e.process(f_fn(e, p, 800, intensity=iv))

                env.process(_run_fault())
                env.run(until=1600)

                q_df = pd.DataFrame(queues)
                feat_df = extract_window_features_from_queues(q_df, sim_time_ms=1600, window_ms=100)
                active_df = feat_df[(feat_df["window_start"] >= 500) & (feat_df["window_end"] <= 1100)]
                yp = cc_model.predict(active_df[queue_cols])
                yt = np.zeros_like(yp)
                yt[:, j] = 1

                seed_recs.append(float(np.mean(yp[:, j])))
                seed_ems.append(float(np.mean(np.all(yp == yt, axis=1))))
                total_wins += len(active_df)

            rng = np.random.default_rng(42)
            b_rec = [np.mean(rng.choice(seed_recs, size=len(seeds), replace=True)) for _ in range(1000)]
            b_em = [np.mean(rng.choice(seed_ems, size=len(seeds), replace=True)) for _ in range(1000)]

            rows.append({
                "fault": SHORT_NAMES[fault],
                "intensity": inten,
                "windows": total_wins,
                "recall": round(float(np.mean(seed_recs)), 4),
                "recall_95ci": f"[{np.percentile(b_rec, 2.5):.4f}, {np.percentile(b_rec, 97.5):.4f}]",
                "exact_match": round(float(np.mean(seed_ems)), 4),
                "exact_match_95ci": f"[{np.percentile(b_em, 2.5):.4f}, {np.percentile(b_em, 97.5):.4f}]",
            })

    out = pd.DataFrame(rows)
    out.to_csv("output/phase2_intensity_sweep.csv", index=False)
    print(out.to_string(index=False))


def run_cpu_slice_sweep(cc_model, queue_cols):
    print("\n" + "=" * 88)
    print("PHASE 2G: timed_cpu DUTY-CYCLE HOLD GRANULARITY SWEEP (0.75x INTENSITY)")
    print("=" * 88)

    slices = [2.0, 5.0, 10.0, 20.0]
    seeds = [6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008]
    scenarios = [
        ("Isolated CPU (0.75x)", None),
        ("CPU (0.75x) + Network (1.0x)", "network_congestion"),
        ("CPU (0.75x) + SSD (1.0x)", "ssd_saturation"),
    ]
    rows = []

    for sl in slices:
        for sc_name, partner in scenarios:
            cpu_recs, pt_recs, ems = [], [], []
            total_w = 0
            for s in seeds:
                random.seed(s)
                np.random.seed(s)
                env = simpy.Environment()
                pipe = Pipeline(env)
                lat, queues = [], []
                env.process(generate_requests(env, pipe, lat, rate_per_sec=50))
                env.process(sample_queues(env, pipe, queues, interval_ms=1))

                def _inj(e=env, p=pipe, slice_v=sl, pt=partner):
                    yield e.timeout(400)
                    procs = [e.process(timed_cpu(e, p, 800, slice_ms=slice_v, intensity=0.75))]
                    if pt is not None:
                        procs.append(e.process(FAULT_FN_MAP[pt](e, p, 800, intensity=1.0)))
                    yield e.all_of(procs)

                env.process(_inj())
                env.run(until=1600)

                q_df = pd.DataFrame(queues)
                feat_df = extract_window_features_from_queues(q_df, sim_time_ms=1600, window_ms=100)
                active_df = feat_df[(feat_df["window_start"] >= 500) & (feat_df["window_end"] <= 1100)]
                yp = cc_model.predict(active_df[queue_cols])
                yt = np.zeros_like(yp)
                yt[:, 0] = 1
                if partner is not None:
                    yt[:, FAULT_CLASSES.index(partner)] = 1

                cpu_recs.append(float(np.mean(yp[:, 0])))
                if partner is not None:
                    pt_recs.append(float(np.mean(yp[:, FAULT_CLASSES.index(partner)])))
                ems.append(float(np.mean(np.all(yp == yt, axis=1))))
                total_w += len(active_df)

            rows.append({
                "cpu_hold_slice_ms": sl,
                "scenario": sc_name,
                "windows": total_w,
                "cpu_recall": round(float(np.mean(cpu_recs)), 4),
                "downstream_partner_recall": round(float(np.mean(pt_recs)), 4) if pt_recs else np.nan,
                "exact_match": round(float(np.mean(ems)), 4),
            })

    out = pd.DataFrame(rows)
    out.to_csv("output/phase2_cpu_granularity.csv", index=False)
    print(out.to_string(index=False))


def main():
    df = pd.read_csv(DATASET_FILE)
    bundle = joblib.load(MODEL_BUNDLE)
    cc_model = bundle["xgb_classifier_chain"]["model"]
    queue_cols = bundle["xgb_classifier_chain"]["feature_columns"]

    run_5fold_grouped_cv(df, queue_cols)
    run_leave_combination_out(df, queue_cols)
    run_intensity_sweep(cc_model, queue_cols)
    run_cpu_slice_sweep(cc_model, queue_cols)
    print("\nPhase 2 robustness outputs saved to output/.")


if __name__ == "__main__":
    main()
