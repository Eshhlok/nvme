import os
import random
import joblib
import numpy as np
import pandas as pd
import simpy

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, recall_score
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
from pipeline import Pipeline
from random_faults import timed_cpu, timed_network, timed_noisy_neighbour, timed_pcie, timed_ssd
from telemetry import sample_queues
from workload import generate_requests

os.makedirs("output", exist_ok=True)

STAGE_QUEUE_COLS = [
    "host_cpu_q",
    "host_pcie_q",
    "host_nic_q",
    "network_q",
    "target_nic_q",
    "target_pcie_q",
    "ssd_q",
]


def make_xgb():
    return XGBClassifier(**XGB_PARAMS)


def make_rf():
    return RandomForestClassifier(**RF_PARAMS)


def run_clustered_boot_ci(run_ids, Y_true, Y_pred, n_boot=1500, seed=42):
    groups = [np.where(run_ids == r)[0] for r in np.unique(run_ids)]
    n_runs = len(groups)

    def _stats(yt, yp):
        tp = np.sum((yt == 1) & (yp == 1), axis=0)
        fp = np.sum((yt == 0) & (yp == 1), axis=0)
        fn = np.sum((yt == 1) & (yp == 0), axis=0)
        denom = 2 * tp + fp + fn
        macro = float(np.mean(np.where(denom > 0, (2.0 * tp) / denom, 0.0)))
        micro = float((2.0 * tp.sum()) / denom.sum()) if denom.sum() > 0 else 0.0
        exact = float(np.mean(np.all(yt == yp, axis=1)))
        return macro, micro, exact

    pt_m, pt_mi, pt_ex = _stats(Y_true, Y_pred)
    rng = np.random.default_rng(seed)
    bm, bmi, bex = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([groups[r] for r in rng.integers(0, n_runs, size=n_runs)])
        bm[b], bmi[b], bex[b] = _stats(Y_true[idx], Y_pred[idx])

    return (
        f"{pt_m:.4f} [{np.percentile(bm, 2.5):.4f}, {np.percentile(bm, 97.5):.4f}]",
        f"{pt_mi:.4f} [{np.percentile(bmi, 2.5):.4f}, {np.percentile(bmi, 97.5):.4f}]",
        f"{pt_ex:.4f} [{np.percentile(bex, 2.5):.4f}, {np.percentile(bex, 97.5):.4f}]",
    )


# ==============================================================================
# EXPERIMENT 2A: 5-Fold Run-Grouped Cross-Validation Across All 60 Runs (N=4800)
# ==============================================================================
def experiment_2a_grouped_cv(df, queue_cols, lat_cols):
    gkf = GroupKFold(n_splits=5)
    X_q = df[queue_cols].values
    X_l = df[lat_cols].values
    Y = df[TARGET_COLUMNS].values
    groups = df["run_id"].values

    model_specs = [
        ("Stage-Threshold Rule (fold-fit)", "rule"),
        ("Latency-Only XGBoost (t=0.50)", "lat_xgb"),
        ("Random Forest Multi-Output (t=0.50)", "rf"),
        ("XGB Binary Relevance (t=0.50)", "xgb_br"),
        ("XGB Classifier Chain (t=0.50)", "xgb_cc"),
    ]

    oof_preds = {label: np.zeros_like(Y) for label, _ in model_specs}
    fold_records = []

    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(X_q, Y, groups=groups), start=1):
        Y_tr, Y_te = Y[tr_idx], Y[te_idx]

        # 1. Unified Stage-Threshold Rule
        rule = PerStageThresholdRule().fit(df.iloc[tr_idx], Y_tr)
        oof_preds["Stage-Threshold Rule (fold-fit)"][te_idx] = rule.predict(df.iloc[te_idx])

        # 2. Latency-Only XGBoost
        lat_clf = MultiOutputClassifier(make_xgb())
        lat_clf.fit(X_l[tr_idx], Y_tr)
        oof_preds["Latency-Only XGBoost (t=0.50)"][te_idx] = np.column_stack(
            [p[:, 1] >= 0.5 for p in lat_clf.predict_proba(X_l[te_idx])]
        ).astype(int)

        # 3. Random Forest
        rf_clf = make_rf()
        rf_clf.fit(X_q[tr_idx], Y_tr)
        oof_preds["Random Forest Multi-Output (t=0.50)"][te_idx] = np.column_stack(
            [p[:, 1] >= 0.5 for p in rf_clf.predict_proba(X_q[te_idx])]
        ).astype(int)

        # 4. XGB Binary Relevance
        br_clf = MultiOutputClassifier(make_xgb())
        br_clf.fit(X_q[tr_idx], Y_tr)
        oof_preds["XGB Binary Relevance (t=0.50)"][te_idx] = np.column_stack(
            [p[:, 1] >= 0.5 for p in br_clf.predict_proba(X_q[te_idx])]
        ).astype(int)

        # 5. XGB Classifier Chain (physical pipeline order 0->1->2->3->4)
        cc_clf = ClassifierChain(make_xgb(), order=[0, 1, 2, 3, 4], random_state=42)
        cc_clf.fit(X_q[tr_idx], Y_tr)
        oof_preds["XGB Classifier Chain (t=0.50)"][te_idx] = (cc_clf.predict_proba(X_q[te_idx]) >= 0.5).astype(int)

        for label, _ in model_specs:
            yp_f = oof_preds[label][te_idx]
            fold_records.append({
                "model": label,
                "fold": fold_idx,
                "macro_f1": f1_score(Y_te, yp_f, average="macro", zero_division=0),
                "micro_f1": f1_score(Y_te, yp_f, average="micro", zero_division=0),
                "exact_match": accuracy_score(Y_te, yp_f),
                "hamming_loss": hamming_loss(Y_te, yp_f),
            })

    fold_df = pd.DataFrame(fold_records)
    summary_rows = []
    for label, _ in model_specs:
        sub = fold_df[fold_df["model"] == label]
        m_ci, mi_ci, ex_ci = run_clustered_boot_ci(groups, Y, oof_preds[label])
        summary_rows.append({
            "model": label,
            "cv_macro_f1_mean_sd": f"{sub['macro_f1'].mean():.4f} +/- {sub['macro_f1'].std():.4f}",
            "pooled_macro_f1_95ci": m_ci,
            "pooled_micro_f1_95ci": mi_ci,
            "pooled_exact_match_95ci": ex_ci,
            "pooled_hamming": round(hamming_loss(Y, oof_preds[label]), 4),
        })

    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv("output/phase2_5fold_grouped_cv.csv", index=False)
    out_df.to_csv("output/phase2_cv_summary.csv", index=False)
    fold_df.to_csv("output/phase2_5fold_per_fold.csv", index=False)
    return out_df


# ==============================================================================
# EXPERIMENT 2B: Run-Disjoint Leave-Combination-Out Zero-Shot Generalization
# ==============================================================================
def experiment_2b_leave_combo_out(df, queue_cols):
    holdout_combos = [
        "cpu_contention+network_congestion",
        "pcie_contention+ssd_saturation",
        "network_congestion+ssd_saturation",
        "cpu_contention+pcie_contention+noisy_neighbour",
    ]

    X_q = df[queue_cols].values
    Y = df[TARGET_COLUMNS].values
    combos = df["combo_label"].values
    groups = df["run_id"].values
    full_cov = (df["is_pure_full_coverage"].values == 1)
    gkf = GroupKFold(n_splits=5)

    rows = []
    for held_combo in holdout_combos:
        has_combo = (combos == held_combo)
        active_idx = [j for j, f in enumerate(FAULT_CLASSES) if f in held_combo.split("+")]
        short_combo = "+".join(SHORT_NAMES[FAULT_CLASSES[j]] for j in active_idx)

        for m_label, builder in [
            ("XGB Binary Relevance (Zero-Shot)", lambda: MultiOutputClassifier(make_xgb())),
            ("XGB Classifier Chain (Zero-Shot)", lambda: ClassifierChain(make_xgb(), order=[0, 1, 2, 3, 4], random_state=42)),
        ]:
            yt_all, yp_all = [], []

            # Hold out whole runs in each fold AND drop held_combo windows from train runs
            for tr_idx, te_idx in gkf.split(X_q, Y, groups=groups):
                clean_tr = tr_idx[~has_combo[tr_idx]]
                eval_te = te_idx[has_combo[te_idx] & full_cov[te_idx]]
                if len(eval_te) == 0:
                    continue

                clf = builder()
                clf.fit(X_q[clean_tr], Y[clean_tr])
                if isinstance(clf, MultiOutputClassifier):
                    yp_fold = np.column_stack([p[:, 1] >= 0.5 for p in clf.predict_proba(X_q[eval_te])]).astype(int)
                else:
                    yp_fold = (clf.predict_proba(X_q[eval_te]) >= 0.5).astype(int)

                yt_all.append(Y[eval_te])
                yp_all.append(yp_fold)

            Y_te = np.vstack(yt_all)
            yp = np.vstack(yp_all)
            per_fault_rec = [
                f"{SHORT_NAMES[FAULT_CLASSES[j]]}={recall_score(Y_te[:, j], yp[:, j], zero_division=0):.2f}"
                for j in active_idx
            ]
            rows.append({
                "held_out_combination": short_combo,
                "model": m_label,
                "test_windows": int(len(Y_te)),
                "zero_shot_exact_match": round(accuracy_score(Y_te, yp), 4),
                "zero_shot_micro_f1": round(f1_score(Y_te, yp, average="micro", zero_division=0), 4),
                "zero_shot_hamming": round(hamming_loss(Y_te, yp), 4),
                "component_recalls": ", ".join(per_fault_rec),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv("output/phase2_leave_combo_out.csv", index=False)
    return out_df


# ==============================================================================
# Feature Extraction Helper for Simulations (Experiments 2C & 2D)
# ==============================================================================
def extract_63_features_from_queues(q_df, feature_cols, win_ms=100, sim_time=1000):
    rows = []
    for ws in range(0, sim_time, win_ms):
        we = ws + win_ms
        sub = q_df[(q_df["time"] >= ws) & (q_df["time"] < we)]
        fdict = {}
        for col in STAGE_QUEUE_COLS:
            arr = sub[col].values.astype(float)
            mean_v = float(np.mean(arr))
            nz = arr > 0
            max_run, cur_run = 0, 0
            for flag in nz:
                if flag:
                    cur_run += 1
                    if cur_run > max_run:
                        max_run = cur_run
                else:
                    cur_run = 0
            fdict[f"{col}_mean"] = mean_v
            fdict[f"{col}_max"] = float(np.max(arr))
            fdict[f"{col}_std"] = float(np.std(arr))
            fdict[f"{col}_nonzero"] = float(np.mean(nz))
            fdict[f"{col}_p95"] = float(np.percentile(arr, 95))
            fdict[f"{col}_p99"] = float(np.percentile(arr, 99))
            fdict[f"{col}_max_nonzero_run"] = float(max_run)
            fdict[f"{col}_transitions"] = float(np.sum(np.diff(arr) != 0)) if len(arr) > 1 else 0.0
            fdict[f"{col}_above_mean"] = float(np.mean(arr > mean_v))
        rows.append([fdict[c] for c in feature_cols])
    return np.asarray(rows, dtype=float)


def _cell_boot_ci(seed_ids, yt_arr, yp_arr, active_idx, n_boot=1500, rng_seed=42):
    groups = [np.where(seed_ids == s)[0] for s in np.unique(seed_ids)]
    n_g = len(groups)

    def _metrics(yt, yp):
        rec = float(np.mean([recall_score(yt[:, j], yp[:, j], zero_division=0) for j in active_idx]))
        em = float(accuracy_score(yt, yp))
        return rec, em

    pt_r, pt_e = _metrics(yt_arr, yp_arr)
    rng = np.random.default_rng(rng_seed)
    br, be = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([groups[g] for g in rng.integers(0, n_g, size=n_g)])
        br[b], be[b] = _metrics(yt_arr[idx], yp_arr[idx])
    return (
        pt_r,
        f"{pt_r:.4f} [{np.percentile(br, 2.5):.4f}, {np.percentile(br, 97.5):.4f}]",
        pt_e,
        f"{pt_e:.4f} [{np.percentile(be, 2.5):.4f}, {np.percentile(be, 97.5):.4f}]",
    )


# ==============================================================================
# EXPERIMENT 2C: Intensity Sweep (0.25x to 1.00x) with 95% Bootstrap CIs
# ==============================================================================
def experiment_2c_intensity_sweep(cc_model, feature_cols):
    intensities = [0.25, 0.50, 0.75, 1.00]
    fault_fns = {
        "cpu_contention": lambda env, p, d, inten: timed_cpu(env, p, d, slice_ms=20.0, intensity=inten),
        "pcie_contention": lambda env, p, d, inten: timed_pcie(env, p, d, intensity=inten),
        "network_congestion": lambda env, p, d, inten: timed_network(env, p, d, intensity=inten),
        "noisy_neighbour": lambda env, p, d, inten: timed_noisy_neighbour(env, p, d, intensity=inten),
        "ssd_saturation": lambda env, p, d, inten: timed_ssd(env, p, d, intensity=inten),
    }
    scenarios = [
        ("Isolated", ["cpu_contention"]),
        ("Isolated", ["pcie_contention"]),
        ("Isolated", ["network_congestion"]),
        ("Isolated", ["noisy_neighbour"]),
        ("Isolated", ["ssd_saturation"]),
        ("Concurrent Pair", ["cpu_contention", "network_congestion"]),
        ("Concurrent Pair", ["pcie_contention", "ssd_saturation"]),
        ("Concurrent Pair", ["network_congestion", "ssd_saturation"]),
    ]

    rows = []
    seed_counter = 9000
    for inten in intensities:
        for regime, active_faults in scenarios:
            yt_list, yp_list, s_list = [], [], []
            for s_idx in range(6):  # 6 seeds * 6 windows = 36 full-coverage windows per cell
                seed_counter += 1
                random.seed(seed_counter)
                env = simpy.Environment()
                pipe = Pipeline(env)
                q_log, l_log = [], []
                env.process(generate_requests(env, pipe, l_log, rate_per_sec=50))
                env.process(sample_queues(env, pipe, q_log))

                def launch(fn, start_t, dur_t):
                    yield env.timeout(start_t)
                    yield env.process(fn(env, pipe, dur_t, inten))

                for fname in active_faults:
                    env.process(launch(fault_fns[fname], 200.0, 600.0))

                env.run(until=1000.0)
                q_df = pd.DataFrame(q_log)
                X_w = extract_63_features_from_queues(q_df, feature_cols, win_ms=100, sim_time=1000)
                preds = (cc_model.predict_proba(X_w) >= 0.50).astype(int)

                y_target = np.array([1 if f in active_faults else 0 for f in FAULT_CLASSES], dtype=int)
                for idx in range(2, 8):
                    yt_list.append(y_target)
                    yp_list.append(preds[idx])
                    s_list.append(s_idx)

            yt_arr = np.asarray(yt_list)
            yp_arr = np.asarray(yp_list)
            s_arr = np.asarray(s_list)
            active_idx = [FAULT_CLASSES.index(f) for f in active_faults]
            pt_r, r_ci, pt_e, e_ci = _cell_boot_ci(s_arr, yt_arr, yp_arr, active_idx)
            rows.append({
                "intensity": inten,
                "regime": regime,
                "scenario": "+".join(SHORT_NAMES[f] for f in active_faults),
                "windows": len(yt_arr),
                "active_fault_recall": round(pt_r, 4),
                "recall_95ci": r_ci,
                "exact_match": round(pt_e, 4),
                "exact_match_95ci": e_ci,
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv("output/phase2_intensity_sweep.csv", index=False)
    return out_df


# ==============================================================================
# EXPERIMENT 2D: timed_cpu Duty-Cycle Hold Granularity Sweep (at 0.75x Intensity)
# ==============================================================================
def experiment_2d_cpu_granularity(cc_model, feature_cols):
    slices_ms = [2.0, 5.0, 10.0, 20.0]
    rows = []
    seed_counter = 9500

    for slice_ms in slices_ms:
        for mode_label, active_faults in [
            ("Isolated CPU (0.75x)", ["cpu_contention"]),
            ("CPU (0.75x) + Network (1.0x)", ["cpu_contention", "network_congestion"]),
            ("CPU (0.75x) + SSD (1.0x)", ["cpu_contention", "ssd_saturation"]),
        ]:
            yt_list, yp_list = [], []
            for _ in range(8):
                seed_counter += 1
                random.seed(seed_counter)
                env = simpy.Environment()
                pipe = Pipeline(env)
                q_log, l_log = [], []
                env.process(generate_requests(env, pipe, l_log, rate_per_sec=50))
                env.process(sample_queues(env, pipe, q_log))

                def launch_cpu():
                    yield env.timeout(200.0)
                    yield env.process(timed_cpu(env, pipe, 600.0, num_hogs=4, slice_ms=slice_ms, intensity=0.75))

                env.process(launch_cpu())
                if "network_congestion" in active_faults:
                    def launch_net():
                        yield env.timeout(200.0)
                        yield env.process(timed_network(env, pipe, 600.0, intensity=1.0))
                    env.process(launch_net())
                if "ssd_saturation" in active_faults:
                    def launch_ssd():
                        yield env.timeout(200.0)
                        yield env.process(timed_ssd(env, pipe, 600.0, intensity=1.0))
                    env.process(launch_ssd())

                env.run(until=1000.0)
                q_df = pd.DataFrame(q_log)
                X_w = extract_63_features_from_queues(q_df, feature_cols, win_ms=100, sim_time=1000)
                preds = (cc_model.predict_proba(X_w) >= 0.50).astype(int)

                y_target = np.array([1 if f in active_faults else 0 for f in FAULT_CLASSES], dtype=int)
                for idx in range(2, 8):
                    yt_list.append(y_target)
                    yp_list.append(preds[idx])

            yt_arr = np.asarray(yt_list)
            yp_arr = np.asarray(yp_list)
            cpu_rec = float(recall_score(yt_arr[:, 0], yp_arr[:, 0], zero_division=0))
            partner_rec = np.nan
            if "network_congestion" in active_faults:
                partner_rec = float(recall_score(yt_arr[:, 2], yp_arr[:, 2], zero_division=0))
            elif "ssd_saturation" in active_faults:
                partner_rec = float(recall_score(yt_arr[:, 4], yp_arr[:, 4], zero_division=0))

            rows.append({
                "cpu_hold_slice_ms": slice_ms,
                "scenario": mode_label,
                "windows": len(yt_arr),
                "cpu_recall": round(cpu_rec, 4),
                "downstream_partner_recall": round(partner_rec, 4) if not np.isnan(partner_rec) else np.nan,
                "exact_match": round(accuracy_score(yt_arr, yp_arr), 4),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv("output/phase2_cpu_granularity.csv", index=False)
    return out_df


def main():
    df = pd.read_csv("output/multilabel_fault_features.csv")
    artifacts = joblib.load("output/multilabel_models.joblib")
    cc_bundle = artifacts["xgb_classifier_chain"]
    queue_cols = cc_bundle["feature_columns"]
    lat_cols = artifacts["latency_xgb"]["feature_columns"]
    cc_model = cc_bundle["model"]

    print("=" * 95)
    print("PHASE 2A: 5-FOLD RUN-GROUPED CROSS-VALIDATION ACROSS ALL 60 RUNS (N=4,800 WINDOWS)")
    print("=" * 95)
    cv_df = experiment_2a_grouped_cv(df, queue_cols, lat_cols)
    print(cv_df.to_string(index=False))

    print("\n" + "=" * 95)
    print("PHASE 2B: RUN-DISJOINT LEAVE-COMBINATION-OUT ZERO-SHOT GENERALIZATION (t=0.50)")
    print("=" * 95)
    lco_df = experiment_2b_leave_combo_out(df, queue_cols)
    print(lco_df.to_string(index=False))

    print("\n" + "=" * 95)
    print("PHASE 2C: INTENSITY SENSITIVITY SWEEP (0.25x TO 1.00x) WITH 95% BOOTSTRAP CIs")
    print("=" * 95)
    int_df = experiment_2c_intensity_sweep(cc_model, queue_cols)
    piv_int = int_df.pivot(index=["regime", "scenario"], columns="intensity", values="recall_95ci")
    print(piv_int.to_string())

    print("\n" + "=" * 95)
    print("PHASE 2D: timed_cpu DUTY-CYCLE HOLD GRANULARITY SWEEP (0.75x INTENSITY)")
    print("=" * 95)
    gran_df = experiment_2d_cpu_granularity(cc_model, queue_cols)
    print(gran_df.to_string(index=False))


if __name__ == "__main__":
    main()