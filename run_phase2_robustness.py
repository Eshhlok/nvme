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

from pipeline import Pipeline
from random_faults import timed_network, timed_noisy_neighbour, timed_pcie, timed_ssd
from telemetry import sample_queues
from workload import generate_requests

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
    "cpu_contention": "CPU",
    "pcie_contention": "PCIe",
    "network_congestion": "Network",
    "noisy_neighbour": "NoisyNeigh",
    "ssd_saturation": "SSD",
}
TARGET_COLS = [f"y_{f}" for f in FAULT_CLASSES]
STAGE_QUEUE_COLS = [
    "host_cpu_q",
    "host_pcie_q",
    "host_nic_q",
    "network_q",
    "target_nic_q",
    "target_pcie_q",
    "ssd_q",
]
FAULT_PRIMARY_QUEUE = {
    "cpu_contention": ["host_cpu_q_mean"],
    "pcie_contention": ["host_pcie_q_mean"],
    "network_congestion": ["network_q_mean"],
    "noisy_neighbour": ["target_nic_q_mean", "target_pcie_q_mean"],
    "ssd_saturation": ["ssd_q_mean"],
}


def make_xgb():
    return XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )


def fit_stage_rule(X_train_df, Y_train):
    thresholds = {}
    for j, fname in enumerate(FAULT_CLASSES):
        q_cols = FAULT_PRIMARY_QUEUE[fname]
        sig = X_train_df[q_cols].max(axis=1).values
        y_col = Y_train[:, j]
        cand_grid = np.unique(np.quantile(sig, np.linspace(0.05, 0.95, 60)))
        best_thr, best_f1 = 0.01, -1.0
        for thr in cand_grid:
            pred = (sig >= thr).astype(int)
            score = f1_score(y_col, pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_thr = float(thr)
        thresholds[fname] = best_thr
    return thresholds


def predict_stage_rule(X_test_df, thresholds):
    preds = np.zeros((len(X_test_df), len(FAULT_CLASSES)), dtype=int)
    for j, fname in enumerate(FAULT_CLASSES):
        q_cols = FAULT_PRIMARY_QUEUE[fname]
        sig = X_test_df[q_cols].max(axis=1).values
        preds[:, j] = (sig >= thresholds[fname]).astype(int)
    return preds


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
    Y = df[TARGET_COLS].values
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

        # 1. Stage-Threshold Rule
        rule_thr = fit_stage_rule(df.iloc[tr_idx], Y_tr)
        oof_preds["Stage-Threshold Rule (fold-fit)"][te_idx] = predict_stage_rule(df.iloc[te_idx], rule_thr)

        # 2. Latency-Only XGBoost
        lat_clf = MultiOutputClassifier(make_xgb())
        lat_clf.fit(X_l[tr_idx], Y_tr)
        oof_preds["Latency-Only XGBoost (t=0.50)"][te_idx] = np.column_stack(
            [p[:, 1] >= 0.5 for p in lat_clf.predict_proba(X_l[te_idx])]
        ).astype(int)

        # 3. Random Forest
        rf_clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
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

        # 5. XGB Classifier Chain (physical order 0->1->2->3->4)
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
    fold_df.to_csv("output/phase2_5fold_per_fold.csv", index=False)
    return out_df


# ==============================================================================
# EXPERIMENT 2B: Leave-Combination-Out (Zero-Shot Generalization to Unseen Combos)
# ==============================================================================
def experiment_2b_leave_combo_out(df, queue_cols):
    holdout_combos = [
        "cpu_contention+network_congestion",
        "pcie_contention+ssd_saturation",
        "network_congestion+ssd_saturation",
        "cpu_contention+pcie_contention+noisy_neighbour",
    ]

    X_q = df[queue_cols].values
    Y = df[TARGET_COLS].values
    combos = df["combo_label"].values
    full_cov = (df["is_pure_full_coverage"].values == 1)

    rows = []
    for held_combo in holdout_combos:
        train_mask = (combos != held_combo)
        test_mask = (combos == held_combo) & full_cov

        X_tr, Y_tr = X_q[train_mask], Y[train_mask]
        X_te, Y_te = X_q[test_mask], Y[test_mask]

        models = {
            "XGB Binary Relevance (Zero-Shot)": MultiOutputClassifier(make_xgb()),
            "XGB Classifier Chain (Zero-Shot)": ClassifierChain(make_xgb(), order=[0, 1, 2, 3, 4], random_state=42),
        }

        active_idx = [j for j, f in enumerate(FAULT_CLASSES) if f in held_combo.split("+")]
        short_combo = "+".join(SHORT_NAMES[FAULT_CLASSES[j]] for j in active_idx)

        for m_label, clf in models.items():
            clf.fit(X_tr, Y_tr)
            if isinstance(clf, MultiOutputClassifier):
                yp = np.column_stack([p[:, 1] >= 0.5 for p in clf.predict_proba(X_te)]).astype(int)
            else:
                yp = (clf.predict_proba(X_te) >= 0.5).astype(int)

            per_fault_rec = [
                f"{SHORT_NAMES[FAULT_CLASSES[j]]}={recall_score(Y_te[:, j], yp[:, j], zero_division=0):.2f}"
                for j in active_idx
            ]
            rows.append({
                "held_out_combination": short_combo,
                "model": m_label,
                "test_windows": int(np.sum(test_mask)),
                "zero_shot_exact_match": round(accuracy_score(Y_te, yp), 4),
                "zero_shot_micro_f1": round(f1_score(Y_te, yp, average="micro", zero_division=0), 4),
                "zero_shot_hamming": round(hamming_loss(Y_te, yp), 4),
                "component_recalls": ", ".join(per_fault_rec),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv("output/phase2_leave_combo_out.csv", index=False)
    return out_df


# ==============================================================================
# Simulation Helper for Experiments 2C & 2D
# ==============================================================================
def timed_cpu_granular(env, pipeline, duration_ms, num_hogs=4, slice_ms=20.0, intensity=1.0):
    rest_ms = 0.0 if intensity >= 1.0 else slice_ms * (1.0 - intensity) / intensity

    def hog():
        end = env.now + duration_ms
        while env.now < end:
            with pipeline.host_cpu.request() as req:
                yield req
                rem = max(0.0, end - env.now)
                if rem > 0:
                    yield env.timeout(min(slice_ms, rem))
            if rest_ms > 0:
                rem = max(0.0, end - env.now)
                if rem > 0:
                    yield env.timeout(min(rest_ms, rem))

    procs = [env.process(hog()) for _ in range(num_hogs)]
    yield env.all_of(procs)


def extract_63_features_from_queues(q_df, feature_cols, win_ms=100, sim_time=4000):
    rows = []
    meta = []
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
        meta.append((ws, we))
    return np.asarray(rows, dtype=float), meta


# ==============================================================================
# EXPERIMENT 2C: Low-Intensity Sweep (0.25x, 0.50x, 0.75x, 1.00x)
# ==============================================================================
def experiment_2c_intensity_sweep(cc_model, feature_cols):
    intensities = [0.25, 0.50, 0.75, 1.00]
    fault_fns = {
        "cpu_contention": lambda env, p, d, inten: timed_cpu_granular(env, p, d, slice_ms=20.0, intensity=inten),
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
            yt_list, yp_list = [], []
            for _ in range(4):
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
                X_w, _ = extract_63_features_from_queues(q_df, feature_cols, win_ms=100, sim_time=1000)
                preds = (cc_model.predict_proba(X_w) >= 0.50).astype(int)

                y_target = np.array([1 if f in active_faults else 0 for f in FAULT_CLASSES], dtype=int)
                for idx in range(2, 8):
                    yt_list.append(y_target)
                    yp_list.append(preds[idx])

            yt_arr = np.asarray(yt_list)
            yp_arr = np.asarray(yp_list)
            active_idx = [FAULT_CLASSES.index(f) for f in active_faults]
            mean_active_rec = float(np.mean([recall_score(yt_arr[:, j], yp_arr[:, j], zero_division=0) for j in active_idx]))
            rows.append({
                "intensity": inten,
                "regime": regime,
                "scenario": "+".join(SHORT_NAMES[f] for f in active_faults),
                "windows": len(yt_arr),
                "active_fault_recall": round(mean_active_rec, 4),
                "exact_match": round(accuracy_score(yt_arr, yp_arr), 4),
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
                    yield env.process(timed_cpu_granular(env, pipe, 600.0, num_hogs=4, slice_ms=slice_ms, intensity=0.75))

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
                X_w, _ = extract_63_features_from_queues(q_df, feature_cols, win_ms=100, sim_time=1000)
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
    print("PHASE 2B: LEAVE-COMBINATION-OUT ZERO-SHOT GENERALIZATION (t=0.50)")
    print("=" * 95)
    lco_df = experiment_2b_leave_combo_out(df, queue_cols)
    print(lco_df.to_string(index=False))

    print("\n" + "=" * 95)
    print("PHASE 2C: LOW-INTENSITY SENSITIVITY SWEEP (0.25x TO 1.00x, FULL-COVERAGE WINDOWS)")
    print("=" * 95)
    int_df = experiment_2c_intensity_sweep(cc_model, queue_cols)
    piv_int = int_df.pivot(index=["regime", "scenario"], columns="intensity", values="active_fault_recall")
    print(piv_int.to_string())

    print("\n" + "=" * 95)
    print("PHASE 2D: timed_cpu DUTY-CYCLE HOLD GRANULARITY SWEEP (0.75x INTENSITY)")
    print("=" * 95)
    gran_df = experiment_2d_cpu_granularity(cc_model, queue_cols)
    print(gran_df.to_string(index=False))


if __name__ == "__main__":
    main()