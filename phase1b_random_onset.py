import random
import simpy
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

from pipeline import Pipeline
from workload import generate_requests
from telemetry import sample_queues
from random_faults import (
    timed_cpu,
    timed_pcie,
    timed_ssd,
    timed_network,
    timed_noisy_neighbour,
)

NUM_RUNS = 30
SIM_TIME = 5000
FAULT_DURATION = 600
WORKLOAD_RATE = 50
BASE_SEED = 2000  # distinct seed block from aligned dataset (1001..1030)
WINDOW_SIZE = 100
MIN_OVERLAP = 0.50

FAULTS = [
    ("cpu_contention", timed_cpu),
    ("pcie_contention", timed_pcie),
    ("ssd_saturation", timed_ssd),
    ("network_congestion", timed_network),
    ("noisy_neighbour", timed_noisy_neighbour),
]

QUEUE_COLS = [
    "host_cpu_q",
    "host_pcie_q",
    "host_nic_q",
    "network_q",
    "target_nic_q",
    "target_pcie_q",
    "ssd_q",
]

def max_consecutive_nonzero(values):
    max_run = current_run = 0
    for v in values:
        if v > 0:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 0
    return max_run

def simulate_random_onset_runs():
    all_q, all_gt = [], []
    for i in range(NUM_RUNS):
        run_id = i + 1
        random.seed(BASE_SEED + run_id)
        env = simpy.Environment()
        pipeline = Pipeline(env)
        tel_lat, tel_q, gt = [], [], []

        env.process(generate_requests(env, pipeline, tel_lat, rate_per_sec=WORKLOAD_RATE))
        env.process(sample_queues(env, pipeline, tel_q))

        faults = FAULTS.copy()
        random.shuffle(faults)

        def inject():
            for fname, ffunc in faults:
                jittered_gap = random.uniform(50.0, 150.0)
                yield env.timeout(jittered_gap)
                st = env.now
                yield env.process(ffunc(env, pipeline, FAULT_DURATION))
                et = env.now
                gt.append({"run_id": run_id, "start_time": st, "end_time": et, "fault": fname})

        env.process(inject())
        env.run(until=SIM_TIME)

        q_df = pd.DataFrame(tel_q)
        q_df["run_id"] = run_id
        all_q.append(q_df)
        all_gt.extend(gt)

    return pd.concat(all_q, ignore_index=True), pd.DataFrame(all_gt)

def extract_features(queues_df, gt_df):
    rows = []
    for run_id in sorted(queues_df["run_id"].unique()):
        rq = queues_df[queues_df["run_id"] == run_id]
        rgt = gt_df[gt_df["run_id"] == run_id]
        for ws in np.arange(0, rq["time"].max(), WINDOW_SIZE):
            we = ws + WINDOW_SIZE
            qw = rq[(rq["time"] >= ws) & (rq["time"] < we)]
            if qw.empty:
                continue
            row = {"run_id": run_id, "window_start": ws, "window_end": we}
            for q in QUEUE_COLS:
                vals = qw[q].values
                m = np.mean(vals)
                row[f"{q}_mean"] = m
                row[f"{q}_max"] = np.max(vals)
                row[f"{q}_std"] = np.std(vals)
                row[f"{q}_nonzero"] = np.mean(vals > 0)
                row[f"{q}_p95"] = np.percentile(vals, 95)
                row[f"{q}_p99"] = np.percentile(vals, 99)
                row[f"{q}_max_nonzero_run"] = max_consecutive_nonzero(vals)
                row[f"{q}_transitions"] = int(np.sum(np.diff(vals) != 0)) if len(vals) > 1 else 0
                row[f"{q}_above_mean"] = np.mean(vals > m)

            label = "baseline"
            max_ov = 0.0
            for _, f in rgt.iterrows():
                ov = max(0.0, min(we, f["end_time"]) - max(ws, f["start_time"])) / WINDOW_SIZE
                if ov >= MIN_OVERLAP:
                    label = f["fault"]
                    max_ov = ov
                    break
            row["label"] = label
            row["overlap_frac"] = max_ov
            rows.append(row)
    return pd.DataFrame(rows)

def bootstrap_ci(y_true, y_pred, groups, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    runs = np.sort(np.unique(groups))
    r2i = {r: np.where(groups == r)[0] for r in runs}
    acc_b, f1_b = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([r2i[r] for r in rng.choice(runs, size=len(runs), replace=True)])
        acc_b[b] = 100.0 * accuracy_score(y_true[idx], y_pred[idx])
        f1_b[b] = 100.0 * f1_score(y_true[idx], y_pred[idx], average="macro")
    return (
        f"{100*accuracy_score(y_true, y_pred):.1f} [{np.percentile(acc_b, 2.5):.1f}, {np.percentile(acc_b, 97.5):.1f}]",
        f"{100*f1_score(y_true, y_pred, average='macro'):.1f} [{np.percentile(f1_b, 2.5):.1f}, {np.percentile(f1_b, 97.5):.1f}]",
    )

if __name__ == "__main__":
    print("Simulating 30 runs with Uniform[50, 150) ms inter-fault onset jitter...")
    q_rand, gt_rand = simulate_random_onset_runs()
    phases = gt_rand["start_time"].values % 100.0
    print(f"Onset phase (start_time mod 100 ms): min={phases.min():.2f}, mean={phases.mean():.2f}, max={phases.max():.2f}, std={phases.std():.2f}")

    df_rand = extract_features(q_rand, gt_rand)
    df_rand.to_csv("output/random_onset_features.csv", index=False)

    fcols = [c for c in df_rand.columns if "_q_" in c]
    classes = sorted(df_rand["label"].unique())
    l2i = {c: i for i, c in enumerate(classes)}
    y_rand = df_rand["label"].map(l2i).values
    g_rand = df_rand["run_id"].values
    X_rand = df_rand[fcols].values

    # 1. Cross-regime: Train on aligned dataset, test on random-onset dataset
    df_aligned = pd.read_csv("output/overlap_fault_features.csv")
    X_al = df_aligned[fcols].values
    y_al = df_aligned["label"].map(l2i).values

    xgb_cross = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
    xgb_cross.fit(X_al, y_al)
    pred_cross = xgb_cross.predict(X_rand)
    acc_c, f1_c = bootstrap_ci(y_rand, pred_cross, g_rand)

    # 2. In-regime 5-fold GroupKFold CV on random-onset dataset
    gkf = GroupKFold(n_splits=5)
    oof_rf = np.zeros(len(df_rand), dtype=int)
    oof_xgb = np.zeros(len(df_rand), dtype=int)
    for tr, te in gkf.split(X_rand, y_rand, g_rand):
        rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1)
        rf.fit(X_rand[tr], y_rand[tr])
        oof_rf[te] = rf.predict(X_rand[te])

        xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
        xgb.fit(X_rand[tr], y_rand[tr])
        oof_xgb[te] = xgb.predict(X_rand[te])

    acc_rf, f1_rf = bootstrap_ci(y_rand, oof_rf, g_rand)
    acc_xgb, f1_xgb = bootstrap_ci(y_rand, oof_xgb, g_rand)

    print("\n=== RANDOM ONSET OFFSET RESULTS (50% OVERLAP RULE) ===")
    print(f"XGBoost (Trained Aligned -> Tested Random Onset) : Acc = {acc_c} | Macro F1 = {f1_c}")
    print(f"Random Forest (5-fold GroupKFold, Random Onset)  : Acc = {acc_rf} | Macro F1 = {f1_rf}")
    print(f"XGBoost (5-fold GroupKFold, Random Onset)        : Acc = {acc_xgb} | Macro F1 = {f1_xgb}")

    # Interior (100% overlap) vs Boundary (50% <= overlap < 100%) fault windows
    fault_mask = df_rand["label"] != "baseline"
    interior_mask = fault_mask & (df_rand["overlap_frac"] >= 0.999)
    boundary_mask = fault_mask & (df_rand["overlap_frac"] < 0.999)

    print("\n=== INTERIOR vs. BOUNDARY FAULT WINDOWS (XGBoost 5-Fold CV) ===")
    print(f"Interior fault windows (100% overlap, n={interior_mask.sum()}): Acc = {100*accuracy_score(y_rand[interior_mask], oof_xgb[interior_mask]):.2f}%")
    print(f"Boundary fault windows (50-99% overlap, n={boundary_mask.sum()}): Acc = {100*accuracy_score(y_rand[boundary_mask], oof_xgb[boundary_mask]):.2f}%")