import os
import random
from itertools import combinations
import numpy as np
import pandas as pd
import simpy

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, hamming_loss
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
OUT_CSV = "output/phase2h_high_utilization.csv"

SIM_TIME_MS = 5000.0
WINDOW_MS = 100.0
OVERLAP_MS = 50.0
N_TRAIN_RUNS = 12
N_TEST_RUNS = 6

QUEUE_COLUMNS = [
    "host_cpu_q",
    "host_pcie_q",
    "host_nic_q",
    "network_q",
    "target_nic_q",
    "target_pcie_q",
    "ssd_q",
]

LATENCY_COLUMNS = [
    "latency_mean",
    "latency_max",
    "latency_p95",
    "latency_p99",
    "latency_std",
]

FAULT_FUNCS = {
    "cpu_contention": timed_cpu,
    "pcie_contention": timed_pcie,
    "network_congestion": timed_network,
    "noisy_neighbour": timed_noisy_neighbour,
    "ssd_saturation": timed_ssd,
}

ALL_PAIRS = list(combinations(FAULT_CLASSES, 2))


def max_consecutive_nonzero(values):
    max_run = 0
    curr = 0
    for v in values:
        if v > 0:
            curr += 1
            if curr > max_run:
                max_run = curr
        else:
            curr = 0
    return max_run


def count_transitions(values):
    if len(values) <= 1:
        return 0
    return int(np.sum(np.diff(values) != 0))


def simulate_run(run_idx, arrival_rate, seed):
    random.seed(seed)
    np.random.seed(seed)

    env = simpy.Environment()
    pipe = Pipeline(env)
    q_records = []
    lat_records = []

    env.process(generate_requests(env, pipe, lat_records, rate_per_sec=arrival_rate))
    env.process(sample_queues(env, pipe, q_records, interval_ms=1))

    # Deterministic cycle across isolated faults and concurrent pairs
    f_iso1 = FAULT_CLASSES[run_idx % len(FAULT_CLASSES)]
    f_iso2 = FAULT_CLASSES[(run_idx + 2) % len(FAULT_CLASSES)]
    pair1 = ALL_PAIRS[run_idx % len(ALL_PAIRS)]
    pair2 = ALL_PAIRS[(run_idx + 3) % len(ALL_PAIRS)]

    schedule = [
        (300.0, 600.0, f_iso1),
        (1100.0, 600.0, pair1[0]),
        (1300.0, 600.0, pair1[1]),
        (2200.0, 600.0, f_iso2),
        (3000.0, 600.0, pair2[0]),
        (3200.0, 600.0, pair2[1]),
    ]

    episodes = []
    for start_ms, dur_ms, fname in schedule:
        intensity = round(random.uniform(0.75, 1.00), 2)
        episodes.append((start_ms, start_ms + dur_ms, fname))

        def _launcher(s=start_ms, d=dur_ms, fn=fname, inten=intensity):
            yield env.timeout(s)
            yield env.process(FAULT_FUNCS[fn](env, pipe, d, intensity=inten))

        env.process(_launcher())

    env.run(until=SIM_TIME_MS)

    q_df = pd.DataFrame(q_records)
    lat_df = pd.DataFrame(lat_records)

    rows = []
    for w_start in np.arange(0.0, SIM_TIME_MS, WINDOW_MS):
        w_end = w_start + WINDOW_MS
        qw = q_df[(q_df["time"] >= w_start) & (q_df["time"] < w_end)]
        if qw.empty:
            continue

        row = {"run_id": run_idx, "window_start": w_start, "window_end": w_end}

        for qcol in QUEUE_COLUMNS:
            vals = qw[qcol].values
            m = float(np.mean(vals))
            row[f"{qcol}_mean"] = m
            row[f"{qcol}_max"] = float(np.max(vals))
            row[f"{qcol}_std"] = float(np.std(vals))
            row[f"{qcol}_nonzero"] = float(np.mean(vals > 0))
            row[f"{qcol}_p95"] = float(np.percentile(vals, 95))
            row[f"{qcol}_p99"] = float(np.percentile(vals, 99))
            row[f"{qcol}_max_nonzero_run"] = max_consecutive_nonzero(vals)
            row[f"{qcol}_transitions"] = count_transitions(vals)
            row[f"{qcol}_above_mean"] = float(np.mean(vals > m))

        if not lat_df.empty:
            lw = lat_df[(lat_df["finish_time"] >= w_start) & (lat_df["finish_time"] < w_end)]
        else:
            lw = pd.DataFrame()

        if not lw.empty:
            lv = lw["latency_ms"].values
            row["latency_mean"] = float(np.mean(lv))
            row["latency_max"] = float(np.max(lv))
            row["latency_p95"] = float(np.percentile(lv, 95))
            row["latency_p99"] = float(np.percentile(lv, 99))
            row["latency_std"] = float(np.std(lv))
            row["zero_comp"] = 0
        else:
            row["latency_mean"] = 0.0
            row["latency_max"] = 0.0
            row["latency_p95"] = 0.0
            row["latency_p99"] = 0.0
            row["latency_std"] = 0.0
            row["zero_comp"] = 1

        active_cnt = 0
        for fname in FAULT_CLASSES:
            ov = sum(
                max(0.0, min(w_end, ep_end) - max(w_start, ep_start))
                for ep_start, ep_end, ep_f in episodes
                if ep_f == fname
            )
            y_val = int(ov >= OVERLAP_MS)
            row[f"y_{fname}"] = y_val
            active_cnt += y_val

        row["active_fault_count"] = active_cnt
        rows.append(row)

    return pd.DataFrame(rows)


def extract_proba(clf, X):
    raw = clf.predict_proba(X)
    if isinstance(raw, list):
        return np.column_stack([p[:, 1] for p in raw])
    return np.asarray(raw)


def main():
    # SSD bottleneck capacity = 1 / 1.0 ms = 1000 req/s -> rho_SSD = rate / 1000
    load_configs = [
        (50.0, "5% SSD (Light Baseline)"),
        (300.0, "30% SSD (Moderate)"),
        (500.0, "50% SSD (Target 50-70%)"),
        (650.0, "65% SSD (Target 50-70%)"),
    ]

    print("=" * 84)
    print("PHASE 2H: HIGH BASELINE UTILIZATION SWEEP (5% TO 65% BOTTLENECK LOAD)")
    print("=" * 84)

    summary_rows = []

    for load_idx, (rate, label) in enumerate(load_configs):
        print(f"\nSimulating {label} ({rate:.0f} req/s)...")
        train_dfs = [
            simulate_run(r, rate, seed=50000 + load_idx * 100 + r)
            for r in range(N_TRAIN_RUNS)
        ]
        test_dfs = [
            simulate_run(N_TRAIN_RUNS + r, rate, seed=60000 + load_idx * 100 + r)
            for r in range(N_TEST_RUNS)
        ]

        tr_df = pd.concat(train_dfs, ignore_index=True)
        te_df = pd.concat(test_dfs, ignore_index=True)

        q_cols = [c for c in tr_df.columns if "_q_" in c]
        X_tr_q, X_te_q = tr_df[q_cols].values, te_df[q_cols].values
        X_tr_l, X_te_l = tr_df[LATENCY_COLUMNS].values, te_df[LATENCY_COLUMNS].values
        Y_tr, Y_te = tr_df[TARGET_COLUMNS].values, te_df[TARGET_COLUMNS].values

        base_te = te_df[te_df["active_fault_count"] == 0]
        base_ssd_q = float(base_te["ssd_q_mean"].mean())
        base_lat_ms = float(base_te["latency_mean"].mean())
        zero_comp_pct = round(100.0 * float(te_df["zero_comp"].mean()), 2)

        rule = PerStageThresholdRule().fit(tr_df, Y_tr)
        models = {
            "Stage-Threshold Rule": rule.predict(te_df),
            "Latency-Only XGBoost": (
                extract_proba(
                    MultiOutputClassifier(XGBClassifier(**XGB_PARAMS)).fit(X_tr_l, Y_tr),
                    X_te_l,
                ) >= 0.50
            ).astype(int),
            "Random Forest Multi-Output": (
                extract_proba(
                    RandomForestClassifier(**RF_PARAMS).fit(X_tr_q, Y_tr),
                    X_te_q,
                ) >= 0.50
            ).astype(int),
            "XGB Binary Relevance": (
                extract_proba(
                    MultiOutputClassifier(XGBClassifier(**XGB_PARAMS)).fit(X_tr_q, Y_tr),
                    X_te_q,
                ) >= 0.50
            ).astype(int),
            "XGB Classifier Chain": (
                extract_proba(
                    ClassifierChain(
                        XGBClassifier(**XGB_PARAMS), order=[0, 1, 2, 3, 4], random_state=42
                    ).fit(X_tr_q, Y_tr),
                    X_te_q,
                ) >= 0.50
            ).astype(int),
        }

        for mname, Y_pred in models.items():
            summary_rows.append({
                "arrival_rate_rps": int(rate),
                "utilization_regime": label,
                "baseline_ssd_q_mean": round(base_ssd_q, 4),
                "baseline_latency_ms": round(base_lat_ms, 2),
                "test_zero_comp_pct": zero_comp_pct,
                "model": mname,
                "macro_f1": round(f1_score(Y_te, Y_pred, average="macro", zero_division=0), 4),
                "micro_f1": round(f1_score(Y_te, Y_pred, average="micro", zero_division=0), 4),
                "exact_match": round(accuracy_score(Y_te, Y_pred), 4),
                "hamming_loss": round(hamming_loss(Y_te, Y_pred), 4),
            })

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(OUT_CSV, index=False)

    print("\n" + "=" * 84)
    print("HIGH-UTILIZATION BENCHMARK RESULTS (HELD-OUT TEST RUNS, t = 0.50)")
    print("=" * 84)
    print(res_df.to_string(index=False))
    print(f"\nSaved high-utilization results to {OUT_CSV}")


if __name__ == "__main__":
    main()