import random
import time
import simpy
import numpy as np
import pandas as pd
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

t0 = time.time()

STAGE_NAMES = [
    "host_cpu",
    "host_pcie",
    "host_nic",
    "network",
    "target_nic",
    "target_pcie",
    "ssd",
]
QUEUE_COLS = [f"{s}_q" for s in STAGE_NAMES]
UTIL_COLS = [f"{s}_u" for s in STAGE_NAMES]

FAULT_NAMES = [
    "cpu_contention",
    "pcie_contention",
    "network_congestion",
    "noisy_neighbour",
    "ssd_saturation",
]

FAULT_TARGET_STAGE = {
    "cpu_contention": "host_cpu",
    "pcie_contention": "host_pcie",
    "network_congestion": "network",
    "noisy_neighbour": "target_nic",
    "ssd_saturation": "ssd",
}

FAULT_FUNCS = {
    "cpu_contention": timed_cpu,
    "pcie_contention": timed_pcie,
    "ssd_saturation": timed_ssd,
    "network_congestion": timed_network,
    "noisy_neighbour": timed_noisy_neighbour,
}

def max_consecutive_nonzero(values):
    max_run = cur = 0
    for v in values:
        if v > 0:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    return max_run

def extract_series_stats(vals, prefix):
    m = float(np.mean(vals))
    return {
        f"{prefix}_mean": m,
        f"{prefix}_max": float(np.max(vals)),
        f"{prefix}_std": float(np.std(vals)),
        f"{prefix}_nonzero": float(np.mean(vals > 0)),
        f"{prefix}_p95": float(np.percentile(vals, 95)),
        f"{prefix}_p99": float(np.percentile(vals, 99)),
        f"{prefix}_max_nonzero_run": max_consecutive_nonzero(vals),
        f"{prefix}_transitions": int(np.sum(np.diff(vals) != 0)) if len(vals) > 1 else 0,
        f"{prefix}_above_mean": float(np.mean(vals > m)),
    }

def sample_queues_and_util(env, pipeline, out):
    while True:
        row = {"time": env.now}
        for s in STAGE_NAMES:
            res = getattr(pipeline, s)
            row[f"{s}_q"] = len(res.queue)
            row[f"{s}_u"] = res.count
        out.append(row)
        yield env.timeout(1)

# ==============================================================================
# EXPERIMENT 2A: WEAK-INTENSITY QUEUE-DEPTH DIAGNOSTIC & UTILIZATION REMEDY
# ==============================================================================
print("=" * 78)
print("EXPERIMENT 2A: WEAK-INTENSITY DIAGNOSTIC (QUEUE DEPTH vs. ACTIVE SERVERS)")
print("=" * 78, flush=True)

def run_scaled_fault(env, pipeline, fname, dur, scale):
    if fname == "cpu_contention":
        hogs = max(1, int(round(4 * scale)))
        yield env.process(timed_cpu(env, pipeline, dur, num_hogs=hogs, hog_time_ms=100))
    elif fname == "pcie_contention":
        hogs = 1 if scale < 0.75 else 2
        hold = max(1, int(round(10 * scale)))
        yield env.process(timed_pcie(env, pipeline, dur, num_hogs=hogs, hog_time_ms=hold))
    elif fname == "ssd_saturation":
        hold = max(1, int(round(5 * scale)))
        yield env.process(timed_ssd(env, pipeline, dur, hog_time_ms=hold))
    elif fname == "network_congestion":
        hold = max(1, int(round(3 * scale)))
        yield env.process(timed_network(env, pipeline, dur, hog_time_ms=hold))
    elif fname == "noisy_neighbour":
        rate = 1500.0 * scale
        yield env.process(timed_noisy_neighbour(env, pipeline, dur, rate_per_sec=rate))

INTENSITY_TIERS = [0.25, 0.50, 0.75, 1.00]
tier_dfs = {}

for tier in INTENSITY_TIERS:
    rows = []
    for r in range(1, 21):
        random.seed(3000 + int(tier * 100) * 100 + r)
        env = simpy.Environment()
        pipe = Pipeline(env)
        tel_lat, tel_qu, gt = [], [], []
        env.process(generate_requests(env, pipe, tel_lat, rate_per_sec=50))
        env.process(sample_queues_and_util(env, pipe, tel_qu))

        flist = FAULT_NAMES.copy()
        random.shuffle(flist)

        def inj():
            for fn in flist:
                yield env.timeout(100)
                st = env.now
                yield env.process(run_scaled_fault(env, pipe, fn, 600, tier))
                gt.append((st, env.now, fn))

        env.process(inj())
        env.run(until=5000)

        qdf = pd.DataFrame(tel_qu)
        for ws in range(0, 5000, 100):
            we = ws + 100
            sub = qdf[(qdf["time"] >= ws) & (qdf["time"] < we)]
            row = {"tier": tier, "run_id": r, "window_start": ws}
            for col in QUEUE_COLS + UTIL_COLS:
                row.update(extract_series_stats(sub[col].values, col))
            lbl = "baseline"
            for st, et, fn in gt:
                if max(0, min(we, et) - max(ws, st)) / 100.0 >= 0.50:
                    lbl = fn
                    break
            row["label"] = lbl
            rows.append(row)
    tier_dfs[tier] = pd.DataFrame(rows)

q_fcols = [c for c in tier_dfs[1.00].columns if "_q_" in c]
qu_fcols = [c for c in tier_dfs[1.00].columns if ("_q_" in c or "_u_" in c)]
classes_2a = sorted(tier_dfs[1.00]["label"].unique())
l2i_2a = {c: i for i, c in enumerate(classes_2a)}

df_100 = tier_dfs[1.00]
xgb_100 = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
xgb_100.fit(df_100[q_fcols].values, df_100["label"].map(l2i_2a).values)

df_all_tiers = pd.concat(tier_dfs.values(), ignore_index=True)
y_all_t = df_all_tiers["label"].map(l2i_2a).values
g_all_t = df_all_tiers["run_id"].values
oof_q_multi = np.zeros(len(df_all_tiers), dtype=int)
oof_qu_multi = np.zeros(len(df_all_tiers), dtype=int)

for tr, te in GroupKFold(n_splits=5).split(df_all_tiers, y_all_t, g_all_t):
    mq = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
    mq.fit(df_all_tiers[q_fcols].values[tr], y_all_t[tr])
    oof_q_multi[te] = mq.predict(df_all_tiers[q_fcols].values[te])

    mqu = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
    mqu.fit(df_all_tiers[qu_fcols].values[tr], y_all_t[tr])
    oof_qu_multi[te] = mqu.predict(df_all_tiers[qu_fcols].values[te])

diag_summary = []
for tier in INTENSITY_TIERS:
    dft = tier_dfs[tier]
    yt = dft["label"].map(l2i_2a).values
    pred_100 = xgb_100.predict(dft[q_fcols].values)
    mask_t = df_all_tiers["tier"] == tier

    fault_sub = dft[dft["label"] != "baseline"]
    q_means, u_means, zero_q_pcts = [], [], []
    for _, r in fault_sub.iterrows():
        stg = FAULT_TARGET_STAGE[r["label"]]
        q_means.append(r[f"{stg}_q_mean"])
        u_means.append(r[f"{stg}_u_mean"])
        zero_q_pcts.append(100.0 if r[f"{stg}_q_max"] == 0 else 0.0)

    diag_summary.append({
        "Intensity": f"{int(tier*100)}%",
        "Target Queue Mean": round(float(np.mean(q_means)), 3),
        "Target Active Servers": round(float(np.mean(u_means)), 3),
        "Zero-Queue Fault Win (%)": round(float(np.mean(zero_q_pcts)), 1),
        "100%-Trained Acc (%)": round(100.0 * accuracy_score(yt, pred_100), 1),
        "Multi-Tier Queue Acc (%)": round(100.0 * accuracy_score(yt, oof_q_multi[mask_t]), 1),
        "Multi-Tier Queue+Util Acc (%)": round(100.0 * accuracy_score(yt, oof_qu_multi[mask_t]), 1),
    })

print(pd.DataFrame(diag_summary).to_string(index=False), flush=True)

# ==============================================================================
# EXPERIMENT 2B: WORKLOAD ARRIVAL-RATE & READ/WRITE ASYMMETRY SCALING
# ==============================================================================
print("\n" + "=" * 78)
print("EXPERIMENT 2B: ARRIVAL-RATE & READ/WRITE ASYMMETRY SCALING")
print("=" * 78, flush=True)

RW_STAGES = {
    "R": [("host_cpu", 0.15), ("host_pcie", 0.08), ("host_nic", 0.12), ("network", 0.40), ("target_nic", 0.12), ("target_pcie", 0.08), ("ssd", 0.50)],
    "W": [("host_cpu", 0.35), ("host_pcie", 0.20), ("host_nic", 0.20), ("network", 0.70), ("target_nic", 0.20), ("target_pcie", 0.20), ("ssd", 2.50)],
}

def gen_rw_requests(env, pipe, rate_per_sec, write_prob):
    while True:
        yield env.timeout(random.expovariate(rate_per_sec / 1000.0))
        op = "W" if random.random() < write_prob else "R"
        def req_proc(stages=RW_STAGES[op]):
            for sname, mtime in stages:
                res = getattr(pipe, sname)
                with res.request() as req:
                    yield req
                    yield env.timeout(pipe.service_time(mtime))
        env.process(req_proc())

def sim_workload_regime(seed_base, rate_per_sec, write_prob=None, n_runs=15):
    rows = []
    for r in range(1, n_runs + 1):
        random.seed(seed_base + r)
        env = simpy.Environment()
        pipe = Pipeline(env)
        tel_lat, tel_q, gt = [], [], []
        if write_prob is None:
            env.process(generate_requests(env, pipe, tel_lat, rate_per_sec=rate_per_sec))
        else:
            env.process(gen_rw_requests(env, pipe, rate_per_sec=rate_per_sec, write_prob=write_prob))
        env.process(sample_queues(env, pipe, tel_q))

        flist = FAULT_NAMES.copy()
        random.shuffle(flist)

        def inj():
            for fn in flist:
                yield env.timeout(100)
                st = env.now
                yield env.process(FAULT_FUNCS[fn](env, pipe, 600))
                gt.append((st, env.now, fn))

        env.process(inj())
        env.run(until=5000)

        qdf = pd.DataFrame(tel_q)
        for ws in range(0, 5000, 100):
            we = ws + 100
            sub = qdf[(qdf["time"] >= ws) & (qdf["time"] < we)]
            row = {"run_id": r, "window_start": ws}
            for qcol in QUEUE_COLS:
                row.update(extract_series_stats(sub[qcol].values, qcol))
            lbl = "baseline"
            for st, et, fn in gt:
                if max(0, min(we, et) - max(ws, st)) / 100.0 >= 0.50:
                    lbl = fn
                    break
            row["label"] = lbl
            rows.append(row)
    return pd.DataFrame(rows)

regimes = [
    ("Homogeneous 25 req/s", 5100, 25, None),
    ("Homogeneous 50 req/s (base)", 5200, 50, None),
    ("Homogeneous 100 req/s", 5300, 100, None),
    ("Homogeneous 200 req/s", 5400, 200, None),
    ("Homogeneous 350 req/s", 5500, 350, None),
    ("Asymmetric 70R/30W (50 req/s)", 5600, 50, 0.30),
    ("Asymmetric 50R/50W (50 req/s)", 5700, 50, 0.50),
    ("Asymmetric 30R/70W (100 req/s)", 5800, 100, 0.70),
]

wl_summary = []
for rname, sbase, rate, wprob in regimes:
    dfr = sim_workload_regime(sbase, rate, wprob, n_runs=15)
    yr = dfr["label"].map(l2i_2a).values
    Xr = dfr[q_fcols].values
    gr = dfr["run_id"].values

    pred_zs = xgb_100.predict(Xr)
    acc_zs = 100.0 * accuracy_score(yr, pred_zs)
    f1_zs = 100.0 * f1_score(yr, pred_zs, average="macro")

    oof_r = np.zeros(len(dfr), dtype=int)
    for tr, te in GroupKFold(n_splits=5).split(Xr, yr, gr):
        clf = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
        clf.fit(Xr[tr], yr[tr])
        oof_r[te] = clf.predict(Xr[te])
    acc_in = 100.0 * accuracy_score(yr, oof_r)
    f1_in = 100.0 * f1_score(yr, oof_r, average="macro")

    wl_summary.append({
        "Workload Regime": rname,
        "Zero-Shot Acc (%)": round(acc_zs, 1),
        "Zero-Shot F1 (%)": round(f1_zs, 1),
        "In-Regime CV Acc (%)": round(acc_in, 1),
        "In-Regime CV F1 (%)": round(f1_in, 1),
    })

print(pd.DataFrame(wl_summary).to_string(index=False))
print(f"\nPhase 2 experiments completed in {time.time() - t0:.1f}s.", flush=True)