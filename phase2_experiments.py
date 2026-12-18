"""Phase 2 workload-intensity and resource-utilization experiments.

Utilization is the simulated occupancy ratio of each SimPy Resource:
    active requests / configured resource capacity.
It is not measured hardware CPU, PCIe, NIC, network, or SSD utilization.
"""

import random
import time
from pathlib import Path

import simpy
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

from pipeline import Pipeline
from workload import generate_requests
from random_faults import (
    timed_cpu,
    timed_pcie,
    timed_ssd,
    timed_network,
    timed_noisy_neighbour,
)

T0 = time.time()
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

STAGE_NAMES = [
    "host_cpu",
    "host_pcie",
    "host_nic",
    "network",
    "target_nic",
    "target_pcie",
    "ssd",
]
QUEUE_COLS = [f"{stage}_q" for stage in STAGE_NAMES]
UTIL_COLS = [f"{stage}_u" for stage in STAGE_NAMES]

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

MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
    "eval_metric": "mlogloss",
}


def make_model():
    return XGBClassifier(**MODEL_PARAMS)


def max_consecutive_nonzero(values):
    max_run = cur = 0
    for value in values:
        if value > 0:
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 0
    return max_run


def extract_series_stats(values, prefix):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        values = np.array([0.0])
    mean_value = float(np.mean(values))
    return {
        f"{prefix}_mean": mean_value,
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_nonzero": float(np.mean(values > 0)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
        f"{prefix}_p99": float(np.percentile(values, 99)),
        f"{prefix}_max_nonzero_run": max_consecutive_nonzero(values),
        f"{prefix}_transitions": int(np.sum(np.diff(values) != 0)) if len(values) > 1 else 0,
        f"{prefix}_above_mean": float(np.mean(values > mean_value)),
    }


def sample_queues_and_utilization(env, pipeline, output, interval_ms=1):
    """Sample queue length and normalized SimPy resource occupancy every ms."""
    while True:
        row = {"time": float(env.now)}
        for stage in STAGE_NAMES:
            resource = getattr(pipeline, stage)
            capacity = int(resource.capacity)
            active = int(resource.count)
            row[f"{stage}_q"] = len(resource.queue)
            row[f"{stage}_active"] = active
            row[f"{stage}_capacity"] = capacity
            row[f"{stage}_u"] = active / capacity if capacity else 0.0
        output.append(row)
        yield env.timeout(interval_ms)


def add_window_features(telemetry, run_id, tier, fault_intervals, duration_ms=5000):
    telemetry_df = pd.DataFrame(telemetry)
    rows = []
    for window_start in range(0, duration_ms, 100):
        window_end = window_start + 100
        sample = telemetry_df[
            (telemetry_df["time"] >= window_start)
            & (telemetry_df["time"] < window_end)
        ]
        row = {
            "tier": tier,
            "run_id": run_id,
            "group_id": f"tier_{tier:.2f}_run_{run_id}",
            "window_start": window_start,
        }
        for column in QUEUE_COLS + UTIL_COLS:
            row.update(extract_series_stats(sample[column].to_numpy(), column))
        # Preserve the configured capacity as metadata for transparent reporting.
        for stage in STAGE_NAMES:
            capacity_column = f"{stage}_capacity"
            row[capacity_column] = int(telemetry_df[capacity_column].iloc[0])

        label = "baseline"
        for fault_start, fault_end, fault_name in fault_intervals:
            overlap = max(
                0,
                min(window_end, fault_end) - max(window_start, fault_start),
            )
            if overlap / 100.0 >= 0.50:
                label = fault_name
                break
        row["label"] = label
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_stage_utilization(frame, group_columns):
    """Return time-sample-weighted mean occupancy for every simulated stage."""
    rows = []
    grouped = frame.groupby(group_columns, dropna=False) if group_columns else [("all", frame)]
    for group_key, group in grouped:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(group_columns, group_key)) if group_columns else {}
        for stage in STAGE_NAMES:
            values = group[f"{stage}_u_mean"].to_numpy(dtype=float)
            # Every row is a 100-ms window with the same number of 1-ms samples.
            base_row = dict(base)
            base_row.update({
                "stage": stage,
                "mean_utilization_pct": round(100.0 * float(np.mean(values)), 2),
                "p95_window_mean_utilization_pct": round(
                    100.0 * float(np.percentile(values, 95)), 2
                ),
                "configured_capacity": int(group[f"{stage}_capacity"].iloc[0])
                if f"{stage}_capacity" in group.columns else np.nan,
            })
            rows.append(base_row)
    return pd.DataFrame(rows)


def run_scaled_fault(env, pipeline, fault_name, duration_ms, scale):
    if fault_name == "cpu_contention":
        hogs = max(1, int(round(4 * scale)))
        yield env.process(timed_cpu(env, pipeline, duration_ms, num_hogs=hogs, hog_time_ms=100))
    elif fault_name == "pcie_contention":
        hogs = 1 if scale < 0.75 else 2
        hold = max(1, int(round(10 * scale)))
        yield env.process(timed_pcie(env, pipeline, duration_ms, num_hogs=hogs, hog_time_ms=hold))
    elif fault_name == "ssd_saturation":
        hold = max(1, int(round(5 * scale)))
        yield env.process(timed_ssd(env, pipeline, duration_ms, hog_time_ms=hold))
    elif fault_name == "network_congestion":
        hold = max(1, int(round(3 * scale)))
        yield env.process(timed_network(env, pipeline, duration_ms, hog_time_ms=hold))
    elif fault_name == "noisy_neighbour":
        rate = 1500.0 * scale
        yield env.process(timed_noisy_neighbour(env, pipeline, duration_ms, rate_per_sec=rate))


# =============================================================================
# EXPERIMENT 2A: INTENSITY TIERS, QUEUE FEATURES, AND RESOURCE OCCUPANCY
# =============================================================================
print("=" * 78)
print("EXPERIMENT 2A: WEAK-INTENSITY DIAGNOSTIC AND NORMALIZED UTILIZATION")
print("=" * 78, flush=True)

INTENSITY_TIERS = [0.25, 0.50, 0.75, 1.00]
tier_frames = {}

for tier in INTENSITY_TIERS:
    run_frames = []
    for run_id in range(1, 21):
        random.seed(3000 + int(tier * 100) * 100 + run_id)
        np.random.seed(3000 + int(tier * 100) * 100 + run_id)
        env = simpy.Environment()
        pipe = Pipeline(env)
        latency_telemetry, resource_telemetry, fault_intervals = [], [], []
        env.process(generate_requests(env, pipe, latency_telemetry, rate_per_sec=50))
        env.process(sample_queues_and_utilization(env, pipe, resource_telemetry))

        fault_order = FAULT_NAMES.copy()
        random.shuffle(fault_order)

        def inject_faults():
            for fault_name in fault_order:
                yield env.timeout(100)
                start_time = env.now
                yield env.process(run_scaled_fault(env, pipe, fault_name, 600, tier))
                fault_intervals.append((start_time, env.now, fault_name))

        env.process(inject_faults())
        env.run(until=5000)
        run_frames.append(
            add_window_features(resource_telemetry, run_id, tier, fault_intervals)
        )

    tier_frames[tier] = pd.concat(run_frames, ignore_index=True)

all_2a = pd.concat(tier_frames.values(), ignore_index=True)
queue_features = [column for column in all_2a.columns if "_q_" in column]
queue_util_features = [
    column for column in all_2a.columns
    if "_q_" in column or "_u_" in column
]
classes = sorted(all_2a["label"].unique())
label_to_int = {label: index for index, label in enumerate(classes)}
y_all = all_2a["label"].map(label_to_int).to_numpy()
groups_all = all_2a["group_id"].to_numpy()

# Group by the complete tier/run identity, not run_id alone. This prevents
# windows from one simulated run being split between train and test folds.
oof_queue = np.zeros(len(all_2a), dtype=int)
oof_queue_util = np.zeros(len(all_2a), dtype=int)
cv = GroupKFold(n_splits=5)
for train_index, test_index in cv.split(all_2a, y_all, groups_all):
    queue_model = make_model()
    queue_model.fit(all_2a.iloc[train_index][queue_features], y_all[train_index])
    oof_queue[test_index] = queue_model.predict(all_2a.iloc[test_index][queue_features])

    queue_util_model = make_model()
    queue_util_model.fit(all_2a.iloc[train_index][queue_util_features], y_all[train_index])
    oof_queue_util[test_index] = queue_util_model.predict(
        all_2a.iloc[test_index][queue_util_features]
    )

# Train the reference model on all 100%-tier runs for cross-tier zero-shot tests.
# For the 100% tier itself, report run-held-out CV rather than training-set accuracy.
df_100 = tier_frames[1.00].reset_index(drop=True)
y_100 = df_100["label"].map(label_to_int).to_numpy()
groups_100 = df_100["group_id"].to_numpy()
reference_model = make_model()
reference_model.fit(df_100[queue_features], y_100)

reference_100_oof = np.zeros(len(df_100), dtype=int)
for train_index, test_index in GroupKFold(n_splits=5).split(
    df_100, y_100, groups_100
):
    fold_model = make_model()
    fold_model.fit(df_100.iloc[train_index][queue_features], y_100[train_index])
    reference_100_oof[test_index] = fold_model.predict(
        df_100.iloc[test_index][queue_features]
    )

summary_2a = []
for tier in INTENSITY_TIERS:
    tier_frame = tier_frames[tier].reset_index(drop=True)
    y_tier = tier_frame["label"].map(label_to_int).to_numpy()
    mask = all_2a["tier"].to_numpy() == tier
    fault_rows = tier_frame[tier_frame["label"] != "baseline"]
    target_utilization = []
    target_queue_means = []
    zero_queue_windows = []

    for _, row in fault_rows.iterrows():
        target_stage = FAULT_TARGET_STAGE[row["label"]]
        target_utilization.append(row[f"{target_stage}_u_mean"])
        target_queue_means.append(row[f"{target_stage}_q_mean"])
        zero_queue_windows.append(100.0 if row[f"{target_stage}_q_max"] == 0 else 0.0)

    if tier == 1.00:
        reference_predictions = reference_100_oof
        reference_method = "100%-tier run-held-out CV"
    else:
        reference_predictions = reference_model.predict(tier_frame[queue_features])
        reference_method = "100%-tier model, cross-tier zero-shot"

    summary_2a.append({
        "Intensity": f"{int(tier * 100)}%",
        "Target Queue Mean": round(float(np.mean(target_queue_means)), 3),
        "Target Resource Utilization (%)": round(100.0 * float(np.mean(target_utilization)), 2),
        "Zero-Queue Fault Windows (%)": round(float(np.mean(zero_queue_windows)), 1),
        "Reference Model Accuracy (%)": round(
            100.0 * accuracy_score(y_tier, reference_predictions), 1
        ),
        "Reference Evaluation": reference_method,
        "Multi-Tier Queue CV Accuracy (%)": round(
            100.0 * accuracy_score(y_all[mask], oof_queue[mask]), 1
        ),
        "Multi-Tier Queue+Util CV Accuracy (%)": round(
            100.0 * accuracy_score(y_all[mask], oof_queue_util[mask]), 1
        ),
    })

summary_2a_df = pd.DataFrame(summary_2a)
stage_util_2a = summarize_stage_utilization(all_2a, ["tier"])
all_2a.to_csv(OUTPUT_DIR / "experiment_2a_window_features.csv", index=False)
summary_2a_df.to_csv(OUTPUT_DIR / "experiment_2a_diagnostic_summary.csv", index=False)
stage_util_2a.to_csv(OUTPUT_DIR / "experiment_2a_stage_utilization.csv", index=False)

print("\nExperiment 2A diagnostic summary:")
print(summary_2a_df.to_string(index=False), flush=True)
print("\nExperiment 2A mean simulated resource occupancy by stage (%):")
print(stage_util_2a.pivot(index="stage", columns="tier", values="mean_utilization_pct").to_string(), flush=True)


# =============================================================================
# EXPERIMENT 2B: ARRIVAL-RATE / READ-WRITE SCALING WITH STAGE UTILIZATION
# =============================================================================
print("\n" + "=" * 78)
print("EXPERIMENT 2B: ARRIVAL-RATE AND READ/WRITE SCALING WITH UTILIZATION")
print("=" * 78, flush=True)

RW_STAGES = {
    "R": [
        ("host_cpu", 0.15), ("host_pcie", 0.08), ("host_nic", 0.12),
        ("network", 0.40), ("target_nic", 0.12), ("target_pcie", 0.08),
        ("ssd", 0.50),
    ],
    "W": [
        ("host_cpu", 0.35), ("host_pcie", 0.20), ("host_nic", 0.20),
        ("network", 0.70), ("target_nic", 0.20), ("target_pcie", 0.20),
        ("ssd", 2.50),
    ],
}


def generate_read_write_requests(env, pipeline, rate_per_sec, write_probability):
    while True:
        yield env.timeout(random.expovariate(rate_per_sec / 1000.0))
        operation = "W" if random.random() < write_probability else "R"

        def request_process(stages=RW_STAGES[operation]):
            for stage_name, mean_time in stages:
                resource = getattr(pipeline, stage_name)
                with resource.request() as request:
                    yield request
                    yield env.timeout(pipeline.service_time(mean_time))

        env.process(request_process())


def simulate_workload_regime(seed_base, rate_per_sec, write_probability=None, n_runs=15):
    run_frames = []
    for run_id in range(1, n_runs + 1):
        seed = seed_base + run_id
        random.seed(seed)
        np.random.seed(seed)
        env = simpy.Environment()
        pipe = Pipeline(env)
        latency_telemetry, resource_telemetry, fault_intervals = [], [], []

        if write_probability is None:
            env.process(generate_requests(env, pipe, latency_telemetry, rate_per_sec=rate_per_sec))
        else:
            env.process(generate_read_write_requests(
                env, pipe, rate_per_sec=rate_per_sec,
                write_probability=write_probability,
            ))
        env.process(sample_queues_and_utilization(env, pipe, resource_telemetry))

        fault_order = FAULT_NAMES.copy()
        random.shuffle(fault_order)

        def inject_faults():
            for fault_name in fault_order:
                yield env.timeout(100)
                start_time = env.now
                yield env.process(FAULT_FUNCS[fault_name](env, pipe, 600))
                fault_intervals.append((start_time, env.now, fault_name))

        env.process(inject_faults())
        env.run(until=5000)
        frame = add_window_features(resource_telemetry, run_id, 1.00, fault_intervals)
        frame["run_id"] = run_id
        frame["group_id"] = f"run_{run_id}"
        run_frames.append(frame)
    return pd.concat(run_frames, ignore_index=True)


# Additional rates probe higher load. Whether any stage reaches 50-70% is
# determined from measured occupancy below; it is not assumed in advance.
regimes = [
    ("Homogeneous 25 req/s", 5100, 25, None),
    ("Homogeneous 50 req/s (base)", 5200, 50, None),
    ("Homogeneous 100 req/s", 5300, 100, None),
    ("Homogeneous 200 req/s", 5400, 200, None),
    ("Homogeneous 350 req/s", 5500, 350, None),
    ("Homogeneous 500 req/s", 5900, 500, None),
    ("Homogeneous 700 req/s", 6000, 700, None),
    ("Homogeneous 1000 req/s", 6100, 1000, None),
    ("Asymmetric 70R/30W (50 req/s)", 5600, 50, 0.30),
    ("Asymmetric 50R/50W (50 req/s)", 5700, 50, 0.50),
    ("Asymmetric 30R/70W (100 req/s)", 5800, 100, 0.70),
]

summary_2b = []
stage_util_frames = []
window_frames = []
for regime_name, seed_base, rate, write_probability in regimes:
    regime_frame = simulate_workload_regime(seed_base, rate, write_probability, n_runs=15)
    regime_frame["Workload Regime"] = regime_name
    window_frames.append(regime_frame)

    y_regime = regime_frame["label"].map(label_to_int).to_numpy()
    x_queue = regime_frame[queue_features]
    groups = regime_frame["group_id"].to_numpy()

    zero_shot_predictions = reference_model.predict(x_queue)
    zero_shot_accuracy = 100.0 * accuracy_score(y_regime, zero_shot_predictions)
    zero_shot_f1 = 100.0 * f1_score(
        y_regime, zero_shot_predictions, average="macro", zero_division=0
    )

    in_regime_oof = np.zeros(len(regime_frame), dtype=int)
    for train_index, test_index in GroupKFold(n_splits=5).split(
        x_queue, y_regime, groups
    ):
        fold_model = make_model()
        fold_model.fit(x_queue.iloc[train_index], y_regime[train_index])
        in_regime_oof[test_index] = fold_model.predict(x_queue.iloc[test_index])

    stage_summary = summarize_stage_utilization(regime_frame, [])
    stage_summary.insert(0, "Workload Regime", regime_name)
    stage_util_frames.append(stage_summary)

    summary_row = {
        "Workload Regime": regime_name,
        "Zero-Shot Acc (%)": round(zero_shot_accuracy, 1),
        "Zero-Shot F1 (%)": round(zero_shot_f1, 1),
        "In-Regime CV Acc (%)": round(
            100.0 * accuracy_score(y_regime, in_regime_oof), 1
        ),
        "In-Regime CV F1 (%)": round(
            100.0 * f1_score(y_regime, in_regime_oof, average="macro", zero_division=0), 1
        ),
    }
    for stage in STAGE_NAMES:
        stage_value = stage_summary.loc[
            stage_summary["stage"] == stage, "mean_utilization_pct"
        ].iloc[0]
        summary_row[f"{stage} mean utilization (%)"] = stage_value
    summary_2b.append(summary_row)

summary_2b_df = pd.DataFrame(summary_2b)
stage_util_2b = pd.concat(stage_util_frames, ignore_index=True)
all_2b_windows = pd.concat(window_frames, ignore_index=True)

summary_2b_df.to_csv(OUTPUT_DIR / "experiment_2b_workload_summary.csv", index=False)
stage_util_2b.to_csv(OUTPUT_DIR / "experiment_2b_stage_utilization.csv", index=False)
all_2b_windows.to_csv(OUTPUT_DIR / "experiment_2b_window_features.csv", index=False)

print("\nExperiment 2B workload and measured stage utilization:")
print(summary_2b_df.to_string(index=False), flush=True)
print("\nExperiment 2B completed. Utilization values are simulated resource occupancy ratios, not hardware telemetry.")
print(f"Output CSV files saved in: {OUTPUT_DIR.resolve()}")
print(f"\nPhase 2 experiments completed in {time.time() - T0:.1f}s.", flush=True)