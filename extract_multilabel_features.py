import os
import numpy as np
import pandas as pd

os.makedirs("output", exist_ok=True)

# --------------------------------------------------
# Configuration
# --------------------------------------------------
QUEUE_FILE = "output/multilabel_fault_queues.csv"
LATENCY_FILE = "output/multilabel_fault_latency.csv"
GROUND_TRUTH_FILE = "output/multilabel_fault_ground_truth.csv"
OUTPUT_FILE = "output/multilabel_fault_features.csv"

WINDOW_SIZE = 100.0           # ms
OVERLAP_THRESHOLD_MS = 50.0   # >= 50% of window duration

QUEUE_COLUMNS = [
    "host_cpu_q",
    "host_pcie_q",
    "host_nic_q",
    "network_q",
    "target_nic_q",
    "target_pcie_q",
    "ssd_q",
]

FAULT_CLASSES = [
    "cpu_contention",
    "pcie_contention",
    "network_congestion",
    "noisy_neighbour",
    "ssd_saturation",
]

TARGET_COLUMNS = [f"y_{fault}" for fault in FAULT_CLASSES]


def max_consecutive_nonzero(values):
    max_run = 0
    current_run = 0
    for value in values:
        if value > 0:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 0
    return max_run


def count_transitions(values):
    if len(values) <= 1:
        return 0
    return int(np.sum(np.diff(values) != 0))


def compute_multilabel_targets(run_gt, window_start, window_end):
    """
    Computes binary multi-label targets (>= 50 ms overlap rule) along with
    exact overlap durations, full-coverage flags (100 ms), and active intensities
    so downstream evaluation can separate ramp-up/down edges from interior windows.
    """
    targets = {}
    active_faults = []
    active_intensities = []
    has_any_partial_overlap = False

    for fault_name in FAULT_CLASSES:
        fault_intervals = run_gt[run_gt["fault"] == fault_name]
        total_overlap_ms = 0.0
        weighted_intensity_sum = 0.0

        for _, ep in fault_intervals.iterrows():
            overlap = max(
                0.0,
                min(window_end, ep["end_time"]) - max(window_start, ep["start_time"]),
            )
            if overlap > 0.0:
                total_overlap_ms += overlap
                weighted_intensity_sum += overlap * float(ep["intensity"])

        total_overlap_ms = min(WINDOW_SIZE, total_overlap_ms)
        mean_intensity = (
            weighted_intensity_sum / total_overlap_ms if total_overlap_ms > 0.0 else 0.0
        )

        is_active = int(total_overlap_ms >= OVERLAP_THRESHOLD_MS)
        is_full_cov = int(total_overlap_ms >= WINDOW_SIZE - 1e-6)

        if 1e-6 < total_overlap_ms < WINDOW_SIZE - 1e-6:
            has_any_partial_overlap = True

        targets[f"y_{fault_name}"] = is_active
        targets[f"overlap_ms_{fault_name}"] = round(float(total_overlap_ms), 3)
        targets[f"is_full_coverage_{fault_name}"] = is_full_cov
        targets[f"intensity_{fault_name}"] = round(float(mean_intensity), 4)

        if is_active:
            active_faults.append(fault_name)
            active_intensities.append(mean_intensity)

    active_count = len(active_faults)
    if active_count == 0:
        regime = "baseline"
        combo_label = "baseline"
        mean_active_int = 0.0
        is_full_int = 1
    elif active_count == 1:
        regime = "isolated"
        combo_label = active_faults[0]
        mean_active_int = active_intensities[0]
        is_full_int = int(all(v >= 0.999 for v in active_intensities))
    else:
        regime = "concurrent"
        combo_label = "+".join(active_faults)
        mean_active_int = float(np.mean(active_intensities))
        is_full_int = int(all(v >= 0.999 for v in active_intensities))

    targets["active_fault_count"] = active_count
    targets["regime"] = regime
    targets["combo_label"] = combo_label
    targets["is_pure_full_coverage"] = int(not has_any_partial_overlap)
    targets["mean_active_intensity"] = round(float(mean_active_int), 4)
    targets["is_full_intensity_window"] = is_full_int
    return targets


def main():
    queues = pd.read_csv(QUEUE_FILE)
    latency = pd.read_csv(LATENCY_FILE)
    ground_truth = pd.read_csv(GROUND_TRUTH_FILE)

    max_time = queues["time"].max()
    window_starts = np.arange(0.0, max_time, WINDOW_SIZE)

    feature_rows = []
    for run_id in sorted(queues["run_id"].unique()):
        run_queues = queues[queues["run_id"] == run_id]
        run_latency = latency[latency["run_id"] == run_id]
        run_gt = ground_truth[ground_truth["run_id"] == run_id]
        split = run_queues["split"].iloc[0]

        for window_start in window_starts:
            window_end = window_start + WINDOW_SIZE
            q_window = run_queues[
                (run_queues["time"] >= window_start)
                & (run_queues["time"] < window_end)
            ]
            if q_window.empty:
                continue

            row = {
                "run_id": int(run_id),
                "split": split,
                "window_start": float(window_start),
                "window_end": float(window_end),
            }

            # 63 Queue Telemetry Features (7 stages x 9 statistics)
            for queue in QUEUE_COLUMNS:
                values = q_window[queue].values
                mean_value = float(np.mean(values))
                row[f"{queue}_mean"] = mean_value
                row[f"{queue}_max"] = float(np.max(values))
                row[f"{queue}_std"] = float(np.std(values))
                row[f"{queue}_nonzero"] = float(np.mean(values > 0))
                row[f"{queue}_p95"] = float(np.percentile(values, 95))
                row[f"{queue}_p99"] = float(np.percentile(values, 99))
                row[f"{queue}_max_nonzero_run"] = max_consecutive_nonzero(values)
                row[f"{queue}_transitions"] = count_transitions(values)
                row[f"{queue}_above_mean"] = float(np.mean(values > mean_value))

            # 5 Latency Statistics
            lat_window = run_latency[
                (run_latency["finish_time"] >= window_start)
                & (run_latency["finish_time"] < window_end)
            ]
            if not lat_window.empty:
                lat_values = lat_window["latency_ms"].values
                row["latency_mean"] = float(np.mean(lat_values))
                row["latency_max"] = float(np.max(lat_values))
                row["latency_p95"] = float(np.percentile(lat_values, 95))
                row["latency_p99"] = float(np.percentile(lat_values, 99))
                row["latency_std"] = float(np.std(lat_values))
            else:
                row["latency_mean"] = 0.0
                row["latency_max"] = 0.0
                row["latency_p95"] = 0.0
                row["latency_p99"] = 0.0
                row["latency_std"] = 0.0

            row.update(compute_multilabel_targets(run_gt, window_start, window_end))
            feature_rows.append(row)

    features_df = pd.DataFrame(feature_rows)
    features_df.to_csv(OUTPUT_FILE, index=False)

    queue_feature_cols = [c for c in features_df.columns if "_q_" in c]
    assert len(queue_feature_cols) == 63, f"Expected 63 queue features, got {len(queue_feature_cols)}"

    print("=" * 65)
    print("FEATURE EXTRACTION COMPLETE (WITH EXACT COVERAGE METADATA)")
    print("=" * 65)
    print(f"Total windows         : {len(features_df)}")
    print(f"Queue features (_q_)  : {len(queue_feature_cols)}")
    print(f"Pure full-coverage    : {features_df['is_pure_full_coverage'].sum()} / {len(features_df)}")
    print("\n--- Test Split Coverage Breakdown (Runs 49-60) ---")
    test_sub = features_df[features_df["split"] == "test"]
    print(
        pd.crosstab(
            test_sub["regime"],
            test_sub["is_pure_full_coverage"],
            rownames=["regime"],
            colnames=["is_pure_full_coverage"],
        ).to_string()
    )


if __name__ == "__main__":
    main()