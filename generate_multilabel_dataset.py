import itertools
import os
import random
import pandas as pd
import simpy

from pipeline import Pipeline
from telemetry import sample_queues
from workload import generate_requests
from random_faults import (
    timed_cpu,
    timed_network,
    timed_noisy_neighbour,
    timed_pcie,
    timed_ssd,
)

os.makedirs("output", exist_ok=True)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

NUM_RUNS = 60          # 36 train, 12 val, 12 test
SIM_TIME = 8000        # ms (80 windows of 100 ms per run)
WORKLOAD_RATE = 50     # req/s
BASE_SEED = 2000       # distinct seed range from original dataset (1001-1030)

FAULT_REGISTRY = {
    "cpu_contention": timed_cpu,
    "pcie_contention": timed_pcie,
    "network_congestion": timed_network,
    "noisy_neighbour": timed_noisy_neighbour,
    "ssd_saturation": timed_ssd,
}

FAULT_NAMES = list(FAULT_REGISTRY.keys())
ALL_PAIRS = list(itertools.combinations(FAULT_NAMES, 2))     # 10 pairs
ALL_TRIPLES = list(itertools.combinations(FAULT_NAMES, 3))   # 10 triples

# Detectable intensity ranges per fault type
INTENSITY_BOUNDS = {
    "cpu_contention": (0.65, 1.0),
    "pcie_contention": (0.65, 1.0),
    "network_congestion": (0.65, 1.0),
    "noisy_neighbour": (0.75, 1.0),
    "ssd_saturation": (0.65, 1.0),
}


def get_split(run_id):
    if run_id <= 36:
        return "train"
    elif run_id <= 48:
        return "val"
    return "test"


def sample_intensity(fault_name, force_full=False):
    if force_full:
        return 1.0
    low, high = INTENSITY_BOUNDS[fault_name]
    return round(random.uniform(low, high), 2)


def build_run_schedule(run_id, split_local_idx):
    """
    Constructs a non-overlapping block schedule within an 8000 ms run.
    Each run contains:
      - 2 isolated single-fault blocks
      - 3 staggered 2-fault concurrent blocks (~500 ms overlap each)
      - 1 staggered 3-fault concurrent block (~500 ms overlap)
      - Baseline gaps before, between, and after blocks
    Cycling combinations by split_local_idx guarantees every split
    (train, val, test) covers all 5 single faults, all 10 pairs, and all 10 triples.
    """
    # Select balanced combinations for this run within its split
    iso_1 = FAULT_NAMES[(split_local_idx * 2) % len(FAULT_NAMES)]
    iso_2 = FAULT_NAMES[(split_local_idx * 2 + 1) % len(FAULT_NAMES)]

    pair_1 = ALL_PAIRS[(split_local_idx * 3) % len(ALL_PAIRS)]
    pair_2 = ALL_PAIRS[(split_local_idx * 3 + 1) % len(ALL_PAIRS)]
    pair_3 = ALL_PAIRS[(split_local_idx * 3 + 2) % len(ALL_PAIRS)]

    triple_1 = ALL_TRIPLES[split_local_idx % len(ALL_TRIPLES)]

    blocks = [
        ("isolated", [iso_1]),
        ("pair", list(pair_1)),
        ("triple", list(triple_1)),
        ("pair", list(pair_2)),
        ("isolated", [iso_2]),
        ("pair", list(pair_3)),
    ]
    random.shuffle(blocks)

    # Every 4th run uses full 1.0 intensity; others sample variable intensities
    force_full = (split_local_idx % 4 == 0)

    episodes = []
    cursor = 250 + random.randint(0, 80)  # initial baseline warm-up
    episode_id = 1

    for block_type, fault_group in blocks:
        group = fault_group.copy()
        random.shuffle(group)

        if block_type == "isolated":
            duration = 600
            fname = group[0]
            episodes.append({
                "episode_id": episode_id,
                "fault": fname,
                "start_ms": cursor,
                "duration_ms": duration,
                "intensity": sample_intensity(fname, force_full=force_full),
                "block_type": block_type,
            })
            episode_id += 1
            cursor += duration + 320 + random.randint(0, 60)

        elif block_type == "pair":
            # Staggered by 200 ms: 200 ms isolated A -> 500 ms A+B -> 200 ms isolated B
            duration = 700
            stagger = 200
            for idx, fname in enumerate(group):
                episodes.append({
                    "episode_id": episode_id,
                    "fault": fname,
                    "start_ms": cursor + idx * stagger,
                    "duration_ms": duration,
                    "intensity": sample_intensity(fname, force_full=force_full),
                    "block_type": block_type,
                })
                episode_id += 1
            cursor += duration + stagger + 350 + random.randint(0, 60)

        elif block_type == "triple":
            # Staggered by 150 ms: 150 ms 1-fault -> 150 ms 2-fault -> 500 ms 3-fault -> tails
            duration = 800
            stagger = 150
            for idx, fname in enumerate(group):
                episodes.append({
                    "episode_id": episode_id,
                    "fault": fname,
                    "start_ms": cursor + idx * stagger,
                    "duration_ms": duration,
                    "intensity": sample_intensity(fname, force_full=force_full),
                    "block_type": block_type,
                })
                episode_id += 1
            cursor += duration + 2 * stagger + 350 + random.randint(0, 60)

    return episodes


def schedule_episode(
    env,
    pipeline,
    episode,
    ground_truth,
    run_id,
    split,
):
    """Non-blocking SimPy process that launches one fault episode at start_ms."""
    start_ms = episode["start_ms"]
    if start_ms > 0:
        yield env.timeout(start_ms)

    actual_start = env.now
    fault_fn = FAULT_REGISTRY[episode["fault"]]

    yield env.process(
        fault_fn(
            env,
            pipeline,
            episode["duration_ms"],
            intensity=episode["intensity"],
        )
    )

    actual_end = env.now
    ground_truth.append({
        "run_id": run_id,
        "split": split,
        "episode_id": episode["episode_id"],
        "block_type": episode["block_type"],
        "fault": episode["fault"],
        "intensity": episode["intensity"],
        "start_time": round(actual_start, 3),
        "end_time": round(actual_end, 3),
    })


def run_experiment(run_id, seed, split, split_local_idx):
    random.seed(seed)

    env = simpy.Environment()
    pipeline = Pipeline(env)

    telemetry_latency = []
    telemetry_queues = []
    ground_truth = []

    # Normal application workload
    env.process(
        generate_requests(
            env,
            pipeline,
            telemetry_latency,
            rate_per_sec=WORKLOAD_RATE,
        )
    )

    # 1 ms queue-depth sampler
    env.process(
        sample_queues(
            env,
            pipeline,
            telemetry_queues,
        )
    )

    # Launch all concurrent/isolated fault episodes asynchronously
    episodes = build_run_schedule(run_id, split_local_idx)
    for ep in episodes:
        env.process(
            schedule_episode(
                env,
                pipeline,
                ep,
                ground_truth,
                run_id,
                split,
            )
        )

    env.run(until=SIM_TIME)

    lat_df = pd.DataFrame(telemetry_latency)
    q_df = pd.DataFrame(telemetry_queues)

    lat_df["run_id"] = run_id
    lat_df["split"] = split
    q_df["run_id"] = run_id
    q_df["split"] = split

    ground_truth.sort(key=lambda r: (r["start_time"], r["episode_id"]))

    run_meta = {
        "run_id": run_id,
        "seed": seed,
        "split": split,
        "num_episodes": len(ground_truth),
        "requests_completed": len(lat_df),
        "mean_latency_ms": round(lat_df["latency_ms"].mean(), 3) if len(lat_df) else 0.0,
        "p99_latency_ms": round(lat_df["latency_ms"].quantile(0.99), 3) if len(lat_df) else 0.0,
    }

    return lat_df, q_df, ground_truth, run_meta


def main():
    all_latency = []
    all_queues = []
    all_ground_truth = []
    all_run_meta = []

    split_counters = {"train": 0, "val": 0, "test": 0}

    for i in range(NUM_RUNS):
        run_id = i + 1
        seed = BASE_SEED + run_id
        split = get_split(run_id)
        local_idx = split_counters[split]
        split_counters[split] += 1

        lat_df, q_df, gt, meta = run_experiment(run_id, seed, split, local_idx)

        all_latency.append(lat_df)
        all_queues.append(q_df)
        all_ground_truth.extend(gt)
        all_run_meta.append(meta)

        if run_id % 10 == 0 or run_id == 1:
            print(
                f"Completed Run {run_id:02d}/{NUM_RUNS} "
                f"[{split:5s}] | episodes={meta['num_episodes']} "
                f"| completed_reqs={meta['requests_completed']} "
                f"| p99={meta['p99_latency_ms']} ms"
            )

    latency_df = pd.concat(all_latency, ignore_index=True)
    queues_df = pd.concat(all_queues, ignore_index=True)
    ground_truth_df = pd.DataFrame(all_ground_truth)
    run_meta_df = pd.DataFrame(all_run_meta)

    latency_df.to_csv("output/multilabel_fault_latency.csv", index=False)
    queues_df.to_csv("output/multilabel_fault_queues.csv", index=False)
    ground_truth_df.to_csv("output/multilabel_fault_ground_truth.csv", index=False)
    run_meta_df.to_csv("output/multilabel_run_metadata.csv", index=False)

    print("\n" + "=" * 55)
    print("MULTI-LABEL DATASET GENERATION COMPLETE")
    print("=" * 55)
    print(f"Total runs         : {NUM_RUNS} (train={split_counters['train']}, val={split_counters['val']}, test={split_counters['test']})")
    print(f"Queue records      : {len(queues_df)}")
    print(f"Latency records    : {len(latency_df)}")
    print(f"Fault episodes     : {len(ground_truth_df)}")
    print("\nEpisodes per fault type:")
    print(ground_truth_df["fault"].value_counts().to_string())
    print("\nEpisodes per split and fault type:")
    print(pd.crosstab(ground_truth_df["split"], ground_truth_df["fault"]).to_string())


if __name__ == "__main__":
    main()