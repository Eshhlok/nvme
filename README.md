# Telemetry Fingerprinting of Resource Interference in Disaggregated NVMe-over-Fabrics Storage

Discrete-event simulation, feature extraction, machine learning diagnosis, and temporal dependency analysis pipeline for isolated single-fault interference localization in a 7-stage disaggregated NVMe-over-Fabrics (NVMe-oF) storage path.

> **Important Note on Data Origin:** All telemetry, queue lengths, latencies, and resource occupancy values produced by this repository are **simulated** via SimPy discrete-event modeling and are **not measured from physical NVMe-oF hardware**.

## Tested Environment

- **Python:** 3.11.9
- **Core Packages:** `simpy==4.1.2`, `numpy==2.4.6`, `pandas==3.0.5`, `scipy==1.17.1`, `scikit-learn==1.9.0`, `xgboost==3.2.0`, `statsmodels==0.15.0`, `torch==2.14.0`, `torch-geometric==2.8.0.post1`, `joblib==1.6.0`, `matplotlib==3.11.1`

## Repository Structure

### Core Simulation Modules *(imported automatically; do not run directly)*
- `pipeline.py` — 7-stage unbounded FIFO `simpy.Resource` pipeline (`host_cpu` cap. 4, `host_pcie` cap. 2, `host_nic` cap. 2, `network` cap. 1, `target_nic` cap. 2, `target_pcie` cap. 2, `ssd` cap. 1) with exponential service-time generator.
- `workload.py` — Poisson I/O request generator (`50 req/s`), release-before-acquire stage traversal (no hold-and-wait; mean service times: `0.20, 0.10, 0.15, 0.50, 0.15, 0.10, 1.00 ms`), and per-request end-to-end latency logging (`finish_time - arrive_time`).
- `random_faults.py` — **Active** timed fault-injection module invoked by `generate_dataset.py`:
  - `timed_cpu`: 4 hogs, up to `100 ms` hold, **no rest** between holds.
  - `timed_pcie`: 2 hogs, up to `10 ms` hold, `1 ms` trailing rest.
  - `timed_ssd`: 1 hog, up to `5 ms` hold, `1 ms` trailing rest.
  - `timed_network`: 1 hog, up to `3 ms` hold, `1 ms` trailing rest.
  - `timed_noisy_neighbour`: Poisson traffic at `1,500 req/s` through `target_nic` (`1.00 ms` exp.) and `target_pcie` (`1.00 ms` exp.); spawning stops at episode `end`, while in-flight requests drain naturally.
  - Timed holds clip to `min(hog_time_ms, max(0, end - env.now))` after slot acquisition; trailing `1 ms` rests can shift recorded coroutine durations up to ~`601.06 ms`.
- `faults.py` — Standalone legacy single-fault infinite-loop primitives with different defaults (`cpu_contention`: `num_hogs=3`; `pcie_contention`: `hog_time_ms=3`). **Not called** by `generate_dataset.py`.
- `telemetry.py` — `1 ms` waiting-queue-length sampler (`len(resource.queue)`, excluding in-service requests).

### Reproduction Scripts *(run in order from the repository root)*
1. `generate_dataset.py`
2. `extract_overlap_features.py`
3. `build_gnn_dataset.py`
4. `phase1_cv_and_audits.py`
5. `gnn_node_attribution.py`
6. `granger_prepare.py`
7. `granger_casuality_v2.py` *(exact filename spelling preserved)*
8. `granger_fdr.py`
9. `granger_relationship_summary.py`
10. `phase1b_random_onset.py`
11. `phase2_experiments.py`

## Setup

Create a virtual environment inside the repository root and install the pinned dependencies:

**Windows (Command Prompt / PowerShell):**
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Reproduce All Pipeline Outputs

With the virtual environment activated, run from the repository root:

```text
python -c "import os; os.makedirs('output', exist_ok=True)"
python generate_dataset.py
python extract_overlap_features.py
python build_gnn_dataset.py
python -u phase1_cv_and_audits.py
python -u gnn_node_attribution.py
python granger_prepare.py
python granger_casuality_v2.py
python granger_fdr.py
python granger_relationship_summary.py
python -u phase1b_random_onset.py
python -u phase2_experiments.py
```

*(Optionally redirect console-printing scripts to save logs, e.g., `python -u phase1_cv_and_audits.py > output/phase1_results.txt`.)*

## Script, Seed, and Output Reference

| Step | Script | Seed(s) | Primary Output(s) | Manuscript Component |
| ---: | :--- | :--- | :--- | :--- |
| 1 | `generate_dataset.py` | `BASE_SEED=1000` (`1001–1030`) | `output/all_fault_queues.csv`, `output/all_fault_latency.csv`, `output/all_fault_ground_truth.csv` | 30 simulated runs, `5,000 ms` horizon (`t = 1–4,999 ms` sampled), five `600 ms` episodes with `100 ms` gaps |
| 2 | `extract_overlap_features.py` | Deterministic | `output/overlap_fault_features.csv` | 1,500 non-overlapping `100 ms` windows (`>= 50%` overlap rule; 63 queue + 5 latency features) |
| 3 | `build_gnn_dataset.py` | Deterministic | `output/gnn_dataset.pt` | 7-node bidirectional topology graphs (9 features per node; overwrites tracked `.pt` file) |
| 4 | `phase1_cv_and_audits.py` | `SEED=42` | Console | Leak-free 5-fold `GroupKFold` CV (nested XGBoost, inner-val early-stopped GCN, RF, baselines), per-class F1, and 2,000-resample run-level bootstrap 95% CIs |
| 5 | `gnn_node_attribution.py` | `SEED=42` | `output/gnn_node_attribution.csv` | Single-node zero-feature occlusion attribution for the GCN |
| 6 | `granger_prepare.py` | Deterministic | `output/granger_windows.csv` | Episode windows with `<= 100 ms` padding, excluding samples inside adjacent active episodes |
| 7 | `granger_casuality_v2.py` | Deterministic | `output/granger_results_v2.csv` | Pairwise Granger F-tests (first differences) across 42 ordered queue pairs at lags `1, 5, 10, 20 ms` |
| 8 | `granger_fdr.py` | Deterministic | `output/granger_results_fdr.csv` | Benjamini–Hochberg FDR correction (`q < 0.05`) across valid tests |
| 9 | `granger_relationship_summary.py` | Deterministic | `output/granger_relationship_summary.csv` | Run-level consistency summary of Granger-predictive relationships |
| 10 | `phase1b_random_onset.py` | `BASE_SEED=2000`; models/CI `42` | `output/random_onset_features.csv` + Console | `Uniform[50, 150) ms` randomized-onset transfer, in-regime CV, and interior vs. boundary window accuracy |
| 11 | `phase2_experiments.py` | Exp. 2A `3000 + int(tier*100)*100 + run_id`; XGB `42` | `output/experiment_2a_window_features.csv`, `experiment_2a_diagnostic_summary.csv`, `experiment_2a_stage_utilization.csv`, `experiment_2b_workload_summary.csv`, `experiment_2b_stage_utilization.csv`, `experiment_2b_window_features.csv` + Console | Weak-intensity queue vs. active-server occupancy diagnostic and arrival-rate / read–write scaling |

## Limitations & Scope Notes

- **Scope:** Mutually exclusive single-fault interference episodes between one initiator and one target; unbounded FIFO queues omit finite buffer drops, back-pressure, and flow-control credits; requests still in flight at `5,000 ms` are excluded from `output/all_fault_latency.csv`.
- **Standalone revision scripts not included:** Three post-review diagnostic checks reported in the revision response (zero-completion and `6.25 ms` latency-alarm audit, telemetry-degradation reproduction suite for `missing_50`/`missing_80`/`jitter_025`/`sample_50ms`, and paired bootstrap / exact McNemar comparisons across models) are documented by parameters and protocol in the revision response rather than shipped as standalone `.py` scripts.
- **Pre-generated figures:** Static `.png` files under `output/` predate the final December 2026 CSV regeneration and are not regenerated by the 11 scripts above.
- **Terminology:** Granger tests capture temporal predictive precedence between queue series rather than direct physical causation.