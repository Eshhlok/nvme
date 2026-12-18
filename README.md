# Telemetry Fingerprinting of Resource Interference in Disaggregated NVMe-over-Fabrics Storage

Discrete-event simulation, feature extraction, machine learning diagnosis, and temporal dependency analysis pipeline for isolated single-fault interference localization in a 7-stage disaggregated NVMe-over-Fabrics (NVMe-oF) storage path.

## Tested Environment

- **Python:** 3.11.9
- **Core Packages:** `simpy==4.1.2`, `numpy==2.4.6`, `pandas==3.0.5`, `scipy>=1.13.0`, `scikit-learn==1.9.0`, `xgboost==3.2.0`, `statsmodels==0.15.0`, `torch==2.14.0`, `torch-geometric==2.8.0.post1`, `joblib>=1.4.0`

## Repository Structure

### Core Simulation Modules *(imported automatically; do not run directly)*
- `pipeline.py` — 7-stage FIFO NVMe-oF queueing pipeline (`host_cpu`, `host_pcie`, `host_nic`, `network`, `target_nic`, `target_pcie`, `ssd`).
- `workload.py` — Poisson I/O request generator and stage traversal logic.
- `faults.py` / `random_faults.py` — Timed fault injection primitives (`cpu_contention`, `pcie_contention`, `network_congestion`, `noisy_neighbour`, `ssd_saturation`).
- `telemetry.py` — 1 ms resolution queue-depth and request-latency telemetry samplers.

### Reproduction Scripts *(run in order)*
1. `generate_dataset.py`
2. `extract_overlap_features.py`
3. `build_gnn_dataset.py`
4. `phase1_cv_and_audits.py`
5. `granger_prepare.py`
6. `granger_casuality_v2.py`
7. `granger_fdr.py`
8. `granger_relationship_summary.py`
9. `phase1b_random_onset.py`
10. `phase2_experiments.py`

## Setup

Clone the repository, move into the project root, create a virtual environment, and install dependencies:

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

## Reproduce All Results (One Go)

With the virtual environment activated, run the block below from the repository root to execute the entire pipeline sequentially from raw simulation to all evaluation tables (works in Windows CMD, PowerShell, and Bash/macOS):

```text
python -c "import os; os.makedirs('output', exist_ok=True)"
python generate_dataset.py
python extract_overlap_features.py
python build_gnn_dataset.py
python -u phase1_cv_and_audits.py
python granger_prepare.py
python granger_casuality_v2.py
python granger_fdr.py
python granger_relationship_summary.py
python -u phase1b_random_onset.py
python -u phase2_experiments.py
```

*(Optionally redirect any console-printing script to save logs, e.g., `python -u phase2_experiments.py > output/phase2_results.txt`.)*

## Script and Output Reference

| Step | Script | Primary Output | Manuscript Component |
| ---: | :--- | :--- | :--- |
| 1 | `generate_dataset.py` | `output/all_fault_queues.csv`, `output/all_fault_latency.csv`, `output/all_fault_ground_truth.csv` | 30 simulated runs (seeds `1001–1030`), 5 s each, five 600 ms episodes with 100 ms gaps (Section 3.4) |
| 2 | `extract_overlap_features.py` | `output/overlap_fault_features.csv` | 1,500 non-overlapping 100 ms windows (`>= 50%` overlap label rule; 63 queue + 5 latency features; Section 4.2) |
| 3 | `build_gnn_dataset.py` | `output/gnn_dataset.pt` | 7-node bidirectional topology graphs (9 features per node; Section 4.4) |
| 4 | `phase1_cv_and_audits.py` | Console (~10 min CPU) | Zero-completion & latency-alarm audit (`6.25 ms` at 5% FAR), leak-free 5-fold `GroupKFold` CV (nested XGBoost, inner-val early-stopped GCN, RF, baselines), and 2,000-resample run-level bootstrap 95% CIs (Table 3) |
| 5 | `granger_prepare.py` | Clamped episode series | Extracts episode windows with `<= 100 ms` padding, excluding samples inside adjacent active episodes (Section 4.6) |
| 6 | `granger_casuality_v2.py` | `output/granger_results_v2.csv` | Pairwise Granger F-tests (first differences) across 42 ordered queue pairs at lags `1, 5, 10, 20 ms` |
| 7 | `granger_fdr.py` | `output/granger_results_fdr.csv` | Benjamini–Hochberg FDR correction (`q < 0.05`) across valid tests |
| 8 | `granger_relationship_summary.py` | `output/granger_relationship_summary.csv` | Run-level consistency summary of Granger-predictive relationships (Table 4) |
| 9 | `phase1b_random_onset.py` | Console | `Uniform[50, 150) ms` randomized-onset evaluation: aligned-to-random transfer, in-regime CV, and interior (`100%`) vs. boundary (`50–99%`) window accuracy (Section 4.7) |
| 10 | `phase2_experiments.py` | Console (~2 min CPU) | Weak-intensity queue-depth vs. active-server occupancy (`stage.count`) diagnostic (`25–100%`) and arrival-rate (`25–350 req/s`) / read–write asymmetry scaling (Section 4.8) |

## Notes

- **Scope:** This repository models mutually exclusive single-fault interference episodes between one initiator and one target using fixed random seeds for reproducibility.
- **Terminology:** Granger tests capture temporal predictive precedence between queue series rather than direct physical causation.