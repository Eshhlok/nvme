# Multi-Label Telemetry Fingerprinting for Concurrent Resource Interference in Disaggregated NVMe-oF Storage

Discrete-event simulation, multi-label machine learning localization, causal masking diagnostics, and interactive observability console for diagnosing **concurrent resource interference** across a 7-stage disaggregated NVMe-over-Fabrics (NVMe-oF) storage pipeline.

## Overview

In shared NVMe-oF storage infrastructure, multiple resource bottlenecks frequently overlap in time—such as initiator CPU contention colliding with fabric congestion or target SSD saturation. Single-label classifiers assume at most one fault is active per window, forcing false either/or predictions during concurrent episodes.

This framework models a **7-stage end-to-end NVMe-oF pipeline** (`Host CPU -> Host PCIe -> Host NIC -> Network Fabric -> Target NIC -> Target PCIe -> NVMe SSD`) in SimPy and trains a **physically ordered XGBoost Classifier Chain** over 63 multi-scale queue features extracted from `100 ms` telemetry windows (`1 ms` polling resolution).

### Fault Taxonomy (5 Concurrent Interference Classes)
1. **CPU Contention (`cpu_contention`):** Initiator host CPU core saturation delaying I/O submission.
2. **PCIe Contention (`pcie_contention`):** Initiator host PCIe root-complex bus contention.
3. **Network Congestion (`network_congestion`):** Fabric switch/link bandwidth saturation.
4. **Noisy Neighbour (`noisy_neighbour`):** Competing tenant traffic flooding Target NIC and Target PCIe queues.
5. **SSD Saturation (`ssd_saturation`):** Backend NVMe flash controller queue saturation.

---

## Key Benchmark Results (Primary Untuned Threshold `t = 0.50`)

### Phase 1: Leak-Free Held-Out Test Set (Runs 49–60, `N = 960` Windows)
| Model | Macro-F1 (95% Run-Clustered CI) | Micro-F1 | Exact-Match Subset (95% CI) | Hamming Loss |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost Classifier Chain (`t=0.50`)** | **0.9108 `[0.8884, 0.9301]`** | **0.9148** | **0.8438 `[0.8094, 0.8760]`** | **0.0327** |
| XGBoost Binary Relevance (`t=0.50`) | 0.9061 `[0.8832, 0.9255]` | 0.9104 | 0.8385 `[0.8052, 0.8708]` | 0.0344 |
| Random Forest Multi-Output (`t=0.50`) | 0.9036 `[0.8819, 0.9222]` | 0.9069 | 0.8344 `[0.8042, 0.8625]` | 0.0352 |
| Stage-Threshold Heuristic Rule (Train-Fit) | 0.8781 `[0.8482, 0.9034]` | 0.8777 | 0.7885 `[0.7521, 0.8229]` | 0.0500 |
| Latency-Only XGBoost (`t=0.50`) | 0.4021 `[0.3736, 0.4272]` | 0.4832 | 0.4562 `[0.4365, 0.4760]` | 0.1619 |

### Phase 2: Robustness & Generalization Suite
* **5-Fold Run-Grouped Cross-Validation (`N = 4,800` Windows, All 60 Runs):** `0.9175 +/- 0.0089` Macro-F1 (`0.9180 [0.9105, 0.9248]` pooled CI, `0.8575` Exact-Match, `0.0307` Hamming Loss).
* **Asymmetric Upstream-to-Downstream Signal Masking:** Quantified causal starvation where upstream bottlenecks throttle request arrival at downstream single-slot stages (`SSD | PCIe` recall = `0.57`, `-0.29` vs. isolated; `Network | CPU` recall = `0.68`, `-0.19` vs. isolated), while upstream and target-flood faults remain `0.88–1.00`.
* **Zero-Shot Leave-Combination-Out Generalization:** Recovers unseen multi-fault combinations never observed during training (`0.9738` Micro-F1 on unseen 3-fault `CPU + PCIe + Noisy Neighbour`; `0.9037` on `PCIe + SSD`).
* **Episode Diagnosis Latency:** Median detection occurs within `77.5–138.0 ms` (at the first `100 ms` telemetry window boundary) across both isolated and concurrent episodes.

---

## Repository Structure

```text
├── pipeline.py                         # 7-stage SimPy NVMe-oF storage pipeline model
├── workload.py                         # Stochastic NVMe-oF I/O arrival generator
├── telemetry.py                        # 1 ms queue depth & end-to-end latency collector
├── random_faults.py                    # Parameterized interference injectors (0.65x-1.0x intensity)
├── generate_multilabel_dataset.py      # 60-run concurrent fault scheduler & 63-feature extractor
├── train_multilabel.py                 # Leak-free training, bootstrap CIs & baseline comparisons
├── analyze_multilabel_diagnostics.py   # Boundary-confound isolation, masking matrix & latency analysis
├── generate_bonus_charts.py            # Run #60 timeline, feature importance & intensity comparison
├── run_phase2_robustness.py            # 5-fold CV, leave-combo-out, intensity & CPU slice sweeps
├── plot_phase2_robustness.py           # Phase 2 robustness figure generator
├── dashboard.py                        # Interactive Streamlit & Plotly observability console
├── requirements.txt                    # Python dependencies
└── output/                             # Saved summary metrics (.csv), model bundle & 11 figures (.png)