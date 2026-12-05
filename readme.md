# Multi-Label Telemetry Fingerprinting for Concurrent Resource Interference in Disaggregated NVMe-oF Storage

Discrete-event simulation, multi-label machine learning localization, causal masking diagnostics, and interactive observability console for diagnosing **concurrent resource interference** across a 7-stage disaggregated NVMe-over-Fabrics (NVMe-oF) storage pipeline.

## Key Findings & Benchmark Results (Primary Untuned Threshold `t = 0.50`)

### 1. Held-Out Test Set Performance (Runs 49–60, `N = 960` Windows)
| Model | Macro-F1 (95% Run-Clustered CI) | Micro-F1 (95% CI) | Exact-Match (95% CI) | Hamming Loss |
| :--- | :---: | :---: | :---: | :---: |
| Stage-Threshold Rule (train-fit) | `0.8825 [0.8565, 0.9033]` | `0.8891 [0.8689, 0.9090]` | `0.8021 [0.7708, 0.8333]` | `0.0435` |
| Latency-Only XGBoost (t=0.50) | `0.3892 [0.3543, 0.4188]` | `0.4528 [0.4050, 0.5046]` | `0.4667 [0.4448, 0.4896]` | `0.1692` |
| Random Forest Multi-Output (t=0.50) | `0.9035 [0.8781, 0.9209]` | `0.9075 [0.8921, 0.9209]` | `0.8323 [0.8052, 0.8552]` | `0.0360` |
| XGB Binary Relevance (t=0.50) | `0.9078 [0.8831, 0.9267]` | `0.9122 [0.8935, 0.9286]` | `0.8406 [0.8115, 0.8677]` | `0.0340` |
| XGB Classifier Chain (t=0.50) | `0.9062 [0.8791, 0.9257]` | `0.9108 [0.8902, 0.9275]` | `0.8406 [0.8073, 0.8677]` | `0.0346` |

#### Paired Run-Clustered Bootstrap Macro-F1 Differences
| Model Pair Comparison | Δ Macro-F1 | 95% Run-Clustered CI | Statistically Distinct? |
| :--- | :---: | :---: | :---: |
| XGB Classifier Chain - XGB Binary Relevance | `-0.0017` | `[-0.0076, +0.0036]` | No (Indistinguishable) |
| XGB Classifier Chain - Random Forest | `+0.0027` | `[-0.0061, +0.0124]` | No (Indistinguishable) |
| XGB Classifier Chain - Stage-Threshold Rule | `+0.0237` | `[+0.0075, +0.0379]` | Yes (ML > Rule) |

The three learned tree ensembles are **statistically indistinguishable** from one another (all pairwise 95% CIs span zero). The substantive finding is that supervised multi-label ML outperforms the train-fitted per-stage queue threshold rule by **~0.03 Macro-F1**, driven primarily by downstream **SSD** and **Network** where upstream cascade bursts trigger false alarms in single-stage thresholds, whereas **CPU**, **PCIe**, and **Noisy Neighbour** are already near ceiling under the rule.

---

### 2. Unconfounded Concurrency Scaling & Independence Baseline (Full-Coverage `100 ms` Windows)
| Full-Coverage Test Slice | Windows | Macro-F1 | Exact-Match | Window FPR (0-Fault) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (0 faults, full-cov) | 288 | — | `0.9861` | `0.0139` |
| Isolated (1 fault, full-cov all int) | 204 | `0.9554` | `0.9167` | — |
| Concurrent Pairs (2 faults, full-cov all int) | 156 | `0.9354` | `0.7949` | — |
| Concurrent Triples (3 faults, full-cov all int) | 48 | `0.9177` | `0.6667` | — |
| Concurrent All (>=2, full-cov all int) | 204 | `0.9313` | `0.7647` | — |
| Isolated (full-cov, 1.0x intensity only) | 52 | `0.9607` | `0.9231` | — |
| Concurrent All (full-cov, 1.0x intensity only) | 51 | `0.9427` | `0.8235` | — |
| Isolated (full-cov, 0.65-0.99x variable int) | 152 | `0.9552` | `0.9145` | — |
| Concurrent All (full-cov, 0.65-0.99x variable int) | 153 | `0.9272` | `0.7451` | — |

| Full-Coverage Regime | Windows | Observed Exact-Match | Independence Baseline | Excess Concurrency Drop |
| :--- | :---: | :---: | :---: | :---: |
| Isolated (1 fault) | 204 | `0.9167` | `0.9234` | `+0.0068` |
| Concurrent Pairs (2 faults) | 156 | `0.7949` | `0.8644` | `+0.0695` |
| Concurrent Triples (3 faults) | 48 | `0.6667` | `0.8124` | `+0.1457` |

---

### 3. Upstream-to-Downstream Signal Masking (20 Ordered Pairs, Benjamini–Hochberg FDR)
| Target Fault | Active Partner | Recall (With / Without) | Δ Recall (95% CI) | BH q (Unadj.) | BH q (Intensity-Ctrl.) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| PCIe | CPU | `1.00` / `0.95` | `+0.05 [+0.0200, +0.0796]` | `0.010` | `0.020` |
| SSD | PCIe | `0.57` / `0.86` | `-0.29 [-0.4480, -0.0852]` | `0.010` | `0.225` |
| PCIe | SSD | `1.00` / `0.96` | `+0.04 [+0.0162, +0.0742]` | `0.040` | `0.030` |
| CPU | SSD | `1.00` / `0.96` | `+0.04 [+0.0087, +0.0762]` | `0.040` | `0.044` |

After restricting to full-coverage windows and applying Benjamini–Hochberg FDR correction across all 20 ordered pairs, **only SSD masked by PCIe** remains statistically significant; **Network | CPU** (CI includes zero) and **Network | PCIe** do not survive multiple-testing correction.

---

### 4. Episode Diagnosis Latency (Valid Positive Window Rule: `y_fault == 1` & `pred == 1`)
| Model | Episode Recall | 1st-Valid-Window Hit | Median Latency (ms) | IQR (ms) | P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stage-Threshold Rule (train-fit) | `1.0000` | `0.8864` | `105.0` | `77.0-135.2` | `223.9` |
| Latency-Only XGBoost (t=0.50) | `0.7121` | `0.3788` | `147.0` | `105.0-259.0` | `592.9` |
| Random Forest Multi-Output (t=0.50) | `1.0000` | `0.8864` | `105.5` | `79.8-135.2` | `185.2` |
| XGB Binary Relevance (t=0.50) | `1.0000` | `0.8636` | `106.0` | `83.0-136.0` | `192.9` |
| XGB Classifier Chain (t=0.50) | `1.0000` | `0.8561` | `106.0` | `83.0-136.0` | `209.8` |

---

### 5. All-Dataset 5-Fold Run-Grouped Cross-Validation (Runs 1–60, `N = 4,800` Windows)
| Model | 5-Fold Macro-F1 (Mean ± SD) | Pooled Macro-F1 (95% CI) | Pooled Exact-Match (95% CI) | Hamming Loss |
| :--- | :---: | :---: | :---: | :---: |
| Stage-Threshold Rule (fold-fit) | `0.8946 +/- 0.0111` | `0.8961 [0.8877, 0.9037]` | `0.8179 [0.8078, 0.8283]` | `0.0407` |
| Latency-Only XGBoost (t=0.50) | `0.3687 +/- 0.0175` | `0.3702 [0.3556, 0.3832]` | `0.4592 [0.4485, 0.4702]` | `0.1691` |
| Random Forest Multi-Output (t=0.50) | `0.9135 +/- 0.0074` | `0.9141 [0.9068, 0.9209]` | `0.8515 [0.8415, 0.8612]` | `0.0322` |
| XGB Binary Relevance (t=0.50) | `0.9184 +/- 0.0052` | `0.9189 [0.9119, 0.9251]` | `0.8588 [0.8483, 0.8683]` | `0.0306` |
| XGB Classifier Chain (t=0.50) | `0.9186 +/- 0.0052` | `0.9188 [0.9113, 0.9253]` | `0.8588 [0.8477, 0.8690]` | `0.0307` |

---

### 6. Run-Disjoint Leave-Combination-Out Zero-Shot Generalization (`XGB Classifier Chain, t = 0.50`)
| Held-Out Combination | Test Windows | Zero-Shot Exact-Match | Zero-Shot Micro-F1 | Hamming Loss | Component Recalls |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `CPU+Network` | 81 | `0.4938` | `0.8429` | `0.1086` | `CPU=0.91, Network=0.54` |
| `PCIe+SSD` | 73 | `0.6164` | `0.8872` | `0.0822` | `PCIe=0.84, SSD=0.78` |
| `Network+SSD` | 69 | `0.4928` | `0.8205` | `0.1217` | `Network=0.68, SSD=0.71` |
| `CPU+PCIe+NoisyNeigh` | 32 | `0.8125` | `0.9688` | `0.0375` | `CPU=1.00, PCIe=0.91, NoisyNeigh=1.00` |

---

## Repository Structure

```text
├── common.py                           # Shared fault taxonomy, XGB/RF hyperparameters & JSON threshold rule
├── pipeline.py                         # 7-stage SimPy NVMe-oF storage pipeline model
├── workload.py                         # Stochastic NVMe-oF I/O arrival generator
├── telemetry.py                        # 1 ms queue depth & end-to-end latency collector
├── random_faults.py                    # Parameterized interference injectors (0.65x–1.0x intensity)
├── generate_multilabel_dataset.py      # 60-run concurrent fault scheduler (writes raw 1 ms logs)
├── extract_multilabel_features.py      # 100 ms windowing, coverage tracking & 63-feature extractor
├── train_multilabel.py                 # Run-split model training & JSON threshold calibration
├── evaluate_multilabel.py              # Bootstrap CIs, BH-corrected masking, independence & error breakdown
├── analyze_multilabel_diagnostics.py   # Phase 1 publication figure generator
├── generate_bonus_charts.py            # Run #60 timeline, feature importance & intensity comparison
├── run_phase2_robustness.py            # 5-fold CV, run-disjoint LCO, intensity & CPU slice sweeps
├── plot_phase2_robustness.py            # Phase 2 robustness figure generator
├── generate_readme.py                  # Auto-generates README benchmark tables directly from output/*.csv
├── dashboard.py                        # Interactive Streamlit & Plotly observability console
├── run_all.sh                          # End-to-end reproduction script
├── requirements.txt                    # Pinned Python dependencies
├── legacy/                             # Archived single-label baseline & Granger/GNN scripts
└── output/                             # Saved summary metrics (.csv), JSON thresholds & figures (.png)
```

## Quickstart

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
bash run_all.sh
streamlit run dashboard.py
```
