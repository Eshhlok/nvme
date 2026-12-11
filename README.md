# Multi-Label Telemetry Fingerprinting for Concurrent Resource Interference in Disaggregated NVMe-oF Storage

Discrete-event simulation, multi-label machine learning localization, signal-masking diagnostics, and an interactive observability console for diagnosing **concurrent resource interference** across a 7-stage disaggregated NVMe-over-Fabrics (NVMe-oF) storage pipeline. **All results come from simulation with illustrative (uncalibrated) parameters.**

## Overview

In shared NVMe-oF storage infrastructure, multiple resource bottlenecks frequently overlap in time—such as initiator CPU contention colliding with fabric congestion or target SSD saturation. Single-label classifiers assume at most one fault is active per window, forcing false either/or predictions during concurrent episodes.

This framework models a **7-stage end-to-end NVMe-oF pipeline** (`Host CPU -> Host PCIe -> Host NIC -> Network Fabric -> Target NIC -> Target PCIe -> NVMe SSD`, unbounded FIFO `simpy.Resource` queues with capacities `[4, 2, 2, 1, 2, 2, 1]` and release-before-acquire stage handoff) in SimPy and evaluates multi-label classifiers trained on 63 multi-scale queue features extracted from `100 ms` telemetry windows (`1 ms` polling resolution) using a unified configuration (`common.py`).

### Fault Taxonomy & Methodological Notes
Each fault is a simulated background job or traffic source acting on one stage of the queueing model (for slot-holding faults, `intensity` scales the active duty cycle and terminates cleanly at the episode boundary; for `noisy_neighbour`, `intensity` scales the target-side Poisson arrival rate):
1. **CPU Contention (`cpu_contention`):** Background jobs hold the initiator host CPU slots. *Deviation from prior single-label study:* `timed_cpu` uses uniform `20 ms` hold slices across all intensities (`rest_ms = 0.0` at `1.0x`), whereas the earlier single-label study used `100 ms` holds at full strength (`1.0x`). This removes the intensity-vs-granularity confound in `host_cpu_q_transitions`.
2. **PCIe Contention (`pcie_contention`):** Background jobs hold the initiator host PCIe stage (`10 ms` holds, `2` hogs).
3. **Network Congestion (`network_congestion`):** A background job holds the fabric stage (`3 ms` holds, `1` hog).
4. **Noisy Neighbour (`noisy_neighbour`):** Competing tenant requests loading the Target NIC and Target PCIe queues (`1500 req/s` scaled by intensity).
5. **SSD Saturation (`ssd_saturation`):** A background job holds the SSD stage (`5 ms` holds, `1` hog).

> **Comparability Note:** The earlier single-label study's `97.1%` accuracy was evaluated on a single-fault dataset where at most one label was active per window. All metrics below are multi-label subset/per-label scores on a distinct concurrent-fault dataset and should not be compared directly to single-label accuracy.

---

## Key Benchmark Results (Primary Untuned Threshold `t = 0.50`)

### 1. In-Distribution Held-Out Test Performance (Runs 49–60, `N = 960` Windows)
| Model | Macro-F1 (95% Run-Clustered CI) | Micro-F1 | Exact-Match Subset (95% CI) | Hamming Loss |
| :--- | :---: | :---: | :---: | :---: |
| Stage-Threshold Rule (train-fit) | `0.8815 [0.8564, 0.9016]` | `0.8882` | `0.7990 [0.7677, 0.8313]` | `0.0440` |
| Latency-Only XGBoost (t=0.50) | `0.3844 [0.3528, 0.4128]` | `0.4500` | `0.4646 [0.4417, 0.4885]` | `0.1696` |
| Random Forest Multi-Output (t=0.50) | `0.9137 [0.8930, 0.9302]` | `0.9175` | `0.8479 [0.8198, 0.8729]` | `0.0323` |
| XGB Binary Relevance (t=0.50) | `0.9086 [0.8836, 0.9275]` | `0.9131` | `0.8438 [0.8146, 0.8688]` | `0.0335` |
| XGB Classifier Chain (t=0.50) | `0.9083 [0.8853, 0.9265]` | `0.9127` | `0.8438 [0.8167, 0.8677]` | `0.0338` |

#### Paired Run-Clustered Bootstrap Model Comparisons
| Pairwise Model Comparison | $\Delta$ Macro-F1 | 95% Run-Clustered CI | Statistically Distinct? |
| :--- | :---: | :---: | :---: |
| XGB Classifier Chain - XGB Binary Relevance | `-0.0003` | `[-0.0053, +0.0046]` | No (Tie) |
| XGB Classifier Chain - Random Forest | `-0.0054` | `[-0.0137, +0.0023]` | No (Tie) |
| XGB Classifier Chain - Stage-Threshold Rule | `+0.0268` | `[+0.0109, +0.0410]` | Yes |

The three learned tree ensembles (`XGB Classifier Chain`, `XGB Binary Relevance`, and `Random Forest`) are statistically tied within run-clustered confidence intervals, while `XGB Classifier Chain` outperforms the train-fitted `Stage-Threshold Rule` by `+0.0268` Macro-F1 (`[+0.0109, +0.0410]`) and outperforms `Latency-Only XGBoost` by more than `0.52` Macro-F1.

### 2. Per-Label Comparison of the Rule and the Learned Model (In-Distribution)
| Fault | Rule Prec / Rec / F1 | ML Prec / Rec / F1 | Rule FP -> ML FP | Rule FN -> ML FN | Rule FP w/ Other Fault Active |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CPU | `0.90 / 0.96 / 0.93` | `0.92 / 0.95 / 0.93` | `21 -> 18` | `8 -> 10` | `7/21` |
| PCIe | `0.93 / 0.97 / 0.95` | `0.94 / 0.95 / 0.94` | `14 -> 13` | `6 -> 10` | `10/14` |
| Network | `0.82 / 0.73 / 0.77` | `0.89 / 0.80 / 0.84` | `30 -> 19` | `50 -> 37` | `26/30` |
| NoisyNeigh | `0.93 / 0.99 / 0.96` | `0.97 / 1.00 / 0.99` | `13 -> 5` | `1 -> 0` | `5/13` |
| SSD | `0.80 / 0.79 / 0.79` | `0.89 / 0.79 / 0.84` | `33 -> 16` | `35 -> 34` | `25/33` |

The in-distribution ML gain is concentrated in the Network and SSD labels. Most of the rule's false positives for these labels occur while another fault is active (Network `26/30`, SSD `25/33`), which is *consistent with* static mean-queue cutoffs being confounded by other faults' queue effects. This table does not show which features the ML models use to avoid those errors.
* **SSD Saturation:** ML improves **precision** (`0.80 -> 0.89`, false positives `33 -> 16`) while recall is essentially unchanged (`0.79 -> 0.79`, misses `35 -> 34`).
* **Network Congestion:** ML improves **recall** (`0.73 -> 0.80`, misses `50 -> 37`) and also reduces false positives (`30 -> 19`).

### 3. Unseen-Combination Generalization & Stage-Restricted Feature Ablation (Headline Finding)
When evaluated via strict run-disjoint **Leave-Combination-Out** (`GroupKFold` by `run_id`, with all windows containing the held-out combination stripped from training runs), full 63-feature models generalize poorly to unseen 2-fault pairs—succeeding only on the `CPU + PCIe + NoisyNeigh` triple—whereas the `Stage-Threshold Rule` maintains ~`0.91` Micro-F1 across all combinations:

| Held-Out Unseen Combination | Model | Eval Windows | Micro-F1 | Exact-Match | Component Recalls |
| :--- | :--- | :---: | :---: | :---: | :--- |
| CPU + Network | Stage-Threshold Rule | 81 | `0.9097` | `0.7037` | `{'CPU': 0.9753, 'Network': 0.7654}` |
| CPU + Network | Random Forest | 81 | `0.6529` | `0.0247` | `{'CPU': 0.9383, 'Network': 0.037}` |
| CPU + Network | XGB Binary Relevance | 81 | `0.6883` | `0.1481` | `{'CPU': 0.8642, 'Network': 0.1852}` |
| CPU + Network | XGB Classifier Chain | 81 | `0.6444` | `0.0123` | `{'CPU': 0.8642, 'Network': 0.0864}` |
| Network + SSD | Stage-Threshold Rule | 69 | `0.9004` | `0.6957` | `{'Network': 0.8116, 'SSD': 0.8261}` |
| Network + SSD | Random Forest | 69 | `0.7222` | `0.2609` | `{'Network': 0.6377, 'SSD': 0.4928}` |
| Network + SSD | XGB Binary Relevance | 69 | `0.7103` | `0.2464` | `{'Network': 0.4638, 'SSD': 0.6377}` |
| Network + SSD | XGB Classifier Chain | 69 | `0.7222` | `0.2464` | `{'Network': 0.4638, 'SSD': 0.6667}` |
| PCIe + SSD | Stage-Threshold Rule | 73 | `0.9253` | `0.7397` | `{'PCIe': 0.9589, 'SSD': 0.8219}` |
| PCIe + SSD | Random Forest | 73 | `0.6422` | `0.0959` | `{'PCIe': 0.6164, 'SSD': 0.3425}` |
| PCIe + SSD | XGB Binary Relevance | 73 | `0.7769` | `0.4110` | `{'PCIe': 0.6575, 'SSD': 0.6301}` |
| PCIe + SSD | XGB Classifier Chain | 73 | `0.7967` | `0.3973` | `{'PCIe': 0.6712, 'SSD': 0.6712}` |
| CPU + PCIe + NoisyNeigh | Stage-Threshold Rule | 32 | `0.9208` | `0.5625` | `{'CPU': 1.0, 'PCIe': 0.9375, 'NoisyNeigh': 0.9688}` |
| CPU + PCIe + NoisyNeigh | Random Forest | 32 | `0.9738` | `0.8438` | `{'CPU': 1.0, 'PCIe': 0.9062, 'NoisyNeigh': 1.0}` |
| CPU + PCIe + NoisyNeigh | XGB Binary Relevance | 32 | `0.9688` | `0.8125` | `{'CPU': 1.0, 'PCIe': 0.9062, 'NoisyNeigh': 1.0}` |
| CPU + PCIe + NoisyNeigh | XGB Classifier Chain | 32 | `0.9688` | `0.8125` | `{'CPU': 1.0, 'PCIe': 0.9062, 'NoisyNeigh': 1.0}` |

Averaged across the four held-out combinations, `XGB Classifier Chain` (all 63 features) scores `0.7830` Micro-F1 versus `0.9141` for the `Stage-Threshold Rule`. This is *consistent with* the full-feature models learning combination-specific cross-stage patterns that do not transfer to unseen combinations; the add-back experiment below tests the role of cross-stage features directly. Which specific cross-stage features are responsible was not tested.

#### Phase 2D: Per-Label Stage-Restricted Feature Ablation (Unseen Combinations)
Restricting each label's XGBoost classifier strictly to its own stage's 9 queue features (`18` for Noisy Neighbour across Target NIC and Target PCIe) removes the cross-stage inputs. Averaged over the four held-out combinations, mean Micro-F1 is `0.9063` (stage-restricted) versus `0.7861` (all 63 features) and `0.9141` (rule). Restriction therefore largely closes the gap to the rule; the remaining difference is not statistically significant (see Phase 2E).

| Held-Out Combination | Model | Eval Windows | Micro-F1 | Exact-Match | Component Recalls |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CPU + Network | Stage-Threshold Rule | 81 | `0.9097` | `0.7037` | `{'CPU': 0.975, 'Network': 0.765}` |
| CPU + Network | XGB Binary Relevance (63 feat) | 81 | `0.6883` | `0.1481` | `{'CPU': 0.864, 'Network': 0.185}` |
| CPU + Network | XGB Stage-Restricted | 81 | `0.8754` | `0.5679` | `{'CPU': 0.938, 'Network': 0.667}` |
| Network + SSD | Stage-Threshold Rule | 69 | `0.9004` | `0.6957` | `{'Network': 0.812, 'SSD': 0.826}` |
| Network + SSD | XGB Binary Relevance (63 feat) | 69 | `0.7103` | `0.2464` | `{'Network': 0.464, 'SSD': 0.638}` |
| Network + SSD | XGB Stage-Restricted | 69 | `0.8826` | `0.6377` | `{'Network': 0.826, 'SSD': 0.754}` |
| PCIe + SSD | Stage-Threshold Rule | 73 | `0.9253` | `0.7397` | `{'PCIe': 0.959, 'SSD': 0.822}` |
| PCIe + SSD | XGB Binary Relevance (63 feat) | 73 | `0.7769` | `0.4110` | `{'PCIe': 0.658, 'SSD': 0.63}` |
| PCIe + SSD | XGB Stage-Restricted | 73 | `0.9130` | `0.7260` | `{'PCIe': 0.945, 'SSD': 0.781}` |
| CPU + PCIe + NoisyNeigh | Stage-Threshold Rule | 32 | `0.9208` | `0.5625` | `{'CPU': 1.0, 'PCIe': 0.938, 'NoisyNeigh': 0.969}` |
| CPU + PCIe + NoisyNeigh | XGB Binary Relevance (63 feat) | 32 | `0.9688` | `0.8125` | `{'CPU': 1.0, 'PCIe': 0.906, 'NoisyNeigh': 1.0}` |
| CPU + PCIe + NoisyNeigh | XGB Stage-Restricted | 32 | `0.9543` | `0.7188` | `{'CPU': 1.0, 'PCIe': 0.938, 'NoisyNeigh': 1.0}` |

#### Phase 2E: Off-Stage Feature Add-Back Curve
Adding off-stage feature groups back into each per-label classifier (`own` = own stage only, `own+1` / `own+3` = plus one / three other stages, `all` = all 7 stages) lowers unseen-combination Micro-F1 at each step, so off-stage features account for the generalization loss. 95% CIs resample whole runs (B = 5000).

| Variant | Micro-F1 | Micro-F1 95% CI | Exact-Match | Exact-Match 95% CI |
| :--- | :---: | :---: | :---: | :---: |
| rule | `0.9140` | `[0.8930, 0.9338]` | `0.6754` | `[0.6023, 0.7501]` |
| own | `0.9063` | `[0.8875, 0.9237]` | `0.6626` | `[0.5978, 0.7269]` |
| own+1 | `0.8862` | `[0.8685, 0.9026]` | `0.6070` | `[0.5609, 0.6538]` |
| own+3 | `0.8712` | `[0.8513, 0.8887]` | `0.5992` | `[0.5504, 0.6488]` |
| all | `0.7860` | `[0.7547, 0.8156]` | `0.4045` | `[0.3413, 0.4719]` |

| A | B | Delta Micro-F1 | 95% CI | Excludes Zero |
| :--- | :---: | :---: | :---: | :---: |
| own | all | `+0.1203` | `[+0.0963, +0.1445]` | Yes |
| own | rule | `-0.0077` | `[-0.0215, +0.0058]` | No |
| all | rule | `-0.1280` | `[-0.1577, -0.0983]` | Yes |
| own+1 | own | `-0.0202` | `[-0.0267, -0.0135]` | Yes |
| own+1 | all | `+0.1001` | `[+0.0794, +0.1206]` | Yes |
| own+3 | all | `+0.0852` | `[+0.0663, +0.1043]` | Yes |

#### Phase 2F: In-Distribution Accuracy vs. Compositional Generalization Trade-Off (5-Fold CV)
Stage restriction trades a small in-distribution reduction for much better generalization to unseen combinations (Phase 2D/2E). Stage restriction costs about `1.4` Macro-F1 points in-distribution. *(Note: stage restriction encodes the same fault-to-stage mapping prior as the rule, so it is a design lesson about causal locality, not unsupervised stage discovery.)*

| Model | Macro-F1 | Macro-F1 95% CI | Exact-Match | Exact-Match 95% CI |
| :--- | :---: | :---: | :---: | :---: |
| rule | `0.8961` | `[0.8879, 0.9040]` | `0.8179` | `[0.8069, 0.8290]` |
| all63_BR | `0.9189` | `[0.9121, 0.9254]` | `0.8588` | `[0.8481, 0.8688]` |
| stage_restricted | `0.9051` | `[0.8978, 0.9119]` | `0.8377` | `[0.8271, 0.8479]` |

| A | B | Delta | 95% CI |
| :--- | :---: | :---: | :---: |
| stage_restricted | all63_BR | `-0.0138` | `[-0.0190, -0.0087]` |
| stage_restricted | rule | `+0.0090` | `[+0.0034, +0.0150]` |
| all63_BR | rule | `+0.0227` | `[+0.0171, +0.0287]` |

### 4. Sub-Saturation Intensity Sensitivity (`0.25x – 1.00x`)
All models were trained on intensities in `[0.65x, 1.00x]` and tested on single-fault scenarios at `0.25x`–`1.00x` (`36` windows per fault and intensity cell). The table averages over the five faults. Cell-level CIs are in `output/phase2_intensity_sweep_models.csv`; no paired significance test was run across models here, so this comparison is descriptive.

| Intensity | Rule Recall | Chain (63 feat) Recall | Stage-Restricted Recall | Rule Exact-Match | Chain (63 feat) Exact-Match | Stage-Restricted Exact-Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.25x` | `0.422` | `0.383` | `0.367` | `0.406` | `0.356` | `0.367` |
| `0.50x` | `0.733` | `0.661` | `0.661` | `0.700` | `0.633` | `0.644` |
| `0.75x` | `0.872` | `0.900` | `0.900` | `0.822` | `0.861` | `0.883` |
| `1.00x` | `0.950` | `0.961` | `0.956` | `0.861` | `0.922` | `0.906` |

At `0.25x` and `0.50x` (below the training range) the rule's mean recall is at least as high as the learned models'; at `0.75x` and `1.00x` the learned models are equal or slightly ahead. Noisy Neighbour recall at `0.25x` is `0.00` for every model (undetected).

#### Phase 2G: CPU Hold-Slice Sensitivity (CPU at `0.75x`, chain model)
CPU-fault detectability depends on the hold-slice length (`2 ms` slices are detected poorly; `10–20 ms` slices well), which is why the slice length is fixed and documented in the Fault Taxonomy.

| CPU Hold Slice (ms) | Scenario | Windows | CPU Recall | Partner Recall | Exact-Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `2.00` | Isolated CPU (0.75x) | 48 | `0.6667` | — | `0.6458` |
| `2.00` | CPU (0.75x) + Network (1.0x) | 48 | `0.8125` | `0.9167` | `0.7500` |
| `2.00` | CPU (0.75x) + SSD (1.0x) | 48 | `0.6042` | `0.9583` | `0.5833` |
| `5.00` | Isolated CPU (0.75x) | 48 | `0.9167` | — | `0.9167` |
| `5.00` | CPU (0.75x) + Network (1.0x) | 48 | `0.8750` | `0.9375` | `0.8750` |
| `5.00` | CPU (0.75x) + SSD (1.0x) | 48 | `0.8958` | `0.9583` | `0.8333` |
| `10.00` | Isolated CPU (0.75x) | 48 | `1.0000` | — | `0.9583` |
| `10.00` | CPU (0.75x) + Network (1.0x) | 48 | `0.9583` | `0.9375` | `0.9167` |
| `10.00` | CPU (0.75x) + SSD (1.0x) | 48 | `0.9583` | `0.9583` | `0.8958` |
| `20.00` | Isolated CPU (0.75x) | 48 | `0.9375` | — | `0.8542` |
| `20.00` | CPU (0.75x) + Network (1.0x) | 48 | `1.0000` | `0.8542` | `0.8333` |
| `20.00` | CPU (0.75x) + SSD (1.0x) | 48 | `0.9792` | `0.8958` | `0.8542` |

### 5. Baseline Load Utilization Sensitivity & Zero-Completion Audit (Phase 2H)
#### Phase 2H-A: Zero-Completion `100 ms` Window Audit (`Latency-Only XGBoost` Blind Spot)
Across all `4,800` primary windows, only `23` (`0.48%`) record zero completed reads (`latency_mean == 0` and `latency_max == 0`). On held-out test windows with zero completions, `Latency-Only XGBoost` gets `0.0000` recall because a stalled path is indistinguishable from an idle window, though its overall collapse persists mainly on non-zero-completion windows:

| Slice / Group | Category | Total Windows | Zero-Comp Windows | Zero-Comp (%) | Test Lat-XGB Recall (Zero-Comp) | Test Lat-XGB Recall (Non-Zero Comp) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Regime (All 60 Runs) | baseline | 1799 | 4 | `0.22%` | — | — |
| Regime (All 60 Runs) | isolated | 1620 | 10 | `0.62%` | — | — |
| Regime (All 60 Runs) | concurrent | 1381 | 9 | `0.65%` | — | — |
| Fault (All Active Windows) | CPU | 1002 | 4 | `0.40%` | `0.0000` | `0.8293` |
| Fault (Isolated Only) | CPU | 352 | 3 | `0.85%` | — | — |
| Fault (All Active Windows) | PCIe | 965 | 9 | `0.93%` | `0.0000` | `0.5126` |
| Fault (Isolated Only) | PCIe | 334 | 2 | `0.60%` | — | — |
| Fault (All Active Windows) | Network | 922 | 6 | `0.65%` | `0.0000` | `0.0870` |
| Fault (Isolated Only) | Network | 321 | 3 | `0.93%` | — | — |
| Fault (All Active Windows) | NoisyNeigh | 921 | 8 | `0.87%` | — | `0.0978` |
| Fault (Isolated Only) | NoisyNeigh | 319 | 1 | `0.31%` | — | — |
| Fault (All Active Windows) | SSD | 872 | 2 | `0.23%` | — | `0.1656` |
| Fault (Isolated Only) | SSD | 294 | 1 | `0.34%` | — | — |

#### Phase 2H-B: Auxiliary High Baseline Utilization Sweep (`5% – 65%` SSD Bottleneck Load)
Sweeping Poisson arrival rates from `50 req/s` (`5%` SSD utilization, `1,000 req/s` SSD service capacity) up to `300–650 req/s` (`30%–65%` SSD utilization, `12` train / `6` test runs per load level, `t = 0.50`) tests whether per-stage queue localization still outperforms static rules and scalar latency under standing baseline queues (`Macro-F1 / Exact-Match` shown below; full metrics in `output/phase2h_high_utilization.csv`):

| Arrival Rate (SSD Load) | Baseline SSD Q / Lat | Zero-Comp | Rule (Macro-F1 / Exact) | Lat-XGB (Macro-F1 / Exact) | RF (Macro-F1 / Exact) | XGB BR (Macro-F1 / Exact) | XGB Chain (Macro-F1 / Exact) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `50 req/s` (5% SSD (Light Baseline)) | `0.0030` / `2.25 ms` | `0.33%` | `0.9315 / 0.9033` | `0.4171 / 0.5533` | `0.9469 / 0.9233` | `0.9393 / 0.9100` | `0.9370 / 0.9067` |
| `300 req/s` (30% SSD (Moderate)) | `0.1390` / `2.81 ms` | `0.00%` | `0.9074 / 0.8467` | `0.5632 / 0.6100` | `0.9872 / 0.9800` | `0.9891 / 0.9833` | `0.9891 / 0.9833` |
| `500 req/s` (50% SSD) | `0.5234` / `3.44 ms` | `0.00%` | `0.8817 / 0.7833` | `0.4786 / 0.5700` | `0.9753 / 0.9633` | `0.9845 / 0.9767` | `0.9845 / 0.9767` |
| `650 req/s` (65% SSD) | `1.3717` / `4.50 ms` | `0.00%` | `0.8659 / 0.7500` | `0.4139 / 0.5767` | `0.9571 / 0.9400` | `0.9712 / 0.9567` | `0.9759 / 0.9633` |

At `50%–65%` SSD utilization (`500–650 req/s`, `0.00%` zero-completion windows), standing baseline queues (`ssd_q_mean = 0.52–1.37`) degrade the static `Stage-Threshold Rule` to `0.8659–0.8817` Macro-F1 (`0.7500–0.7833` Exact-Match), whereas `XGB Classifier Chain` rises to `0.9759–0.9845` Macro-F1 (`0.9633–0.9767` Exact-Match). `Latency-Only XGBoost` remains at `0.4139–0.4786` Macro-F1 even with zero empty windows.

### 6. Concurrency Cost Beyond Independent Per-Label Errors
To test whether multi-fault exact-match degradation exceeds independent per-label error accumulation, we compare observed exact-match accuracy on full-coverage windows against the independence baseline $\prod_{i \in S} r_i \prod_{j \notin S} (1 - \alpha_j)$:

| Evaluation Split | Regime | Windows | Observed Exact-Match (95% CI) | Expected Independent Exact-Match (95% CI) | Excess Concurrency Drop (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Held-Out Test (12 runs) | Isolated (1 fault) | 204 | `0.9216 [0.8873, 0.9559]` | `0.9234 [0.8940, 0.9490]` | `+0.0018 [-0.0140, +0.0257]` |
| Held-Out Test (12 runs) | Concurrent Pairs (2 faults) | 156 | `0.7885 [0.7372, 0.8397]` | `0.8644 [0.8197, 0.9148]` | `+0.0759 [-0.0077, +0.1604]` |
| Held-Out Test (12 runs) | Concurrent Triples (3 faults) | 48 | `0.6667 [0.4792, 0.8542]` | `0.8124 [0.7336, 0.8902]` | `+0.1457 [+0.0045, +0.2947]` |
| Pooled 5-Fold CV OOF (60 runs) | Isolated (1 fault) | 1023 | `0.9159 [0.9006, 0.9305]` | `0.9239 [0.9085, 0.9386]` | `+0.0080 [-0.0009, +0.0170]` |
| Pooled 5-Fold CV OOF (60 runs) | Concurrent Pairs (2 faults) | 781 | `0.8399 [0.8128, 0.8668]` | `0.8661 [0.8378, 0.8932]` | `+0.0261 [-0.0106, +0.0605]` |
| Pooled 5-Fold CV OOF (60 runs) | Concurrent Triples (3 faults) | 240 | `0.7458 [0.6792, 0.8083]` | `0.8125 [0.7694, 0.8519]` | `+0.0667 [+0.0004, +0.1315]` |

For concurrent **pairs**, the 95% confidence interval for excess concurrency drop includes zero in both the held-out test split and the pooled 60-run CV; for **triples**, any excess drop is small and borderline (the pooled lower bound is near zero and was below zero when re-run under a different XGBoost version). Thus, exact-match degradation under concurrency is explained mostly by multiplicative accumulation of per-label error rates rather than a clear super-additive failure.

### 7. Pre-Specified Directional Signal Masking Analysis (Pooled 60-Run CV OOF)
Using a **pre-specified one-sided** intensity-controlled test ($H_1$: target recall decreases when partner fault is active) with Benjamini–Hochberg FDR correction across all 20 ordered fault pairs (`B = 10,000` bootstrap draws on pooled 60-run CV OOF windows), **1 of 20 pairs survives**: `Network | CPU` (`0.87 -> 0.76`, $\Delta$ = `-0.1132` `[-0.1822, -0.0444]`, 1-sided intensity-controlled BH `q = 0.0020`). A plausible but untested explanation is that backlog at an upstream stage delays and spreads request arrivals at downstream queues, weakening their signature. Because the remaining 19 pairs do not survive multiple-testing correction, masking in this simulation is specific to `CPU -> Network` rather than a general upstream-to-downstream rule.

| Target Fault | Active Partner | Pooled CV Windows ($N_{\text{with}}$ / $N_{\text{without}}$) | Recall With -> Without | $\Delta$ Recall (95% CI) | 1-Sided Int-Ctrl BH $q$ | 2-Sided Int-Ctrl BH $q$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Network | CPU | `173 / 579` | `0.7572 -> 0.8705` | `-0.1132 [-0.1822, -0.0444]` | `0.0020` | `0.0020` |
| Network | SSD | `145 / 614` | `0.8069 -> 0.8485` | `-0.0416 [-0.1288, +0.0439]` | `0.6890` | `0.9568` |
| SSD | CPU | `166 / 548` | `0.8193 -> 0.8577` | `-0.0384 [-0.1113, +0.0249]` | `0.6890` | `0.9325` |
| SSD | NoisyNeigh | `146 / 572` | `0.8219 -> 0.8566` | `-0.0347 [-0.1167, +0.0418]` | `0.6890` | `0.9568` |
| SSD | Network | `145 / 573` | `0.8345 -> 0.8517` | `-0.0172 [-0.1072, +0.0625]` | `0.6890` | `0.9568` |

### 8. Overall 5-Fold CV & Episode Diagnosis Latency
* **5-Fold Run-Grouped Cross-Validation (`N = 4,800` Windows, All 60 Runs):** `XGB Classifier Chain` achieves `0.9186 +/- 0.0052` Macro-F1 and `0.8588` Exact-Match.
* **Episode Diagnosis Latency:** Enforcing both ground-truth overlap (`y_fault == 1`) and positive prediction (`pred == 1`), median diagnosis latency is `91.0–127.0 ms` across isolated and concurrent episodes—governed by the `100 ms` telemetry window grid rather than model inference lag.

---

## Limitations & Reproducibility Notes
1. **Discrete-Event Simulation Abstraction:** The SimPy model captures 7-stage FIFO queueing dynamics for a single initiator–target path, abstracting hardware NVMe queue-pair arbitration, RDMA congestion control (PFC/ECN), and SSD garbage-collection tails. Parameters are illustrative, not calibrated to a device.
2. **Dataset Scale & Baseline Load:** Primary experiments span `60` simulated runs (`4,800` windows total; `12` held-out test runs in Phase 1) at a `50 req/s` baseline arrival rate (`5%` SSD utilization); higher baseline loads up to `65%` SSD utilization (`650 req/s`) are evaluated separately in Section 5.
3. **Bounded Primary Intensity Regime:** Primary concurrent runs sample intensities in `[0.65, 1.0]` (`[0.75, 1.0]` for noisy neighbour); sub-saturation behaviour (`0.25x–0.50x`) is evaluated separately in Section 4 with descriptive comparisons only.
4. **Shared Combination Mix in Val/Test:** Validation and test splits cycle over the same multi-fault combination schedule; combination generalization is isolated via the run-disjoint Leave-Combination-Out benchmark in Section 3.
5. **CPU Fault Granularity Deviation:** `timed_cpu` uses `20 ms` slices at all intensities (`rest_ms = 0.0` at `1.0x`), differing from the `100 ms` full-strength blocks in our earlier single-label study (see Phase 2G).
6. **XGBoost Version Sensitivity:** Reference Phase 1 XGBoost numbers were generated under `xgboost==3.2.0`; running under `xgboost==3.4.1` shifts XGBoost F1 scores by `~0.002–0.004` (well within the 95% bootstrap confidence intervals), while `Random Forest` and `Stage-Threshold Rule` reproduce identically.
7. **Stage-Restricted Model Uses Prior Knowledge:** It relies on the known fault-to-stage mapping, as the rule does; it does not discover that mapping.
8. **Simulation Only:** No physical NVMe-oF testbed, real telemetry noise, or multi-initiator topology was evaluated.

---

## Repository Structure

```text
├── common.py                           # Unified fault classes, XGB/RF hyperparameters & stage rule
├── pipeline.py                         # 7-stage SimPy NVMe-oF storage pipeline model
├── workload.py                         # Stochastic NVMe-oF I/O arrival generator
├── telemetry.py                        # 1 ms queue depth & end-to-end latency collector
├── random_faults.py                    # Parameterized interference injectors (unified 20 ms CPU slices)
├── generate_multilabel_dataset.py      # 60-run concurrent fault episode simulator
├── extract_multilabel_features.py      # 100 ms windowing, 63 queue features & exact overlap labels
├── train_multilabel.py                 # Unified model training, threshold tuning & JSON rule export
├── eval_extensions.py                  # BH intensity-controlled masking, independence CIs & error breakdown
├── evaluate_multilabel.py              # Held-out test evaluation, bootstrap CIs & diagnosis latency
├── analyze_multilabel_diagnostics.py   # Phase 1 publication figure generator
├── generate_bonus_charts.py            # Run #60 timeline, feature importance & intensity comparison
├── run_phase2_robustness.py            # 5-fold OOF CV, rule-included LCO, intensity & CPU slice sweeps
├── run_masking_b10000.py               # Pooled masking test with 10,000 bootstrap draws
├── run_stage_restricted_lco.py         # Phase 2D per-label stage-restricted LCO ablation
├── run_stage_addback_lco.py            # Phase 2E off-stage feature add-back LCO sweep
├── run_stage_addback_analysis.py       # Phase 2E paired bootstrap CIs for add-back curve
├── run_stage_restricted_cv_ci.py       # Phase 2F in-distribution CIs for stage-restricted vs full ML
├── run_intensity_sweep_models.py       # Intensity sweep: chain vs stage-restricted vs rule
├── run_zero_completion_audit.py        # Phase 2H-A zero-completion 100 ms window audit
├── run_phase2h_high_utilization.py     # Phase 2H-B 5%-65% SSD baseline utilization sweep
├── plot_phase2_robustness.py           # Phase 2 robustness figure generator
├── generate_readme.py                  # Auto-generates README.md directly from output/*.csv
├── dashboard.py                        # Interactive Streamlit & Plotly observability console
├── run_all.py                          # Cross-platform end-to-end pipeline runner (recommended)
├── run_all.sh                          # Same pipeline for Linux/macOS/Git Bash
├── requirements.txt                    # Pinned Python dependencies
├── legacy/                             # Archived single-label scripts from earlier baseline study
└── output/                             # Saved summary metrics (.csv), thresholds (.json) & figures (.png)
```

---

## Quickstart

### 1. Environment Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows PowerShell: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Reproduce Full Experimental Pipeline (about 20 minutes)
Works on Windows, macOS and Linux:
```bash
python run_all.py
python -u run_zero_completion_audit.py
python -u run_phase2h_high_utilization.py
python -u generate_readme.py
```

If a step fails, the runner prints the step number; resume with `python run_all.py --from <step>`. (`bash run_all.sh` runs the core steps on Linux, macOS or Git Bash.)

### 3. Launch Interactive Telemetry Console
```bash
streamlit run dashboard.py
```
