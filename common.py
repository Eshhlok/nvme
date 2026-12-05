import json
import numpy as np
from sklearn.metrics import f1_score

FAULT_CLASSES = [
    "cpu_contention",
    "pcie_contention",
    "network_congestion",
    "noisy_neighbour",
    "ssd_saturation",
]

SHORT_NAMES = {
    "cpu_contention": "CPU",
    "pcie_contention": "PCIe",
    "network_congestion": "Network",
    "noisy_neighbour": "NoisyNeigh",
    "ssd_saturation": "SSD",
}

TARGET_COLUMNS = [f"y_{f}" for f in FAULT_CLASSES]

# Unified XGBoost hyperparameters across Phase 1 and Phase 2
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
}

RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 12,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
}

# Primary stage queue mean feature mapped to each fault class
STAGE_MEAN_COL = {
    "cpu_contention": "host_cpu_q_mean",
    "pcie_contention": "host_pcie_q_mean",
    "network_congestion": "network_q_mean",
    "noisy_neighbour": "target_nic_q_mean",
    "ssd_saturation": "ssd_q_mean",
}


class PerStageThresholdRule:
    """Unified single-stage mean-queue threshold rule with JSON serialization."""

    def __init__(self, thresholds=None):
        self.thresholds = thresholds or {}

    def fit(self, X_df, Y_true):
        self.thresholds = {}
        for j, fault in enumerate(FAULT_CLASSES):
            vals = X_df[STAGE_MEAN_COL[fault]].values
            y = Y_true[:, j]
            grid = np.quantile(vals, np.linspace(0.05, 0.95, 181))
            best_t, best_f1 = float(grid[0]), -1.0
            for t in np.unique(grid):
                score = f1_score(y, (vals >= t).astype(int), zero_division=0)
                if score > best_f1:
                    best_f1 = score
                    best_t = float(t)
            self.thresholds[fault] = best_t
        return self

    def predict(self, X_df):
        preds = np.zeros((len(X_df), len(FAULT_CLASSES)), dtype=int)
        for j, fault in enumerate(FAULT_CLASSES):
            preds[:, j] = (X_df[STAGE_MEAN_COL[fault]].values >= self.thresholds[fault]).astype(int)
        return preds

    def save_json(self, path="output/stage_thresholds.json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.thresholds, f, indent=2)

    @classmethod
    def load_json(cls, path="output/stage_thresholds.json"):
        with open(path, "r", encoding="utf-8") as f:
            return cls(thresholds=json.load(f))