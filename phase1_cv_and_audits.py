import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

t0 = time.time()

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------
df = pd.read_csv("output/overlap_fault_features.csv")
lat_df = pd.read_csv("output/all_fault_latency.csv")
data_bundle = torch.load("output/gnn_dataset.pt", weights_only=False)
graphs = data_bundle["graphs"]

queue_cols = [c for c in df.columns if "_q_" in c]
lat_cols = ["latency_mean", "latency_max", "latency_p95", "latency_p99", "latency_std"]

if not all(c in df.columns for c in lat_cols):
    lat_rows = []
    for _, row in df[["run_id", "window_start", "window_end"]].iterrows():
        sub = lat_df[
            (lat_df["run_id"] == row["run_id"])
            & (lat_df["finish_time"] >= row["window_start"])
            & (lat_df["finish_time"] < row["window_end"])
        ]["latency_ms"].values
        if len(sub) > 0:
            lat_rows.append([np.mean(sub), np.max(sub), np.percentile(sub, 95), np.percentile(sub, 99), np.std(sub)])
        else:
            lat_rows.append([0.0, 0.0, 0.0, 0.0, 0.0])
    df[lat_cols] = lat_rows

class_names = sorted(df["label"].unique())
label_to_id = {c: i for i, c in enumerate(class_names)}
y = df["label"].map(label_to_id).values
groups = df["run_id"].values
unique_runs = np.sort(df["run_id"].unique())

# --------------------------------------------------
# 2. Leak-Free 5-Fold Group CV
# --------------------------------------------------
outer_cv = GroupKFold(n_splits=5)

xgb_configs = [
    {"name": "baseline", "n_estimators": 300, "max_depth": 6, "learning_rate": 0.05, "min_child_weight": 1},
    {"name": "shallower", "n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "min_child_weight": 1},
    {"name": "deeper", "n_estimators": 300, "max_depth": 8, "learning_rate": 0.05, "min_child_weight": 1},
    {"name": "slower_learning", "n_estimators": 500, "max_depth": 6, "learning_rate": 0.03, "min_child_weight": 1},
    {"name": "stronger_leaf", "n_estimators": 300, "max_depth": 6, "learning_rate": 0.05, "min_child_weight": 3},
    {"name": "stronger_leaf_deeper", "n_estimators": 300, "max_depth": 8, "learning_rate": 0.05, "min_child_weight": 3},
]

STAGE_TO_FAULT = {
    "host_cpu_q_mean": label_to_id["cpu_contention"],
    "host_pcie_q_mean": label_to_id["pcie_contention"],
    "network_q_mean": label_to_id["network_congestion"],
    "target_nic_q_mean": label_to_id["noisy_neighbour"],
    "target_pcie_q_mean": label_to_id["noisy_neighbour"],
    "ssd_q_mean": label_to_id["ssd_saturation"],
}
rule_cols = list(STAGE_TO_FAULT.keys())
baseline_id = label_to_id["baseline"]

class GCNV2(nn.Module):
    def __init__(self, input_dim=9, hidden_dim=64, num_classes=6, dropout=0.30):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, edge_index, batch):
        x = self.dropout(torch.relu(self.conv1(x, edge_index)))
        x = torch.relu(self.conv2(x, edge_index))
        emb = self.dropout(torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1))
        return self.classifier(emb)

def train_gcn_leakfree(train_idx, test_idx):
    inner_gkf = GroupKFold(n_splits=6)
    in_tr_sub, in_va_sub = next(inner_gkf.split(train_idx, y[train_idx], groups[train_idx]))
    in_tr_idx = train_idx[in_tr_sub]
    in_va_idx = train_idx[in_va_sub]

    tr_g = [copy.deepcopy(graphs[i]) for i in in_tr_idx]
    va_g = [copy.deepcopy(graphs[i]) for i in in_va_idx]
    te_g = [copy.deepcopy(graphs[i]) for i in test_idx]

    tr_nodes = torch.cat([g.x for g in tr_g], dim=0)
    mean, std = tr_nodes.mean(dim=0), tr_nodes.std(dim=0)
    std[std < 1e-8] = 1.0
    for glist in (tr_g, va_g, te_g):
        for g in glist:
            g.x = (g.x - mean) / std

    torch.manual_seed(SEED)
    model = GCNV2(num_classes=len(class_names))
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    crit = nn.CrossEntropyLoss()

    tr_loader = DataLoader(tr_g, batch_size=32, shuffle=True)
    va_loader = DataLoader(va_g, batch_size=32, shuffle=False)
    te_loader = DataLoader(te_g, batch_size=32, shuffle=False)

    best_loss, best_state, patience = float("inf"), None, 0
    for _ in range(150):
        model.train()
        for b in tr_loader:
            opt.zero_grad()
            loss = crit(model(b.x, b.edge_index, b.batch), b.y)
            loss.backward()
            opt.step()

        model.eval()
        va_loss, va_n = 0.0, 0
        with torch.no_grad():
            for b in va_loader:
                va_loss += crit(model(b.x, b.edge_index, b.batch), b.y).item() * b.num_graphs
                va_n += b.num_graphs
        va_loss /= va_n
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= 15:
                break

    model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for b in te_loader:
            preds.extend(model(b.x, b.edge_index, b.batch).argmax(dim=1).cpu().numpy())
    return np.array(preds)

oof = {m: np.zeros(len(df), dtype=int) for m in [
    "Latency-only",
    "Busiest-queue rule",
    "GCN (inner-val stop)",
    "Random Forest",
    "XGBoost (nested CV)",
    "XGBoost + latency (nested CV)",
]}

X_q = df[queue_cols].values
X_lat = df[lat_cols].values
X_qlat = df[queue_cols + lat_cols].values
X_rule = df[rule_cols].values

selected_configs_q = []

for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X_q, y, groups), start=1):
    print(f"Running Outer Fold {fold}/5... ({time.time() - t0:.1f}s elapsed)", flush=True)

    # A. Latency-only XGBoost
    m_lat = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1
    )
    m_lat.fit(X_lat[train_idx], y[train_idx])
    oof["Latency-only"][test_idx] = m_lat.predict(X_lat[test_idx])

    # B. Busiest-queue rule (threshold tuned on training runs only)
    tr_max_vals = X_rule[train_idx].max(axis=1)
    tr_arg_cols = [rule_cols[i] for i in X_rule[train_idx].argmax(axis=1)]
    tr_raw_pred = np.array([STAGE_TO_FAULT[c] for c in tr_arg_cols])

    best_th, best_rule_f1 = 0.0, -1.0
    for th in np.linspace(0.0, 0.25, 251):
        pred_try = np.where(tr_max_vals > th, tr_raw_pred, baseline_id)
        score = f1_score(y[train_idx], pred_try, average="macro")
        if score > best_rule_f1:
            best_rule_f1, best_th = score, th

    te_max_vals = X_rule[test_idx].max(axis=1)
    te_arg_cols = [rule_cols[i] for i in X_rule[test_idx].argmax(axis=1)]
    te_raw_pred = np.array([STAGE_TO_FAULT[c] for c in te_arg_cols])
    oof["Busiest-queue rule"][test_idx] = np.where(te_max_vals > best_th, te_raw_pred, baseline_id)

    # C. GCN (early stopping on inner validation split of training runs only)
    oof["GCN (inner-val stop)"][test_idx] = train_gcn_leakfree(train_idx, test_idx)

    # D. Random Forest
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED, class_weight="balanced", n_jobs=1)
    rf.fit(X_q[train_idx], y[train_idx])
    oof["Random Forest"][test_idx] = rf.predict(X_q[test_idx])

    # E & F. Nested 4-fold inner CV for XGBoost
    for label_name, X_mat, store_cfg in [
        ("XGBoost (nested CV)", X_q, True),
        ("XGBoost + latency (nested CV)", X_qlat, False),
    ]:
        inner_cv = GroupKFold(n_splits=4)
        best_cfg, best_in_f1 = None, -1.0
        for cfg in xgb_configs:
            in_scores = []
            for in_tr, in_va in inner_cv.split(X_mat[train_idx], y[train_idx], groups[train_idx]):
                clf = XGBClassifier(
                    n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                    learning_rate=cfg["learning_rate"], min_child_weight=cfg["min_child_weight"],
                    subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1
                )
                clf.fit(X_mat[train_idx][in_tr], y[train_idx][in_tr])
                in_scores.append(f1_score(y[train_idx][in_va], clf.predict(X_mat[train_idx][in_va]), average="macro"))
            if np.mean(in_scores) > best_in_f1:
                best_in_f1, best_cfg = np.mean(in_scores), cfg

        if store_cfg:
            selected_configs_q.append((fold, best_cfg["name"], round(best_in_f1, 4)))

        final_xgb = XGBClassifier(
            n_estimators=best_cfg["n_estimators"], max_depth=best_cfg["max_depth"],
            learning_rate=best_cfg["learning_rate"], min_child_weight=best_cfg["min_child_weight"],
            subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1
        )
        final_xgb.fit(X_mat[train_idx], y[train_idx])
        oof[label_name][test_idx] = final_xgb.predict(X_mat[test_idx])

print("\nNested CV Selected XGBoost Configs per Outer Fold:", selected_configs_q, flush=True)

# --------------------------------------------------
# 3. Run-Level Cluster Bootstrap 95% CIs (B = 2,000)
# --------------------------------------------------
B = 2000
rng = np.random.default_rng(SEED)
run_to_indices = {r: np.where(groups == r)[0] for r in unique_runs}
boot_runs = rng.choice(unique_runs, size=(B, len(unique_runs)), replace=True)

print("\n" + "=" * 75)
print("TABLE 3 (LEAK-FREE CV + 2,000 RUN-LEVEL BOOTSTRAP 95% CIs)")
print("=" * 75)

summary_rows = []
per_class_rows = []

for method, preds in oof.items():
    pt_acc = 100.0 * accuracy_score(y, preds)
    pt_f1 = 100.0 * f1_score(y, preds, average="macro")
    pt_cls_f1 = 100.0 * f1_score(y, preds, average=None, labels=range(len(class_names)))

    b_acc = np.empty(B)
    b_f1 = np.empty(B)
    b_cls = np.empty((B, len(class_names)))

    for b in range(B):
        idx = np.concatenate([run_to_indices[r] for r in boot_runs[b]])
        yb, pb = y[idx], preds[idx]
        b_acc[b] = 100.0 * accuracy_score(yb, pb)
        b_f1[b] = 100.0 * f1_score(yb, pb, average="macro")
        b_cls[b] = 100.0 * f1_score(yb, pb, average=None, labels=range(len(class_names)), zero_division=0)

    summary_rows.append({
        "Method": method,
        "Accuracy (%)": f"{pt_acc:.1f} [{np.percentile(b_acc, 2.5):.1f}, {np.percentile(b_acc, 97.5):.1f}]",
        "Macro F1 (%)": f"{pt_f1:.1f} [{np.percentile(b_f1, 2.5):.1f}, {np.percentile(b_f1, 97.5):.1f}]",
    })

    cls_entry = {"Method": method}
    for ci, cname in enumerate(class_names):
        cls_entry[cname] = f"{pt_cls_f1[ci]:.1f} [{np.percentile(b_cls[:, ci], 2.5):.1f}, {np.percentile(b_cls[:, ci], 97.5):.1f}]"
    per_class_rows.append(cls_entry)

print(pd.DataFrame(summary_rows).to_string(index=False))
print("\n=== PER-CLASS F1 (%) WITH 95% BOOTSTRAP CIs ===")
print(pd.DataFrame(per_class_rows).to_string(index=False))
print(f"\nCompleted in {time.time() - t0:.1f}s.", flush=True)