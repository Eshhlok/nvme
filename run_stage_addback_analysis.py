"""Aggregate Phase 2E add-back predictions; run-clustered bootstrap (resampling runs)."""
import numpy as np
import pandas as pd
from common import FAULT_CLASSES

N_BOOT = 5000
rng = np.random.default_rng(2026)

df = pd.concat([pd.read_csv(f"output/phase2e_addback_preds_{i}.csv") for i in range(4)], ignore_index=True)
P = df[[f"pred_{f}" for f in FAULT_CLASSES]].values
Y = df[[f"y_{f}" for f in FAULT_CLASSES]].values
df["tp"] = ((P == 1) & (Y == 1)).sum(1)
df["fp"] = ((P == 1) & (Y == 0)).sum(1)
df["fn"] = ((P == 0) & (Y == 1)).sum(1)
df["exact"] = (P == Y).all(1).astype(int)

runs = np.sort(df["run_id"].unique())
run_pos = {r: i for i, r in enumerate(runs)}
df["rpos"] = df["run_id"].map(run_pos)
combos = list(df["combo"].unique())

# variant label -> list of (variant, repeat)
vr = df[["variant", "repeat"]].drop_duplicates().values.tolist()
variants = ["rule", "own", "own+1", "own+3", "all"]


def micro(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d > 0 else 0.0


# per (combo, variant, repeat): per-run tp, fp, fn, exact, n
cube = {}
for (c, v, r), g in df.groupby(["combo", "variant", "repeat"]):
    arr = np.zeros((len(runs), 5))
    for col, k in zip(["tp", "fp", "fn", "exact"], range(4)):
        np.add.at(arr[:, k], g["rpos"].values, g[col].values)
    np.add.at(arr[:, 4], g["rpos"].values, 1)
    cube[(c, v, r)] = arr


def score(weights):
    """mean over combos of micro-F1 (and exact) per variant, averaging repeats."""
    out = {}
    for v in variants:
        mf, ex = [], []
        for c in combos:
            reps = [cube[(c, vv, r)] for (vv, r) in vr if vv == v and (c, vv, r) in cube]
            f1s, exs = [], []
            for arr in reps:
                w = weights[:, None] * arr
                tp, fp, fn, e, n = w.sum(0)
                f1s.append(micro(tp, fp, fn))
                exs.append(e / n if n > 0 else 0.0)
            mf.append(np.mean(f1s)); ex.append(np.mean(exs))
        out[v] = (np.mean(mf), np.mean(ex))
    return out


point = score(np.ones(len(runs)))
boots = []
for _ in range(N_BOOT):
    idx = rng.integers(0, len(runs), len(runs))
    w = np.bincount(idx, minlength=len(runs)).astype(float)
    boots.append(score(w))

rows = []
print(f"ADD-BACK CURVE (mean over the 4 held-out combinations; 95 pct run-clustered CI, B={N_BOOT})")
for v in variants:
    b = np.array([x[v][0] for x in boots]); be = np.array([x[v][1] for x in boots])
    rows.append({"variant": v, "micro_f1": round(point[v][0], 4),
                 "micro_f1_ci": f"[{np.percentile(b,2.5):.4f}, {np.percentile(b,97.5):.4f}]",
                 "exact_match": round(point[v][1], 4),
                 "exact_ci": f"[{np.percentile(be,2.5):.4f}, {np.percentile(be,97.5):.4f}]"})
curve = pd.DataFrame(rows)
curve.to_csv("output/phase2e_addback_curve.csv", index=False)
print(curve.to_string(index=False))

print("\nPAIRED DIFFERENCES in mean micro-F1 (A - B)")
drows = []
for a, b_ in [("own", "all"), ("own", "rule"), ("all", "rule"), ("own+1", "own"), ("own+1", "all"), ("own+3", "all")]:
    d = np.array([x[a][0] - x[b_][0] for x in boots])
    p = point[a][0] - point[b_][0]
    drows.append({"A": a, "B": b_, "delta_micro_f1": round(p, 4),
                  "ci95": f"[{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]",
                  "excludes_zero": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)})
dd = pd.DataFrame(drows)
dd.to_csv("output/phase2e_addback_paired_diffs.csv", index=False)
print(dd.to_string(index=False))

print("\nPER-COMBINATION micro-F1 (point estimates)")
pc = []
for c in combos:
    row = {"combo": c}
    for v in variants:
        f1s = []
        for (vv, r) in vr:
            if vv == v and (c, vv, r) in cube:
                tp, fp, fn, e, n = cube[(c, vv, r)].sum(0)
                f1s.append(micro(tp, fp, fn))
        row[v] = round(float(np.mean(f1s)), 4)
    pc.append(row)
pcd = pd.DataFrame(pc)
pcd.to_csv("output/phase2e_addback_per_combo.csv", index=False)
print(pcd.to_string(index=False))