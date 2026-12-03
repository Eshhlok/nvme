import time
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.metrics import f1_score, hamming_loss

st.set_page_config(
    page_title="NVMe-oF Telemetry Fingerprinting Console",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}
    div[data-testid="stMainBlockContainer"], .block-container {padding-top: 3.6rem; padding-bottom: 1.5rem; max-width: 1440px;} section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"], section[data-testid="stSidebar"] .block-container {padding-top: 0.75rem !important; padding-bottom: 0.75rem !important;} section[data-testid="stSidebar"] .block-container {padding-top: 0.85rem; padding-bottom: 0.85rem;} section[data-testid="stSidebar"] hr {margin: 0.5rem 0;}
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #111827 60%, #0C243C 100%);
        border: 1px solid #1E293B; border-radius: 14px; padding: 1.0rem 1.4rem;
        margin-bottom: 1.1rem; display: flex; justify-content: space-between; align-items: center;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.45);
    }
    .hero-title {font-size: 1.42rem; font-weight: 700; color: #F8FAFC; margin: 0; letter-spacing: -0.02em;}
    .hero-sub {font-size: 0.88rem; color: #94A3B8; margin-top: 0.25rem;}
    .live-pill {
        background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.45);
        color: #34D399; padding: 0.35rem 0.85rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; letter-spacing: 0.04em; white-space: nowrap;
    }
    .kpi-card {
        background: #111827; border: 1px solid #1E293B; border-radius: 12px;
        padding: 0.95rem 1.15rem; transition: border-color 0.2s ease, transform 0.2s ease;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    }
    .kpi-card:hover {border-color: #38BDF8; transform: translateY(-2px);}
    .kpi-label {font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94A3B8; font-weight: 600;}
    .kpi-value {font-size: 1.65rem; font-weight: 700; color: #F8FAFC; margin-top: 0.2rem; font-variant-numeric: tabular-nums;}
    .kpi-sub {font-size: 0.76rem; margin-top: 0.2rem; color: #64748B;}
    .pipeline-wrap {display: grid; grid-template-columns: repeat(7, 1fr); gap: 0.55rem; margin: 0.6rem 0 1.1rem 0;}
    .stage-node {border-radius: 10px; padding: 0.7rem 0.65rem; text-align: center; border: 1px solid #1E293B; background: #0F172A;}
    .stage-healthy {border-color: rgba(16, 185, 129, 0.35); background: linear-gradient(180deg, rgba(16, 185, 129, 0.08) 0%, #0F172A 100%);}
    .stage-elevated {border-color: rgba(245, 158, 11, 0.55); background: linear-gradient(180deg, rgba(245, 158, 11, 0.14) 0%, #0F172A 100%);}
    .stage-fault {border-color: rgba(244, 63, 94, 0.75); background: linear-gradient(180deg, rgba(244, 63, 94, 0.22) 0%, #0F172A 100%); box-shadow: 0 0 16px rgba(244, 63, 94, 0.22);}
    .stage-title {font-size: 0.78rem; font-weight: 700; color: #E2E8F0;}
    .stage-stat {font-size: 0.72rem; color: #94A3B8; margin-top: 0.2rem; font-variant-numeric: tabular-nums;}
    .stage-badge {display: inline-block; margin-top: 0.35rem; padding: 0.12rem 0.45rem; border-radius: 6px; font-size: 0.66rem; font-weight: 700; letter-spacing: 0.04em;}
    .fault-pill {display: inline-block; padding: 0.22rem 0.65rem; border-radius: 999px; font-size: 0.76rem; font-weight: 600; margin-right: 0.35rem; margin-bottom: 0.25rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

FAULT_CLASSES = [
    "cpu_contention",
    "pcie_contention",
    "network_congestion",
    "noisy_neighbour",
    "ssd_saturation",
]

FAULT_META = {
    "cpu_contention": {"label": "CPU Contention", "color": "#38BDF8", "stages": ["host_cpu_q"]},
    "pcie_contention": {"label": "PCIe Contention", "color": "#FB923C", "stages": ["host_pcie_q"]},
    "network_congestion": {"label": "Network Congestion", "color": "#34D399", "stages": ["network_q"]},
    "noisy_neighbour": {"label": "Noisy Neighbour", "color": "#F43F5E", "stages": ["target_nic_q", "target_pcie_q"]},
    "ssd_saturation": {"label": "SSD Saturation", "color": "#A78BFA", "stages": ["ssd_q"]},
}

PIPELINE_STAGES = [
    ("host_cpu_q", "1. Host CPU"),
    ("host_pcie_q", "2. Host PCIe"),
    ("host_nic_q", "3. Host NIC"),
    ("network_q", "4. Network"),
    ("target_nic_q", "5. Target NIC"),
    ("target_pcie_q", "6. Target PCIe"),
    ("ssd_q", "7. NVMe SSD"),
]


@st.cache_data(show_spinner=False)
def load_datasets():
    queues_df = pd.read_csv("output/multilabel_fault_queues.csv")
    gt_df = pd.read_csv("output/multilabel_fault_ground_truth.csv")
    pred_df = pd.read_csv("output/multilabel_test_predictions.csv")
    return queues_df, gt_df, pred_df


@st.cache_resource(show_spinner=False)
def load_model_bundle():
    artifacts = joblib.load("output/multilabel_models.joblib")
    cc_bundle = artifacts["xgb_classifier_chain"]
    clf = cc_bundle["model"]
    feature_cols = list(cc_bundle["feature_columns"])

    raw_thresh = None
    for key in ("thresholds", "tuned_thresholds", "best_thresholds"):
        if key in cc_bundle and cc_bundle[key] is not None:
            raw_thresh = cc_bundle[key]
            break

    thresholds = {}
    if isinstance(raw_thresh, dict):
        for f in FAULT_CLASSES:
            thresholds[f] = float(raw_thresh.get(f, 0.5))
    elif isinstance(raw_thresh, (list, tuple, np.ndarray)) and len(raw_thresh) == len(FAULT_CLASSES):
        for f, val in zip(FAULT_CLASSES, raw_thresh):
            thresholds[f] = float(val)
    else:
        for f in FAULT_CLASSES:
            thresholds[f] = 0.5
    return clf, feature_cols, thresholds


def _longest_nonzero_run(arr: np.ndarray) -> int:
    max_run = 0
    cur = 0
    for v in arr:
        if v > 0:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    return max_run


def extract_window_features(q_run, p_run, feature_cols, jitter_ms=0.0, seed=42):
    times = q_run["time"].values.astype(float)
    if jitter_ms > 0.0:
        rng = np.random.default_rng(seed)
        times = times + rng.uniform(-jitter_ms, jitter_ms, size=len(times))

    stage_arrays = {col: q_run[col].values for col, _ in PIPELINE_STAGES}
    rows = []
    for _, wrow in p_run.iterrows():
        w_start, w_end = float(wrow["window_start"]), float(wrow["window_end"])
        idx = np.where((times >= w_start) & (times < w_end))[0]
        if len(idx) > 1 and jitter_ms > 0.0:
            idx = idx[np.argsort(times[idx])]

        feat_dict = {}
        for stage_col, _ in PIPELINE_STAGES:
            arr = stage_arrays[stage_col][idx] if len(idx) > 0 else np.zeros(1, dtype=float)
            mean_v = float(np.mean(arr))
            feat_dict[f"{stage_col}_mean"] = mean_v
            feat_dict[f"{stage_col}_max"] = float(np.max(arr))
            feat_dict[f"{stage_col}_std"] = float(np.std(arr))
            feat_dict[f"{stage_col}_nonzero"] = float(np.mean(arr > 0))
            feat_dict[f"{stage_col}_p95"] = float(np.percentile(arr, 95))
            feat_dict[f"{stage_col}_p99"] = float(np.percentile(arr, 99))
            feat_dict[f"{stage_col}_longest_run"] = float(_longest_nonzero_run(arr))
            feat_dict[f"{stage_col}_transitions"] = float(np.sum(np.diff(arr) != 0)) if len(arr) > 1 else 0.0
            feat_dict[f"{stage_col}_above_mean"] = float(np.mean(arr > mean_v))
        rows.append([feat_dict.get(col, 0.0) for col in feature_cols])
    return pd.DataFrame(rows, columns=feature_cols)


def get_ground_truth_matrix(p_run, gt_run):
    y_true = np.zeros((len(p_run), len(FAULT_CLASSES)), dtype=int)
    for j, fname in enumerate(FAULT_CLASSES):
        if fname in p_run.columns:
            y_true[:, j] = p_run[fname].values.astype(int)
        elif f"gt_{fname}" in p_run.columns:
            y_true[:, j] = p_run[f"gt_{fname}"].values.astype(int)
        else:
            ep_sub = gt_run[gt_run["fault"] == fname]
            for i, (_, wrow) in enumerate(p_run.iterrows()):
                ws, we = float(wrow["window_start"]), float(wrow["window_end"])
                overlap = sum(
                    max(0.0, min(we, float(ep["end_time"])) - max(ws, float(ep["start_time"])))
                    for _, ep in ep_sub.iterrows()
                )
                if overlap >= 50.0:
                    y_true[i, j] = 1
    return y_true


def render_plotly(fig):
    major_minor = tuple(int(x) for x in st.__version__.split(".")[:2])
    if major_minor >= (1, 51):
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": True, "displaylogo": False})
    else:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "displaylogo": False})


def render_dataframe(df):
    major_minor = tuple(int(x) for x in st.__version__.split(".")[:2])
    if major_minor >= (1, 51):
        st.dataframe(df, hide_index=True, width="stretch")
    else:
        st.dataframe(df, hide_index=True, use_container_width=True)


try:
    queues_df, gt_df, pred_df = load_datasets()
    clf, feature_cols, thresholds = load_model_bundle()
except FileNotFoundError as exc:
    st.error(f"Missing required artifact in output/: {exc}")
    st.stop()

with st.sidebar:
    st.markdown("### Control Plane")
    st.caption("Inspect untouched test runs or stress-test live inference under telemetry clock jitter.")
    test_runs = sorted(pred_df["run_id"].unique().tolist())
    default_idx = test_runs.index(60) if 60 in test_runs else 0
    selected_run = st.selectbox(
        "Test Simulation Run",
        options=test_runs,
        index=default_idx,
        format_func=lambda r: f"Test Run #{r} (8.0 s / 80 windows)",
    )

    st.divider()
    st.markdown("### Live Telemetry Stress-Test")
    s_col1, s_col2 = st.columns([1.45, 1.0])
    with s_col1:
        jitter_ms = st.slider(
            "Jitter (+/- ms)",
            min_value=0.0,
            max_value=3.0,
            value=0.0,
            step=0.25,
            help="0.0 ms reproduces exact saved test-set predictions. >0 ms perturbs 1 ms timestamps in memory and runs live Classifier Chain inference.",
        )
    with s_col2:
        jitter_seed = st.number_input("Seed", min_value=1, max_value=9999, value=42, step=1)

    st.divider()
    st.markdown("### Window Deep-Dive Selector")
    p_run_preview = pred_df[pred_df["run_id"] == selected_run].sort_values("window_start").reset_index(drop=True)
    window_options = list(range(len(p_run_preview)))
    selected_win_idx = st.select_slider(
        "100 ms Telemetry Window",
        options=window_options,
        value=min(55, len(window_options) - 1),
        format_func=lambda i: f"W{i:02d} ({int(p_run_preview.loc[i, 'window_start'])}-{int(p_run_preview.loc[i, 'window_end'])} ms)",
    )

    st.divider()
    st.markdown(
        '<div style="font-size:0.78rem; color:#94A3B8; line-height:1.45;">'
        '<b>Model:</b> XGBoost Classifier Chain<br>'
        '<b>Features:</b> 63 (7 stages x 9 stats)<br>'
        '<b>Window Size:</b> 100 ms (1 ms polling)</div>',
        unsafe_allow_html=True,
    )

q_run = queues_df[queues_df["run_id"] == selected_run].sort_values("time").reset_index(drop=True)
gt_run = gt_df[gt_df["run_id"] == selected_run].sort_values("start_time").reset_index(drop=True)
p_run = pred_df[pred_df["run_id"] == selected_run].sort_values("window_start").reset_index(drop=True)

y_true = get_ground_truth_matrix(p_run, gt_run)
y_pred_clean = np.column_stack(
    [p_run[f"xgb_classifier_chain_pred_tuned_{f}"].values.astype(int) for f in FAULT_CLASSES]
)

X_win = extract_window_features(q_run, p_run, feature_cols, jitter_ms=jitter_ms, seed=int(jitter_seed))
t0 = time.perf_counter()
raw_probs = clf.predict_proba(X_win)
probs = np.column_stack([p[:, 1] for p in raw_probs]) if isinstance(raw_probs, list) else np.asarray(raw_probs)
infer_ms_per_win = ((time.perf_counter() - t0) * 1000.0) / max(len(X_win), 1)

if jitter_ms == 0.0:
    y_pred = y_pred_clean.copy()
else:
    y_pred = np.zeros_like(y_true)
    for j, f in enumerate(FAULT_CLASSES):
        y_pred[:, j] = (probs[:, j] >= thresholds[f]).astype(int)

active_cols = np.where((y_true.sum(axis=0) + y_pred.sum(axis=0)) > 0)[0]; macro_f1 = f1_score(y_true[:, active_cols], y_pred[:, active_cols], average="macro", zero_division=0) if len(active_cols) > 0 else 1.0
micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
bit_acc = 1.0 - hamming_loss(y_true, y_pred)
exact_match = float(np.mean(np.all(y_true == y_pred, axis=1)))
clean_exact = float(np.mean(np.all(y_true == y_pred_clean, axis=1)))
clean_macro = f1_score(y_true[:, active_cols], y_pred_clean[:, active_cols], average="macro", zero_division=0) if len(active_cols) > 0 else 1.0
concurrent_windows = int(np.sum(np.sum(y_true, axis=1) >= 2))

mode_badge = (
    f"LIVE JITTER STRESS-TEST (&plusmn;{jitter_ms:.2f} ms)"
    if jitter_ms > 0
    else "VERIFIED TEST TELEMETRY (0.0 ms JITTER)"
)
st.markdown(
    f"""
    <div class="hero-card">
        <div>
            <div class="hero-title">NVMe-oF Multi-Label Interference Fingerprinting Console</div>
            <div class="hero-sub">Real-time 7-stage storage pipeline telemetry diagnostics &amp; concurrent bottleneck localization &bull; Test Run #{selected_run}</div>
        </div>
        <div class="live-pill">&#9679; {mode_badge}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)

def delta_text(curr, base):
    if jitter_ms == 0.0:
        return f"{concurrent_windows} concurrent windows in run"
    diff = curr - base
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.3f} vs. clean telemetry"

with k1:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">Run Macro-F1</div><div class="kpi-value">{macro_f1:.3f}</div><div class="kpi-sub">{delta_text(macro_f1, clean_macro)}</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">Run Micro-F1</div><div class="kpi-value">{micro_f1:.3f}</div><div class="kpi-sub">Across 5 fault classes</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">Bit-Level Accuracy</div><div class="kpi-value">{bit_acc * 100:.1f}%</div><div class="kpi-sub">Hamming loss: {1.0 - bit_acc:.3f}</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">Exact-Match Subset</div><div class="kpi-value">{exact_match * 100:.1f}%</div><div class="kpi-sub">{delta_text(exact_match, clean_exact)}</div></div>', unsafe_allow_html=True)
with k5:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">Inference Latency</div><div class="kpi-value">{infer_ms_per_win:.3f} ms</div><div class="kpi-sub">Per 100 ms telemetry window</div></div>', unsafe_allow_html=True)

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

win_row = p_run.iloc[selected_win_idx]
ws, we = float(win_row["window_start"]), float(win_row["window_end"])
q_win = q_run[(q_run["time"] >= ws) & (q_run["time"] < we)]

active_pred_faults = [FAULT_CLASSES[j] for j in range(len(FAULT_CLASSES)) if y_pred[selected_win_idx, j] == 1]
active_true_faults = [FAULT_CLASSES[j] for j in range(len(FAULT_CLASSES)) if y_true[selected_win_idx, j] == 1]
faulted_stages = set()
for f in active_pred_faults:
    faulted_stages.update(FAULT_META[f]["stages"])

st.markdown(f"**7-Stage NVMe-oF Pipeline Status - Window W{selected_win_idx:02d} (`{int(ws)}-{int(we)} ms`)**")
nodes_html = ['<div class="pipeline-wrap">']
for stage_col, stage_label in PIPELINE_STAGES:
    mean_q = float(q_win[stage_col].mean()) if len(q_win) > 0 else 0.0
    max_q = int(q_win[stage_col].max()) if len(q_win) > 0 else 0
    if stage_col in faulted_stages:
        cls = "stage-node stage-fault"
        badge = '<span class="stage-badge" style="background:rgba(244,63,94,0.25);color:#FDA4AF;">FAULT DETECTED</span>'
    elif max_q >= 2:
        cls = "stage-node stage-elevated"
        badge = '<span class="stage-badge" style="background:rgba(245,158,11,0.22);color:#FCD34D;">QUEUE RIPPLE</span>'
    else:
        cls = "stage-node stage-healthy"
        badge = '<span class="stage-badge" style="background:rgba(16,185,129,0.18);color:#6EE7B7;">NOMINAL</span>'
    nodes_html.append(f'<div class="{cls}"><div class="stage-title">{stage_label}</div><div class="stage-stat">Mean: {mean_q:.2f} | Max: {max_q}</div>{badge}</div>')
nodes_html.append("</div>")
st.markdown("".join(nodes_html), unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "Real-Time Concurrent Timeline",
    "100 ms Window Diagnostic Deep-Dive",
    "Run Episode & Per-Class Breakdown",
])

with tab1:
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.28, 0.30, 0.42],
        subplot_titles=(
            "Initiator / Host Queue Depths (CPU, PCIe, NIC)",
            "Fabric & Target Queue Depths (Network, Target NIC, Target PCIe, SSD)",
            "Ground-Truth Episodes (Shaded Bars) vs. AI Multi-Label Detections (100 ms Markers)",
        ),
    )
    fig.add_trace(go.Scatter(x=q_run["time"], y=q_run["host_cpu_q"], name="Host CPU Q", line=dict(color="#38BDF8", width=1.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=q_run["time"], y=q_run["host_pcie_q"], name="Host PCIe Q", line=dict(color="#FB923C", width=1.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=q_run["time"], y=q_run["host_nic_q"], name="Host NIC Q", line=dict(color="#94A3B8", width=1.0)), row=1, col=1)

    fig.add_trace(go.Scatter(x=q_run["time"], y=q_run["network_q"], name="Network Q", line=dict(color="#34D399", width=1.2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=q_run["time"], y=q_run["target_nic_q"], name="Target NIC Q", line=dict(color="#F43F5E", width=1.2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=q_run["time"], y=q_run["target_pcie_q"], name="Target PCIe Q", line=dict(color="#FBBF24", width=1.1)), row=2, col=1)
    fig.add_trace(go.Scatter(x=q_run["time"], y=q_run["ssd_q"], name="SSD Q", line=dict(color="#A78BFA", width=1.3)), row=2, col=1)

    midpoints = 0.5 * (p_run["window_start"].values + p_run["window_end"].values)
    for j, fname in enumerate(FAULT_CLASSES):
        meta = FAULT_META[fname]
        for _, ep in gt_run[gt_run["fault"] == fname].iterrows():
            fig.add_shape(
                type="rect", x0=float(ep["start_time"]), x1=float(ep["end_time"]),
                y0=j - 0.34, y1=j + 0.34, fillcolor=meta["color"], opacity=0.22,
                line=dict(color=meta["color"], width=1), row=3, col=1,
            )
        det_mask = y_pred[:, j] == 1
        fig.add_trace(
            go.Scatter(
                x=midpoints[det_mask], y=np.full(np.sum(det_mask), j), mode="markers",
                name=f"AI: {meta['label']}",
                marker=dict(symbol="square", size=8, color=meta["color"], line=dict(color="#0B0F19", width=0.8)),
            ),
            row=3, col=1,
        )

    for r in (1, 2, 3):
        fig.add_vrect(x0=ws, x1=we, fillcolor="rgba(56, 189, 248, 0.14)", line=dict(color="#38BDF8", width=1.2, dash="dot"), row=r, col=1)

    fig.update_yaxes(title_text="Depth", gridcolor="#1E293B", zerolinecolor="#1E293B", row=1, col=1)
    fig.update_yaxes(title_text="Depth", gridcolor="#1E293B", zerolinecolor="#1E293B", row=2, col=1)
    fig.update_yaxes(tickvals=list(range(len(FAULT_CLASSES))), ticktext=[FAULT_META[f]["label"] for f in FAULT_CLASSES], autorange="reversed", gridcolor="#1E293B", row=3, col=1)
    fig.update_xaxes(title_text="Simulation Time (ms)", gridcolor="#1E293B", range=[0, 8000], row=3, col=1)
    fig.update_xaxes(gridcolor="#1E293B", range=[0, 8000], row=1, col=1)
    fig.update_xaxes(gridcolor="#1E293B", range=[0, 8000], row=2, col=1)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0B0F19", height=640,
        margin=dict(l=20, r=20, t=65, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1, font=dict(size=10)),
        hovermode="x unified",
    )
    render_plotly(fig)

with tab2:
    c_left, c_right = st.columns([1.05, 1.15])
    with c_left:
        st.markdown(f"#### Classifier Chain Probabilities (`{int(ws)}-{int(we)} ms`)")
        true_pills = "".join(f'<span class="fault-pill" style="background:rgba(56,189,248,0.16);border:1px solid {FAULT_META[f]["color"]};color:#F8FAFC;">{FAULT_META[f]["label"]}</span>' for f in active_true_faults) or '<span style="color:#64748B;font-size:0.84rem;">Baseline (No Active Fault)</span>'
        pred_pills = "".join(f'<span class="fault-pill" style="background:rgba(244,63,94,0.18);border:1px solid {FAULT_META[f]["color"]};color:#F8FAFC;">{FAULT_META[f]["label"]}</span>' for f in active_pred_faults) or '<span style="color:#64748B;font-size:0.84rem;">Baseline (No Fault Predicted)</span>'
        st.markdown(f"**Ground Truth:** {true_pills}", unsafe_allow_html=True)
        st.markdown(f"**AI Prediction:** {pred_pills}", unsafe_allow_html=True)

        win_probs = probs[selected_win_idx]
        thresh_vals = [thresholds[f] for f in FAULT_CLASSES]
        labels = [FAULT_META[f]["label"] for f in FAULT_CLASSES]
        bar_colors = [FAULT_META[f]["color"] if y_pred[selected_win_idx, j] == 1 else "#334155" for j, f in enumerate(FAULT_CLASSES)]

        fig_prob = go.Figure(go.Bar(
            y=labels[::-1], x=win_probs[::-1], orientation="h", marker_color=bar_colors[::-1],
            text=[f"{p:.2f} (thr {t:.2f})" for p, t in zip(win_probs[::-1], thresh_vals[::-1])],
            textposition="outside",
        ))
        fig_prob.update_layout(
            template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0B0F19", height=320,
            margin=dict(l=15, r=65, t=20, b=25),
            xaxis=dict(range=[0, 1.22], title="Predicted Probability", gridcolor="#1E293B"),
            yaxis=dict(gridcolor="#1E293B"), showlegend=False,
        )
        render_plotly(fig_prob)

    with c_right:
        st.markdown(f"#### High-Resolution 1 ms Queue Waveform (`{int(ws)}-{int(we)} ms`)")
        fig_win = go.Figure()
        wave_colors = ["#38BDF8", "#FB923C", "#94A3B8", "#34D399", "#F43F5E", "#FBBF24", "#A78BFA"]
        for (stage_col, stage_label), wcol in zip(PIPELINE_STAGES, wave_colors):
            fig_win.add_trace(go.Scatter(
                x=q_win["time"], y=q_win[stage_col], mode="lines+markers",
                name=stage_label.split(". ")[1], line=dict(color=wcol, width=1.6), marker=dict(size=4),
            ))
        fig_win.update_layout(
            template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0B0F19", height=385,
            margin=dict(l=15, r=15, t=20, b=25),
            xaxis=dict(title="Time (ms)", gridcolor="#1E293B"),
            yaxis=dict(title="Queue Depth", gridcolor="#1E293B"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
        )
        render_plotly(fig_win)

with tab3:
    col_a, col_b = st.columns([1.15, 1.0])
    with col_a:
        st.markdown(f"#### Per-Class Detection Metrics (Test Run #{selected_run})")
        rows_m = []
        for j, f in enumerate(FAULT_CLASSES):
            yt, yp = y_true[:, j], y_pred[:, j]
            tp = int(np.sum((yt == 1) & (yp == 1)))
            fp = int(np.sum((yt == 0) & (yp == 1)))
            fn = int(np.sum((yt == 1) & (yp == 0)))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            rows_m.append({
                "Interference Class": FAULT_META[f]["label"],
                "Active Windows": int(np.sum(yt)),
                "Detected Windows": int(np.sum(yp)),
                "Precision": round(prec, 3),
                "Recall": round(rec, 3),
                "F1-Score": round(f1, 3),
            })
        render_dataframe(pd.DataFrame(rows_m))

    with col_b:
        st.markdown(f"#### Injected Ground-Truth Fault Schedule (Run #{selected_run})")
        ep_disp = gt_run.copy()
        ep_disp["Fault"] = ep_disp["fault"].map(lambda x: FAULT_META.get(x, {}).get("label", x))
        ep_disp["Window (ms)"] = ep_disp.apply(lambda r: f"{int(r['start_time'])}-{int(r['end_time'])} ms", axis=1)
        cols_to_show = ["Fault", "Window (ms)"]
        if "intensity" in ep_disp.columns:
            ep_disp["Intensity"] = ep_disp["intensity"].map(lambda v: f"{float(v):.2f}x")
            cols_to_show.append("Intensity")
        render_dataframe(ep_disp[cols_to_show])