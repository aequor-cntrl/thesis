import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from helpers import T_CORRUPTION, adam_1d, adam_2d, momentum_1d, momentum_2d


RESULTS_DIR = Path(__file__).resolve().parent / "importance_analysis"
MODEL_DIR = Path(__file__).resolve().parent
LOSS_METRIC = "positive cumulative excess loss"
RECOVERY_RESULTS = RESULTS_DIR / "practical_recovery_results.csv"

COMPONENTS = {
    "Momentum": {
        "weights": "Weights",
        "velocity": "Velocity",
        "weights_velocity": "Weights × velocity",
    },
    "Adam": {
        "weights": "Weights",
        "m": "First moment (m)",
        "v": "Second moment (v)",
        "weights_m": "Weights × m",
        "m_v": "m × v",
        "weights_v": "Weights × v",
    },
}


@st.cache_data
def load_results(optimizer):
    filename = f"shapley_{optimizer.lower()}_results.csv"
    return pd.read_csv(RESULTS_DIR / filename)


@st.cache_data
def load_recovery_results():
    return pd.read_csv(RECOVERY_RESULTS)


def rollback_break_even(results, replay_cost, checkpoint_cost):
    cases = results.pivot(
        index=["dimension", "fault step", "detection delay", "error", "direction"],
        columns="strategy",
        values=[LOSS_METRIC, "replay steps"],
    )
    comparison = pd.DataFrame({
        "Restart loss": cases[(LOSS_METRIC, "Restart Adam")],
        "Rollback loss": cases[(LOSS_METRIC, "Rollback and replay")],
        "Replay steps": cases[("replay steps", "Rollback and replay")],
    }).reset_index()
    comparison["Loss avoided"] = comparison["Restart loss"] - comparison["Rollback loss"]
    comparison["Rollback cost"] = checkpoint_cost + replay_cost * comparison["Replay steps"]
    comparison["Net benefit"] = comparison["Loss avoided"] - comparison["Rollback cost"]
    comparison["Break-even cost per replay step"] = (
        comparison["Loss avoided"] - checkpoint_cost
    ) / comparison["Replay steps"]
    comparison["Preferred"] = np.where(
        comparison["Net benefit"] > 0, "Rollback", "Restart Adam"
    )
    return comparison


def recovery_page():
    st.caption(
        "Adam recovery over 50 steps after detection. Rollback uses a clean checkpoint "
        "taken before the fault and replays the skipped steps."
    )
    if not RECOVERY_RESULTS.exists():
        st.info("Run practical_recovery.py to generate the comparison data.")
        return

    results = load_recovery_results()
    dimension = st.selectbox("Dimension", ["1D", "2D"])
    fault_step = st.selectbox("Fault step", [10, 25, 50, 75])
    delay = st.selectbox("Detection delay", [0, 4, 16])
    error = st.selectbox("Error magnitude", [10, 50, 100, 1000])
    direction = st.selectbox("Error direction", ["Positive", "Negative"])
    selected = results.loc[
        (results["dimension"] == dimension)
        & (results["fault step"] == fault_step)
        & (results["detection delay"] == delay)
        & (results["error"] == error)
        & (results["direction"] == direction)
    ]
    st.subheader("Detected fault")
    st.dataframe(
        selected[["strategy", LOSS_METRIC, "signed cumulative excess loss", "peak excess loss", "final loss", "replay steps", "total optimizer steps"]],
        hide_index=True,
        alt="Adam recovery loss outcomes and optimizer step cost for a detected fault.",
    )

    false_alarm = results.loc[
        (results["dimension"] == dimension)
        & (results["fault step"] == fault_step)
        & (results["detection delay"] == delay)
        & (results["direction"] == "False alarm")
    ]
    st.subheader("Healthy run with a false alarm")
    st.dataframe(
        false_alarm[["strategy", LOSS_METRIC, "signed cumulative excess loss", "peak excess loss", "final loss", "replay steps", "total optimizer steps"]],
        hide_index=True,
        alt="Loss and optimizer step cost when recovery is triggered without a fault.",
    )

    st.subheader("Rollback break-even")
    st.caption(
        "Costs are expressed in units of positive cumulative excess loss. "
        "Rollback wins when loss avoided exceeds fixed checkpoint cost plus replay cost. "
        "The fixed cost represents checkpoint storage and access charged to rollback; "
        "detection cost is shared by both strategies."
    )
    replay_cost = st.number_input(
        "Cost per replayed optimizer step", min_value=0.0, value=0.1, step=0.1
    )
    checkpoint_cost = st.number_input(
        "Fixed checkpoint cost", min_value=0.0, value=0.0, step=0.1
    )
    comparison = rollback_break_even(results, replay_cost, checkpoint_cost)
    current = comparison.loc[
        (comparison["dimension"] == dimension)
        & (comparison["fault step"] == fault_step)
        & (comparison["detection delay"] == delay)
        & (comparison["error"] == error)
        & (comparison["direction"] == direction)
    ]
    st.dataframe(
        current[["Loss avoided", "Replay steps", "Rollback cost", "Net benefit", "Break-even cost per replay step", "Preferred"]],
        hide_index=True,
        alt="Loss avoided by rollback, its replay and checkpoint cost, and the break-even decision.",
    )
    false_alarm_comparison = comparison.loc[
        (comparison["dimension"] == dimension)
        & (comparison["fault step"] == fault_step)
        & (comparison["detection delay"] == delay)
        & (comparison["direction"] == "False alarm")
    ]
    st.caption("False alarm at the same time and detection delay")
    st.dataframe(
        false_alarm_comparison[["Loss avoided", "Replay steps", "Rollback cost", "Net benefit", "Break-even cost per replay step", "Preferred"]],
        hide_index=True,
        alt="Break-even rollback decision when no fault occurred.",
    )
    fault_cases = comparison.loc[comparison["direction"] != "False alarm"]
    st.caption(
        f"Across {len(fault_cases)} tested faults, rollback is preferred in "
        f"{(fault_cases['Preferred'] == 'Rollback').sum()} cases at these costs."
    )


def normalize_adam(frame, component_columns):
    normalized = frame.copy()
    groups = [component_columns[:3], component_columns[3:]]
    for group in groups:
        scale = normalized[group].abs().sum(axis=1).replace(0, np.nan)
        normalized[group] = normalized[group].div(scale, axis=0).fillna(0)
    return normalized


@st.cache_data
def load_conditional_effects(dimension, direction, errors):
    frames = []
    for error in errors:
        path = (
            MODEL_DIR
            / direction.lower()
            / f"error_{error}"
            / "results"
            / f"{dimension}_adam_results.csv"
        )
        results = pd.read_csv(path)
        results = results.loc[
            (~results["corrupted weights?"])
            & (~results["reset?"])
            & (~results["rollback?"])
            & (~results["restarted optim?"])
            & (results["corrupted m?"] | results["corrupted v?"])
        ]
        coalitions = results.pivot(
            index="detection delay",
            columns=["corrupted m?", "corrupted v?"],
            values=LOSS_METRIC,
        )
        frames.append(
            pd.DataFrame(
                {
                    "error": error,
                    "detection_delay": coalitions.index,
                    "V given m": coalitions[(True, True)] - coalitions[(True, False)],
                    "m given V": coalitions[(True, True)] - coalitions[(False, True)],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@st.cache_data
def calculate_gradient_diagnostics(optimizer, dimension, errors):
    fault_steps = (10, 25, T_CORRUPTION, 75)
    if optimizer == "Momentum" and dimension == "1D":
        theta, _, _ = momentum_1d(5, 0.1, 0.9, T_CORRUPTION, 0, 0, "clean", [], [])
    elif optimizer == "Momentum":
        theta, _, _ = momentum_2d(5, 5, 0.1, 0.9, T_CORRUPTION, 0, 0, "clean", [], [])
    elif dimension == "1D":
        theta, _, _ = adam_1d(
            5, 0.1, 0.9, 0.99, T_CORRUPTION, 0, 0, "clean", [], [], []
        )
    else:
        theta, _, _ = adam_2d(
            5, 5, 0.1, 0.9, 0.99, T_CORRUPTION, 0, 0, "clean", [], [], []
        )

    rows = []
    for fault_step in fault_steps:
        state = np.atleast_1d(theta[fault_step]).astype(float)
        gradient = np.array([2 * state[0]])
        if dimension == "2D":
            gradient = np.array([2 * state[0] + state[1], state[0] + 2 * state[1]])
        coordinate_names = ["x", "y"][: len(gradient)]

        for error in errors:
            for direction, sign in [("Positive", 1), ("Negative", -1)]:
                error_vector = np.zeros_like(gradient)
                error_vector[0] = sign * error
                corrupted_gradient = gradient + error_vector
                error_alignment = np.dot(error_vector, gradient) / (
                    np.linalg.norm(error_vector) * np.linalg.norm(gradient)
                )
                gradient_alignment = np.dot(corrupted_gradient, gradient) / (
                    np.linalg.norm(corrupted_gradient) * np.linalg.norm(gradient)
                )
                flipped = np.flatnonzero(np.sign(corrupted_gradient) != np.sign(gradient))
                row = {
                    "Fault step": fault_step,
                    "Error": error,
                    "Direction": direction,
                    "Affected coordinates": "x",
                    "Gradient at x": gradient[0],
                    "Error–gradient alignment": error_alignment,
                    "Relative error magnitude": np.linalg.norm(error_vector)
                    / np.linalg.norm(gradient),
                    "Gradient alignment": gradient_alignment,
                    "Flipped coordinates": ", ".join(coordinate_names[i] for i in flipped)
                    or "None",
                }
                rows.append(row)
    return pd.DataFrame(rows)


@st.cache_data
def load_sign_asymmetry(optimizer, dimension, errors):
    frames = []
    for error in errors:
        losses = {}
        for direction in ["positive", "negative"]:
            path = (
                MODEL_DIR
                / direction
                / f"error_{error}"
                / "results"
                / f"{dimension}_{optimizer.lower()}_results.csv"
            )
            results = pd.read_csv(path)
            state_columns = ["corrupted weights?", "corrupted velocities?"]
            if optimizer == "Adam":
                state_columns = ["corrupted weights?", "corrupted m?", "corrupted v?"]
            selected = results.loc[
                results[state_columns].all(axis=1)
                & (~results["reset?"])
                & (~results["rollback?"])
            ]
            if optimizer == "Adam":
                selected = selected.loc[~selected["restarted optim?"]]
            losses[direction] = selected.set_index("detection delay")[LOSS_METRIC]

        asymmetry = (losses["positive"] - losses["negative"]) / (
            losses["positive"] + losses["negative"] + 1e-12
        )
        frames.append(
            pd.DataFrame(
                {
                    "error": error,
                    "detection_delay": asymmetry.index,
                    "sign_asymmetry": asymmetry,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def render_heatmap(values, title, alt):
    color_limit = max(float(np.abs(values.to_numpy()).max()), 1e-12)
    heatmap_data = []
    for row in range(len(values.index)):
        for column in range(len(values.columns)):
            value = float(f"{values.iloc[row, column]:.3g}")
            heatmap_data.append([column, row, value])

    st.echarts_chart(
        {
            "title": {"text": title, "left": "center"},
            "tooltip": {"position": "top"},
            "grid": {"top": 65, "right": 45, "bottom": 100, "left": 135},
            "xAxis": {
                "type": "category",
                "name": "Error magnitude and detection delay",
                "nameLocation": "middle",
                "nameGap": 55,
                "data": list(values.columns),
                "splitArea": {"show": True},
            },
            "yAxis": {
                "type": "category",
                "name": "Component",
                "data": list(values.index),
                "splitArea": {"show": True},
            },
            "visualMap": {
                "min": -color_limit,
                "max": color_limit,
                "calculable": True,
                "orient": "horizontal",
                "left": "center",
                "bottom": 0,
                "inRange": {"color": ["#2A6F97", "#F3EFE3", "#C8553D"]},
            },
            "series": [
                {
                    "name": "Value",
                    "type": "heatmap",
                    "data": heatmap_data,
                    "label": {"show": True, "formatter": "{@[2]}"},
                    "emphasis": {"itemStyle": {"shadowBlur": 8}},
                }
            ],
        },
        height=500,
        width="stretch",
        alt=alt,
    )


@st.cache_data
def load_adam_payoff(dimension, direction, error):
    path = (
        MODEL_DIR
        / direction.lower()
        / f"error_{error}"
        / "results"
        / f"{dimension}_adam_results.csv"
    )
    results = pd.read_csv(path)
    return results.loc[
        results[["corrupted weights?", "corrupted m?", "corrupted v?"]].all(axis=1)
        & (~results["reset?"])
        & (~results["rollback?"])
        & (~results["restarted optim?"])
    ].sort_values("detection delay")


def normalization_page():
    dimension = st.sidebar.selectbox("Dimension", ["1D", "2D"], key="norm_dimension")
    direction = st.sidebar.selectbox(
        "Error direction", ["Positive", "Negative"], key="norm_direction"
    )
    error = st.sidebar.selectbox(
        "Error magnitude", [10, 50, 100, 1000], key="norm_error"
    )

    component_columns = [f"shapley_{name}" for name in COMPONENTS["Adam"]]
    results = load_results("Adam")
    selected = results.loc[
        (results["optimizer"] == f"adam_{dimension[0]}d")
        & (results["direction"] == direction.lower())
        & (results["error"] == error)
    ].sort_values("detection_delay")

    normalized = normalize_adam(selected, component_columns)
    normalized_values = normalized.set_index("detection_delay")[component_columns].T
    normalized_values.index = COMPONENTS["Adam"].values()
    normalized_values.columns = [f"Delay {delay}" for delay in normalized_values.columns]
    render_heatmap(
        normalized_values,
        "Normalized Adam importance",
        "Normalized Adam main and interaction importance by detection delay.",
    )

    st.latex(r"S_{\mathrm{main}}=|\phi_w|+|\phi_m|+|\phi_V|")
    st.latex(r"S_{\mathrm{interaction}}=|\phi_{w,m}|+|\phi_{m,V}|+|\phi_{w,V}|")
    scales = pd.DataFrame(
        {
            "Detection delay": selected["detection_delay"],
            "Main effects": selected[component_columns[:3]].abs().sum(axis=1),
            "Interactions": selected[component_columns[3:]].abs().sum(axis=1),
        }
    )
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "legend": {},
            "dataset": {"source": scales},
            "xAxis": {"type": "category", "name": "Detection delay"},
            "yAxis": {"type": "value", "name": "Raw absolute Shapley total"},
            "series": [{"type": "line"}, {"type": "line"}],
        },
        height=400,
        width="stretch",
        alt="Raw main-effect and interaction totals underlying Adam normalization.",
    )

    payoff = load_adam_payoff(dimension, direction, error)
    payoff_values = payoff[
        ["detection delay", "cumulative excess loss", "positive cumulative excess loss"]
    ].rename(
        columns={
            "detection delay": "Detection delay",
            "cumulative excess loss": "Signed cumulative excess",
            "positive cumulative excess loss": "Positive cumulative excess",
        }
    )
    st.latex(r"L_{\mathrm{signed}}=\sum_t(L_{\mathrm{corrupted},t}-L_{\mathrm{clean},t})")
    st.latex(r"L_{+}=\sum_t\max(L_{\mathrm{corrupted},t}-L_{\mathrm{clean},t},0)")
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "legend": {},
            "dataset": {"source": payoff_values},
            "xAxis": {"type": "category", "name": "Detection delay"},
            "yAxis": {"type": "value", "name": "Cumulative excess loss"},
            "series": [{"type": "line"}, {"type": "line"}],
        },
        height=400,
        width="stretch",
        alt="Signed and positive-only cumulative excess loss by detection delay.",
    )


def importance_page():
    
    if st.sidebar.button("Run quadratic models"):
        with st.spinner("Running quadratic models..."):
            completed = subprocess.run(
                [sys.executable, "main.py"],
                cwd=MODEL_DIR,
                capture_output=True,
                text=True,
            )
        if completed.returncode == 0:
            load_results.clear()
            load_conditional_effects.clear()
            load_sign_asymmetry.clear()
            load_adam_payoff.clear()
            st.success("Quadratic models completed and the result data was refreshed.")
        else:
            st.error("The quadratic models did not complete successfully.")
    
    optimizer = st.sidebar.selectbox("Optimizer", ["Momentum", "Adam"])
    dimension = st.sidebar.selectbox("Dimension", ["1D", "2D"])
    direction = st.sidebar.selectbox("Error direction", ["Positive", "Negative"])
    
    normalization_options = ["Raw", "Normalized"] if optimizer == "Adam" else ["Raw"]
    normalization = st.sidebar.selectbox("Values", normalization_options)
    
    component_labels = COMPONENTS[optimizer]
    component_columns = [f"shapley_{name}" for name in component_labels]
    results = load_results(optimizer)
    
    filtered = results.loc[
        (results["optimizer"] == f"{optimizer.lower()}_{dimension[0]}d")
        & (results["direction"] == direction.lower())
    ].copy()
    
    if normalization == "Normalized":
        filtered = normalize_adam(filtered, component_columns)
    
    filtered = filtered.sort_values(["error", "detection_delay"])
    filtered["case"] = filtered.apply(
        lambda row: f"Error {row['error']}\nDelay {row['detection_delay']}",
        axis=1,
    )
    
    heatmap_values = filtered.set_index("case")[component_columns].T
    heatmap_values.index = component_labels.values()
    
    chart_title = (
        f"{optimizer} {dimension} — {direction.lower()} errors "
        f"({normalization.lower()})"
    )
    
    render_heatmap(
        heatmap_values,
        chart_title,
        alt=(
            f"Signed Shapley importance for {optimizer} {dimension} with "
            f"{direction.lower()} errors across error sizes and detection delays."
        ),
    )
    
    if optimizer == "Adam":
        conditional = load_conditional_effects(
            dimension,
            direction,
            tuple(sorted(results["error"].unique())),
        )
        conditional["case"] = conditional.apply(
            lambda row: f"Error {row['error']}\nDelay {row['detection_delay']}",
            axis=1,
        )
        conditional_values = conditional.set_index("case")[["V given m", "m given V"]].T
        st.latex(r"\Delta_{V\mid m}=L(m,V)-L(m)")
        st.latex(r"\Delta_{m\mid V}=L(m,V)-L(V)")
        render_heatmap(
            conditional_values,
            "Conditional moment effects",
            alt=(
                "Change in positive cumulative excess loss from adding V corruption "
                "after m corruption and adding m corruption after V corruption."
            ),
        )
    
    errors = tuple(sorted(results["error"].unique()))
    diagnostics = calculate_gradient_diagnostics(optimizer, dimension, errors)
    
    st.subheader("Error–gradient diagnostics across fault steps")
    st.caption("Clean trajectory at steps 10, 25, 50, and 75; the injected error affects x.")
    st.latex(r"\operatorname{align}(e,g)=\frac{e^\top g}{\lVert e\rVert\lVert g\rVert}")
    st.latex(r"r=\frac{\lVert e\rVert}{\lVert g\rVert}")
    st.latex(r"\operatorname{align}(g+e,g)=\frac{(g+e)^\top g}{\lVert g+e\rVert\lVert g\rVert}")
    st.latex(r"\mathcal{F}=\{i:\operatorname{sign}(g_i+e_i)\ne\operatorname{sign}(g_i)\}")
    st.dataframe(
        diagnostics,
        hide_index=True,
        width="stretch",
        alt="Error alignment, relative magnitude, resulting gradient alignment, and flipped coordinates.",
    )
    
    asymmetry = load_sign_asymmetry(optimizer, dimension, errors)
    st.subheader("Sign asymmetry")
    st.latex(r"A=\frac{L_{+}-L_{-}}{L_{+}+L_{-}+\varepsilon}")
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item"},
            "legend": {},
            "xAxis": {"type": "log", "name": "Error magnitude"},
            "yAxis": {"type": "value", "name": "Sign asymmetry", "min": -1, "max": 1},
            "series": [
                {
                    "name": f"Delay {delay}",
                    "type": "scatter",
                    "symbolSize": 11,
                    "data": group[["error", "sign_asymmetry"]].values.tolist(),
                }
                for delay, group in asymmetry.groupby("detection_delay")
            ],
        },
        height=420,
        width="stretch",
        alt=(
            f"Sign asymmetry in positive cumulative excess loss for {optimizer} "
            f"{dimension} across error magnitudes and detection delays."
        ),
    )


st.set_page_config(page_title="Importance analysis", layout="wide")
page = st.navigation(
    [
        st.Page(
            importance_page,
            title="Importance analysis",
            icon=":material/grid_view:",
            help="Explore Shapley importance, conditional moment effects, and error diagnostics.",
        ),
        st.Page(
            normalization_page,
            title="Normalization tracking",
            icon=":material/monitoring:",
            help="Compare normalized Adam importance with its raw scale and cumulative-loss payoff.",
        ),
        st.Page(
            recovery_page,
            title="Recovery strategies",
            icon=":material/healing:",
            help="Compare Adam recovery outcomes, replay cost, and false alarms.",
        ),
    ],
    position="top",
)
st.title(page.title, icon=page.icon)
page.run()
