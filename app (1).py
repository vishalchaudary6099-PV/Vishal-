"""Interactive Streamlit UI for Student Final Score Prediction & Model Comparison."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.modeling import (
    DEFAULT_DATA_PATH,
    FEATURE_COLS,
    FEATURE_LABELS,
    FEATURE_SPECS,
    PRESETS,
    REQUIRED_COLUMNS,
    TARGET_COL,
    TARGET_LABEL,
    classify_score,
    clip_score,
    evaluate_and_fit,
    load_dataset,
    predict_all,
)

PRIMARY_TEAL = "#0f766e"
MODEL_COLORS = {
    "Linear Regression": "#0f766e",
    "Ridge Regression": "#0284c7",
    "Random Forest": "#d97706",
}

st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject refined academic teal/slate CSS matching the dataset reference sheet
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3.75rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .hero-banner {
        background: linear-gradient(125deg, #0f766e 0%, #0d9488 60%, #115e59 100%);
        color: #ffffff;
        padding: 1.5rem 1.8rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 118, 110, 0.16);
    }
    .hero-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        opacity: 0.85;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        line-height: 1.15;
    }
    .hero-sub {
        font-size: 0.96rem;
        opacity: 0.92;
        margin: 0;
    }
    .pill-row {
        margin-top: 0.9rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-pill {
        display: inline-block;
        padding: 0.24rem 0.72rem;
        font-size: 0.78rem;
        font-weight: 600;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.26);
        color: #ffffff;
    }
    .pred-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.4rem 1.5rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.9rem;
    }
    .pred-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #64748b;
        margin-bottom: 0.35rem;
    }
    .pred-value-row {
        display: flex;
        align-items: baseline;
        gap: 0.65rem;
        flex-wrap: wrap;
    }
    .pred-score {
        font-size: 3.1rem;
        font-weight: 800;
        line-height: 1.05;
        color: #0f172a;
        letter-spacing: -0.03em;
    }
    .pred-denom {
        font-size: 1.15rem;
        font-weight: 600;
        color: #94a3b8;
    }
    .band-badge {
        display: inline-block;
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        color: #ffffff;
        margin-left: auto;
    }
    .pred-meta {
        margin-top: 0.6rem;
        font-size: 0.88rem;
        color: #475569;
    }
    .mini-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.8rem 0.72rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .mini-card-active {
        border-color: #0f766e;
        box-shadow: 0 0 0 1px #0f766e, 0 4px 12px rgba(15, 118, 110, 0.12);
    }
    .mini-title {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-bottom: 0.25rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .mini-value {
        font-size: 1.4rem;
        font-weight: 800;
        color: #0f172a;
    }
    .mini-note {
        font-size: 0.73rem;
        color: #64748b;
        margin-top: 0.15rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_default_data() -> pd.DataFrame:
    return load_dataset(DEFAULT_DATA_PATH)


@st.cache_resource(show_spinner=False)
def cached_train_bundle(
    df_json: str,
    ridge_alpha: float,
    rf_estimators: int,
    rf_max_depth: int,
) -> dict:
    df = pd.read_json(io.StringIO(df_json))
    return evaluate_and_fit(
        df,
        ridge_alpha=ridge_alpha,
        rf_estimators=rf_estimators,
        rf_max_depth=rf_max_depth,
    )


def apply_preset(values: dict[str, float]) -> None:
    for col, val in values.items():
        st.session_state[f"input_{col}"] = float(val)


def init_input_state(df: pd.DataFrame) -> None:
    for spec in FEATURE_SPECS:
        key = f"input_{spec.name}"
        if key not in st.session_state:
            mean_val = float(df[spec.name].mean())
            st.session_state[key] = round(round(mean_val / spec.step) * spec.step, 2)


def make_score_gauge(score: float, df_min: float, df_mean: float, df_max: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=clip_score(score),
            number={"suffix": "", "font": {"size": 28, "color": "#0f172a"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#cbd5e1"},
                "bar": {"color": PRIMARY_TEAL, "thickness": 0.3},
                "bgcolor": "#f1f5f9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 60], "color": "#fee2e2"},
                    {"range": [60, 75], "color": "#fef3c7"},
                    {"range": [75, 85], "color": "#e0f2fe"},
                    {"range": [85, 100], "color": "#ccfbf1"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 3},
                    "thickness": 0.78,
                    "value": df_mean,
                },
            },
        )
    )
    fig.add_annotation(
        x=0.5,
        y=-0.12,
        text=f"Observed range: {df_min:.1f}–{df_max:.1f}  |  Black tick = Dataset mean ({df_mean:.2f})",
        showarrow=False,
        font={"size": 11, "color": "#64748b"},
    )
    fig.update_layout(
        height=210,
        margin={"l": 18, "r": 18, "t": 14, "b": 28},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "sans-serif"},
    )
    return fig


# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    uploaded_file = st.file_uploader(
        "Upload custom CSV (optional)",
        type=["csv"],
        help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}",
    )

    dataset_label = "PDF Reference Dataset"
    if uploaded_file is not None:
        try:
            df = load_dataset(uploaded_file)
            dataset_label = uploaded_file.name
            st.success(f"Loaded {len(df)} records from {uploaded_file.name}")
        except ValueError as exc:
            st.error(f"Invalid CSV: {exc}")
            df = cached_default_data()
            st.info("Falling back to default reference dataset.")
    else:
        df = cached_default_data()

    with st.expander("Model Hyperparameters", expanded=False):
        ridge_alpha = st.slider("Ridge regularization (alpha)", 0.1, 20.0, 1.0, 0.1)
        rf_estimators = st.slider("Random Forest trees", 50, 500, 200, 50)
        rf_max_depth = st.slider("Random Forest max depth", 2, 10, 5, 1)

    bundle = cached_train_bundle(
        df.to_json(),
        ridge_alpha=ridge_alpha,
        rf_estimators=rf_estimators,
        rf_max_depth=rf_max_depth,
    )

    model_names = list(bundle["models"].keys())
    best_model = bundle["best_model"]
    default_idx = model_names.index(best_model)

    selected_model = st.selectbox(
        "Active Prediction Model",
        options=model_names,
        index=default_idx,
        help="Defaults to the model with the lowest Leave-One-Out CV RMSE.",
    )
    if selected_model == best_model:
        st.caption(f"✅ Best by LOO-CV RMSE ({bundle['metrics'].iloc[0]['LOO-CV RMSE']:.2f} pts)")

    st.divider()
    st.markdown("**Dataset Note**")
    st.caption(
        f"Source: `{dataset_label}` ({len(df)} rows). Because the sample size is small, "
        "metrics use Leave-One-Out and K-Fold cross-validation rather than a single split. "
        "Notice the strong correlation across features when interpreting coefficients."
    )

init_input_state(df)

# --- Hero Header ---
df_min = float(df[TARGET_COL].min())
df_mean = float(df[TARGET_COL].mean())
df_max = float(df[TARGET_COL].max())

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-eyebrow">Student Performance Dataset • Regression Workbench</div>
        <h1 class="hero-title">🎓 Student Final Score Predictor</h1>
        <p class="hero-sub">
            Compare Linear Regression, Ridge Regression, and Random Forest models on real academic
            indicators and explore how each factor shifts predicted final scores.
        </p>
        <div class="pill-row">
            <span class="hero-pill">{len(df)} Records</span>
            <span class="hero-pill">5 Input Features</span>
            <span class="hero-pill">3 Models Compared</span>
            <span class="hero-pill">Best CV Model: {best_model}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Main Tabs ---
tab_predict, tab_compare, tab_explore = st.tabs(
    ["🔮 Predict Score", "📊 Model Comparison", "🗂️ Data Explorer"]
)

# =====================================================================
# TAB 1: PREDICT SCORE
# =====================================================================
with tab_predict:
    col_inputs, col_output = st.columns([1.05, 1.15], gap="large")

    with col_inputs:
        st.subheader("Student Profile Inputs")
        st.caption("Adjust sliders or pick a preset profile below.")

        preset_cols = st.columns(len(PRESETS))
        for pcol, (preset_name, preset_vals) in zip(preset_cols, PRESETS.items()):
            pcol.button(
                preset_name,
                width="stretch",
                on_click=apply_preset,
                args=(preset_vals,),
            )

        st.markdown("")
        input_values: dict[str, float] = {}
        extrapolated_features: list[str] = []

        for spec in FEATURE_SPECS:
            obs_min, obs_max = bundle["observed_ranges"][spec.name]
            val = st.slider(
                f"{spec.label} ({spec.unit})",
                min_value=spec.slider_min,
                max_value=spec.slider_max,
                step=spec.step,
                key=f"input_{spec.name}",
                help=f"{spec.description} Dataset range: {obs_min:g}–{obs_max:g} {spec.unit}.",
            )
            input_values[spec.name] = float(val)
            if val < obs_min or val > obs_max:
                extrapolated_features.append(
                    f"{spec.label} ({val:g} vs observed {obs_min:g}–{obs_max:g})"
                )

    raw_preds = predict_all(bundle["models"], input_values)
    active_raw = raw_preds[selected_model]
    active_clipped = clip_score(active_raw)
    ensemble_mean = float(np.mean(list(raw_preds.values())))
    band_label, band_color = classify_score(active_clipped)
    delta_mean = active_clipped - df_mean

    with col_output:
        st.subheader("Prediction Result")

        delta_sign = "+" if delta_mean >= 0 else ""
        clip_note = (
            f" · Raw linear output: {active_raw:.1f} (capped to 0–100)"
            if abs(active_raw - active_clipped) > 0.05
            else ""
        )

        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-label">Predicted Final Score · {selected_model}</div>
                <div class="pred-value-row">
                    <span class="pred-score">{active_clipped:.1f}</span>
                    <span class="pred-denom">/ 100</span>
                    <span class="band-badge" style="background:{band_color};">{band_label}</span>
                </div>
                <div class="pred-meta">
                    <strong>{delta_sign}{delta_mean:.1f} pts</strong> vs dataset mean ({df_mean:.2f}){clip_note}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if extrapolated_features:
            st.warning(
                "Input outside observed training range — linear models extrapolate and tree models "
                "plateau. Outside range: " + "; ".join(extrapolated_features) + ".",
                icon="⚠️",
            )

        st.plotly_chart(
            make_score_gauge(active_raw, df_min, df_mean, df_max),
            width="stretch",
        )

        st.markdown("##### All Models for This Profile")
        card_cols = st.columns(len(model_names) + 1)
        for col, m_name in zip(card_cols[:-1], model_names):
            m_val = clip_score(raw_preds[m_name])
            active_cls = "mini-card mini-card-active" if m_name == selected_model else "mini-card"
            short_name = (
                m_name.replace(" Regression", "").replace("Random Forest", "R. Forest")
            )
            sub_note = "Active" if m_name == selected_model else (
                f"Raw {raw_preds[m_name]:.1f}" if abs(raw_preds[m_name] - m_val) > 0.05 else "Out of 100"
            )
            col.markdown(
                f"""
                <div class="{active_cls}">
                    <div class="mini-title">{short_name}</div>
                    <div class="mini-value">{m_val:.1f}</div>
                    <div class="mini-note">{sub_note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        card_cols[-1].markdown(
            f"""
            <div class="mini-card">
                <div class="mini-title">Ensemble</div>
                <div class="mini-value">{clip_score(ensemble_mean):.1f}</div>
                <div class="mini-note">Avg of 3</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("What-If Sensitivity Analysis")
    st.caption(
        "See how changing one feature affects predicted scores across all three models while "
        "holding your other slider values constant."
    )

    sweep_col = st.selectbox(
        "Feature to vary",
        options=FEATURE_COLS,
        format_func=lambda c: FEATURE_LABELS[c],
    )
    sweep_spec = next(s for s in FEATURE_SPECS if s.name == sweep_col)
    obs_min, obs_max = bundle["observed_ranges"][sweep_col]
    grid = np.linspace(sweep_spec.slider_min, sweep_spec.slider_max, 80)

    sweep_df = pd.DataFrame([input_values] * len(grid))
    sweep_df[sweep_col] = grid

    fig_sweep = go.Figure()
    fig_sweep.add_vrect(
        x0=obs_min,
        x1=obs_max,
        fillcolor="rgba(15, 118, 110, 0.07)",
        line_width=0,
        annotation_text="Observed range",
        annotation_position="top left",
        annotation_font_color="#0f766e",
        annotation_font_size=11,
    )
    for m_name, model in bundle["models"].items():
        preds_curve = np.clip(model.predict(sweep_df[FEATURE_COLS]), 0, 100)
        fig_sweep.add_trace(
            go.Scatter(
                x=grid,
                y=preds_curve,
                mode="lines",
                name=m_name,
                line={
                    "color": MODEL_COLORS[m_name],
                    "width": 3 if m_name == selected_model else 2,
                    "dash": "solid" if m_name == selected_model else "dot",
                },
            )
        )
    fig_sweep.add_vline(
        x=input_values[sweep_col],
        line_dash="dash",
        line_color="#475569",
        line_width=1.5,
        annotation_text=f"Current: {input_values[sweep_col]:g}",
        annotation_position="bottom right",
    )
    fig_sweep.update_layout(
        xaxis_title=f"{sweep_spec.label} ({sweep_spec.unit})",
        yaxis_title="Predicted Final Score (clipped 0–100)",
        yaxis_range=[0, 105],
        height=340,
        margin={"l": 20, "r": 20, "t": 25, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        hovermode="x unified",
    )
    fig_sweep.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
    fig_sweep.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
    st.plotly_chart(fig_sweep, width="stretch")


# =====================================================================
# TAB 2: MODEL COMPARISON
# =====================================================================
with tab_compare:
    metrics_df = bundle["metrics"]
    best_row = metrics_df.iloc[0]

    st.success(
        f"🏆 **{best_row['Model']}** achieves the best generalization with "
        f"**LOO-CV RMSE = {best_row['LOO-CV RMSE']:.2f} pts**, "
        f"**MAE = {best_row['LOO-CV MAE']:.2f} pts**, and "
        f"**R² = {best_row['LOO-CV R²']:.4f}**."
    )

    st.subheader("Cross-Validation Metrics Leaderboard")
    st.dataframe(
        metrics_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("Model"),
            "LOO-CV R²": st.column_config.NumberColumn("LOO-CV R²", format="%.4f"),
            "LOO-CV RMSE": st.column_config.NumberColumn("LOO-CV RMSE", format="%.3f pts"),
            "LOO-CV MAE": st.column_config.NumberColumn("LOO-CV MAE", format="%.3f pts"),
            f"{bundle['n_splits']}-Fold RMSE": st.column_config.NumberColumn(
                f"{bundle['n_splits']}-Fold RMSE", format="%.3f pts"
            ),
            f"{bundle['n_splits']}-Fold R²": st.column_config.NumberColumn(
                f"{bundle['n_splits']}-Fold R²", format="%.4f"
            ),
            "Train R²": st.column_config.NumberColumn("Train R²", format="%.4f"),
            "Overfit Gap (R²)": st.column_config.NumberColumn("Overfit Gap (R²)", format="%+.4f"),
        },
    )

    chart_left, chart_right = st.columns(2, gap="large")

    with chart_left:
        st.markdown("##### Error Comparison (Lower is Better)")
        err_long = metrics_df.melt(
            id_vars="Model",
            value_vars=["LOO-CV RMSE", "LOO-CV MAE", f"{bundle['n_splits']}-Fold RMSE"],
            var_name="Metric",
            value_name="Error (pts)",
        )
        fig_err = px.bar(
            err_long,
            x="Model",
            y="Error (pts)",
            color="Metric",
            barmode="group",
            text_auto=".2f",
            color_discrete_sequence=["#0f766e", "#14b8a6", "#0284c7"],
        )
        fig_err.update_layout(
            height=340,
            margin={"l": 16, "r": 16, "t": 24, "b": 16},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        fig_err.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
        st.plotly_chart(fig_err, width="stretch")

    with chart_right:
        st.markdown(f"##### Actual vs Out-of-Fold Predicted ({selected_model})")
        y_true = df[TARGET_COL].to_numpy()
        y_oof = bundle["oof_predictions"][selected_model]
        residuals = y_oof - y_true

        scatter_df = pd.DataFrame(
            {
                "Record #": np.arange(1, len(df) + 1),
                "Actual": y_true,
                "Predicted (LOO-CV)": y_oof,
                "Error": residuals,
            }
        )
        fig_act = go.Figure()
        lims = [min(y_true.min(), y_oof.min()) - 3, max(y_true.max(), y_oof.max()) + 3]
        fig_act.add_trace(
            go.Scatter(
                x=lims,
                y=lims,
                mode="lines",
                name="Ideal (y = x)",
                line={"dash": "dash", "color": "#94a3b8", "width": 1.5},
            )
        )
        fig_act.add_trace(
            go.Scatter(
                x=scatter_df["Actual"],
                y=scatter_df["Predicted (LOO-CV)"],
                mode="markers",
                name=selected_model,
                text=[f"Student #{i}" for i in scatter_df["Record #"]],
                customdata=scatter_df["Error"],
                hovertemplate=(
                    "<b>%{text}</b><br>Actual: %{x:.1f}<br>Predicted: %{y:.2f}"
                    "<br>Error: %{customdata:+.2f}<extra></extra>"
                ),
                marker={
                    "size": 10,
                    "color": MODEL_COLORS[selected_model],
                    "line": {"color": "#ffffff", "width": 1.5},
                },
            )
        )
        fig_act.update_layout(
            xaxis_title="Actual Final Score",
            yaxis_title="Predicted Score (LOO-CV)",
            height=340,
            margin={"l": 16, "r": 16, "t": 24, "b": 16},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            showlegend=False,
        )
        fig_act.update_xaxes(showgrid=True, gridcolor="#f1f5f9", range=lims)
        fig_act.update_yaxes(showgrid=True, gridcolor="#f1f5f9", range=lims)
        st.plotly_chart(fig_act, width="stretch")

    st.divider()
    feat_left, feat_right = st.columns(2, gap="large")

    with feat_left:
        st.markdown("##### Residuals Plot (LOO-CV Error)")
        fig_res = go.Figure()
        fig_res.add_hline(y=0, line_dash="dash", line_color="#64748b", line_width=1.5)
        fig_res.add_trace(
            go.Scatter(
                x=y_oof,
                y=residuals,
                mode="markers",
                text=[f"Student #{i}" for i in range(1, len(df) + 1)],
                hovertemplate=(
                    "<b>%{text}</b><br>Predicted: %{x:.2f}<br>Residual: %{y:+.2f}<extra></extra>"
                ),
                marker={
                    "size": 10,
                    "color": np.abs(residuals),
                    "colorscale": "Teal",
                    "line": {"color": "#ffffff", "width": 1},
                },
            )
        )
        fig_res.update_layout(
            xaxis_title="Predicted Final Score (LOO-CV)",
            yaxis_title="Residual (Predicted − Actual)",
            height=320,
            margin={"l": 16, "r": 16, "t": 20, "b": 16},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        fig_res.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
        fig_res.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
        st.plotly_chart(fig_res, width="stretch")

    with feat_right:
        st.markdown(f"##### Feature Influence ({selected_model})")
        fi = bundle["feature_importance"][selected_model].sort_values(key=abs)
        is_linear = "Forest" not in selected_model
        x_label = "Standardized Coefficient (pts per 1σ)" if is_linear else "Gini Importance Share"
        fig_fi = px.bar(
            x=fi.values,
            y=fi.index,
            orientation="h",
            text_auto=".2f" if is_linear else ".3f",
            color=fi.values,
            color_continuous_scale="Teal" if not is_linear else "RdBu",
            color_continuous_midpoint=0 if is_linear else None,
        )
        fig_fi.update_layout(
            xaxis_title=x_label,
            yaxis_title="",
            height=320,
            margin={"l": 16, "r": 16, "t": 20, "b": 16},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            coloraxis_showscale=False,
        )
        fig_fi.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
        st.plotly_chart(fig_fi, width="stretch")

    st.info(
        "**Why might a linear coefficient look negative or tiny?** All 5 input features in this "
        "dataset move together strongly (high multicollinearity). Ordinary Linear Regression "
        "can assign unstable or offsetting weights to correlated predictors, whereas **Ridge** "
        "shrinks and stabilizes coefficients across them.",
        icon="💡",
    )


# =====================================================================
# TAB 3: DATA EXPLORER
# =====================================================================
with tab_explore:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Records", f"{len(df)}")
    k2.metric("Min Final Score", f"{df_min:.2f}")
    k3.metric("Mean Final Score", f"{df_mean:.2f}")
    k4.metric("Max Final Score", f"{df_max:.2f}")

    st.markdown("")
    exp_left, exp_right = st.columns(2, gap="large")

    with exp_left:
        st.markdown("##### Correlation Heatmap")
        rename_map = {**FEATURE_LABELS, TARGET_COL: TARGET_LABEL}
        corr = df.rename(columns=rename_map).corr()
        corr_min = float(corr.min().min())
        fig_corr = px.imshow(
            corr,
            text_auto=".3f",
            aspect="auto",
            color_continuous_scale="Teal",
            zmin=max(-1.0, min(0.85, round(corr_min - 0.05, 2))),
            zmax=1.0,
        )
        fig_corr.update_layout(
            height=380,
            margin={"l": 16, "r": 16, "t": 20, "b": 16},
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_corr, width="stretch")

    with exp_right:
        st.markdown("##### Feature vs Final Score")
        x_col = st.selectbox(
            "Select X-axis feature",
            options=FEATURE_COLS,
            format_func=lambda c: FEATURE_LABELS[c],
            key="explorer_x",
        )
        x_vals = df[x_col].to_numpy(dtype=float)
        y_vals = df[TARGET_COL].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 50)
        r_val = float(np.corrcoef(x_vals, y_vals)[0, 1])

        fig_sc = go.Figure()
        fig_sc.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="markers",
                name="Students",
                text=[f"Student #{i}" for i in range(1, len(df) + 1)],
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    + f"{FEATURE_LABELS[x_col]}: "
                    + "%{x:g}<br>Final Score: %{y:.1f}<extra></extra>"
                ),
                marker={"size": 10, "color": PRIMARY_TEAL, "line": {"color": "#fff", "width": 1.2}},
            )
        )
        fig_sc.add_trace(
            go.Scatter(
                x=x_line,
                y=slope * x_line + intercept,
                mode="lines",
                name=f"OLS trend (r = {r_val:.3f})",
                line={"color": "#0f172a", "dash": "dash", "width": 2},
            )
        )
        fig_sc.update_layout(
            xaxis_title=FEATURE_LABELS[x_col],
            yaxis_title=TARGET_LABEL,
            height=315,
            margin={"l": 16, "r": 16, "t": 12, "b": 16},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        fig_sc.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
        fig_sc.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
        st.plotly_chart(fig_sc, width="stretch")

    st.divider()
    st.markdown("##### Descriptive Statistics")
    rename_map = {**FEATURE_LABELS, TARGET_COL: TARGET_LABEL}
    summary = df.rename(columns=rename_map).agg(["count", "min", "mean", "std", "max"]).T
    summary["count"] = summary["count"].astype(int)
    st.dataframe(
        summary,
        width="stretch",
        column_config={
            "count": st.column_config.NumberColumn("Count", format="%d"),
            "min": st.column_config.NumberColumn("Min", format="%.2f"),
            "mean": st.column_config.NumberColumn("Mean", format="%.2f"),
            "std": st.column_config.NumberColumn("Std Dev", format="%.2f"),
            "max": st.column_config.NumberColumn("Max", format="%.2f"),
        },
    )

    st.markdown("##### Complete Dataset Records")
    display_df = df.rename(columns=rename_map).copy()
    display_df.index = pd.RangeIndex(1, len(display_df) + 1, name="#")
    st.dataframe(
        display_df,
        width="stretch",
        height=420,
        column_config={
            TARGET_LABEL: st.column_config.ProgressColumn(
                TARGET_LABEL,
                format="%.1f",
                min_value=0.0,
                max_value=100.0,
                width="small",
            ),
        },
    )

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Dataset as CSV",
        data=csv_bytes,
        file_name="student_performance.csv",
        mime="text/csv",
    )
