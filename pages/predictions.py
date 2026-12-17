"""AI Predictions pages for Milk Production Forecasting and Maize Market Price Forecasting."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.data_processing import load_farmers, load_maize_prices, load_milk_records
from modules.farmer_management import get_farmer_display_map
from modules.maize_prediction import (
    forecast_maize_prices,
    get_maize_evaluation_summary,
    load_maize_models,
    train_maize_models,
)
from modules.milk_management import get_farmer_milk_history
from modules.milk_prediction import (
    forecast_farmer_milk,
    load_milk_model,
    train_milk_model,
)
from modules.ui_theme import (
    ACCENT_LEAF,
    MARKET_COLORS,
    SECONDARY_GREEN,
    render_page_header,
    render_sample_data_notice,
    style_plotly_chart,
)


def render_milk_predictions() -> None:
    """Render Section 6: Milk Production AI Predictions."""
    render_page_header(
        "Milk Production AI Predictions (7-Day Forecast)",
        "Predict daily milk yields for individual registered farmers using Scikit-learn Linear Regression trained on historical lag features.",
    )
    render_sample_data_notice("milk production")

    farmers_df = load_farmers()
    milk_df = load_milk_records()

    # Model training & evaluation status panel
    model_artifact, load_err = load_milk_model()

    ctrl_col, metrics_col = st.columns([1, 2])
    with ctrl_col:
        st.subheader("Model Controls")
        if st.button("Train / Retrain Milk AI Model", type="primary", width="stretch"):
            try:
                model_artifact = train_milk_model()
                load_err = None
                st.success("Milk AI model trained and saved to models/milk_model.pkl!")
                st.rerun()
            except ValueError as err:
                st.error(str(err))

        st.caption(
            "Model uses `Previous_Day` and `Two_Days_Before` milk production per farmer "
            "with a chronological train/test split to prevent data leakage."
        )

    with metrics_col:
        st.subheader("Model Evaluation Metrics")
        if model_artifact and model_artifact.get("metrics"):
            m = model_artifact["metrics"]
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Algorithm", model_artifact.get("algorithm", "LinearRegression"))
            e2.metric("Test MAE", f"{m['mae']:.2f} L")
            e3.metric("Test RMSE", f"{m['rmse']:.2f} L")
            e4.metric("R² Score", f"{m['r2']:.4f}" if m.get("r2") is not None else "N/A")
            st.caption(
                f"Chronological evaluation split: {m['n_train']} training / {m['n_test']} test samples "
                f"from {m['n_daily_records']} daily records. Last trained: {model_artifact.get('trained_at', 'N/A')}."
            )
        elif load_err:
            st.warning(load_err)
        else:
            st.info("Model loaded, but evaluation metadata is unavailable. Click 'Train / Retrain' to update.")

    st.divider()

    if not model_artifact:
        st.warning("Train the milk prediction model first once at least 5 daily milk records exist.")
        return

    if farmers_df.empty or milk_df.empty:
        st.warning("Register at least one farmer and record daily milk production before forecasting.")
        return

    label_map = get_farmer_display_map(farmers_df)
    selected_farmer = st.selectbox(
        "Select Registered Farmer for 7-Day Forecast",
        list(label_map.keys()),
        format_func=lambda fid: label_map.get(fid, fid),
        key="milk_forecast_farmer",
    )

    farmer_history = get_farmer_milk_history(selected_farmer, milk_df)
    forecast_df, forecast_err = forecast_farmer_milk(selected_farmer, milk_df, model_artifact)

    if forecast_err:
        st.warning(forecast_err)
        if not farmer_history.empty:
            st.markdown("**Available Historical Records for Selected Farmer:**")
            st.dataframe(farmer_history, width="stretch", hide_index=True)
        return

    assert forecast_df is not None

    # Summary KPIs for the 7-day forecast
    total_7d = float(forecast_df["Predicted Milk (Litres)"].sum())
    avg_7d = float(forecast_df["Predicted Milk (Litres)"].mean())
    last_actual = float(farmer_history["Litres"].iloc[-1])

    p1, p2, p3 = st.columns(3)
    p1.metric("Latest Recorded Yield", f"{last_actual:,.2f} L")
    p2.metric("Predicted 7-Day Average", f"{avg_7d:,.2f} L/day")
    p3.metric("Predicted 7-Day Total", f"{total_7d:,.2f} L")

    # Combined Historical + Predicted interactive chart
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(farmer_history["Date"]),
            y=farmer_history["Litres"],
            mode="lines+markers",
            name="Historical Production (Litres)",
            line=dict(color=SECONDARY_GREEN, width=3),
            marker=dict(size=7),
        )
    )
    # Connect last historical point smoothly to first forecast point
    bridge_dates = pd.concat(
        [pd.Series([pd.to_datetime(farmer_history["Date"].iloc[-1])]), pd.to_datetime(forecast_df["Date"])],
        ignore_index=True,
    )
    bridge_vals = pd.concat(
        [pd.Series([last_actual]), forecast_df["Predicted Milk (Litres)"]],
        ignore_index=True,
    )
    fig.add_trace(
        go.Scatter(
            x=bridge_dates,
            y=bridge_vals,
            mode="lines+markers",
            name="7-Day AI Forecast (Litres)",
            line=dict(color="#D97706", width=3, dash="dash"),
            marker=dict(size=8, symbol="diamond"),
        )
    )
    fig.update_layout(title=f"Historical & 7-Day Predicted Milk Production — {label_map.get(selected_farmer)}")
    st.plotly_chart(style_plotly_chart(fig, "Milk (Litres)"), width="stretch")

    st.subheader("7-Day Milk Forecast Table")
    st.dataframe(
        forecast_df[["Day", "Date", "Predicted Milk (Litres)"]],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Limitation note: Linear Regression with 2-day lag features captures short-term autoregressive "
        "momentum only and does not incorporate feed changes, lactation stage, or weather."
    )


def render_maize_predictions() -> None:
    """Render Section 7: Maize Market Price AI Predictions."""
    render_page_header(
        "Maize Market Price AI Predictions (Eldoret, Kitale & Nakuru)",
        "Separate Scikit-learn Linear Regression models per market trained chronologically to forecast 7-day maize prices.",
    )
    render_sample_data_notice("maize market price")

    maize_df = load_maize_prices()
    models, load_err = load_maize_models()

    ctrl_col, eval_col = st.columns([1, 2.2])
    with ctrl_col:
        st.subheader("Model Controls")
        if st.button("Train / Retrain Maize AI Models", type="primary", width="stretch"):
            try:
                models, skipped = train_maize_models()
                load_err = None
                st.success(f"Trained {len(models)} maize market model(s) and saved to models/maize_models.pkl!")
                if skipped:
                    for mkt, reason in skipped.items():
                        st.warning(f"Skipped {mkt}: {reason}")
                st.rerun()
            except ValueError as err:
                st.error(str(err))

        st.caption(
            "Each market uses its own chronological train/test split (earlier records for training, "
            "latest records for testing) to avoid time-series data leakage."
        )

    with eval_col:
        st.subheader("Per-Market Model Evaluation")
        if models:
            eval_df = get_maize_evaluation_summary(models)
            st.dataframe(eval_df, width="stretch", hide_index=True)
        elif load_err:
            st.warning(load_err)

    st.divider()

    if not models or maize_df.empty:
        st.warning("Ensure maize price data is loaded (at least 5 records per market) and models are trained.")
        return

    forecast_df = forecast_maize_prices(maize_df, models)
    if forecast_df.empty:
        st.warning("No maize price forecasts could be generated.")
        return

    # Highest predicted selling price (Day +7 and 7-day average)
    day7 = (
        forecast_df.sort_values("Date")
        .groupby("Market", as_index=False)
        .tail(1)
        .sort_values("Predicted Price (KSh)", ascending=False)
        .reset_index(drop=True)
    )
    avg_pred = (
        forecast_df.groupby("Market", as_index=False)["Predicted Price (KSh)"]
        .mean()
        .rename(columns={"Predicted Price (KSh)": "7-Day Avg Predicted (KSh)"})
        .sort_values("7-Day Avg Predicted (KSh)", ascending=False)
    )
    top_market = day7.iloc[0]

    st.success(
        f"**Highest Predicted Selling Price (Day +7):** {top_market['Market']} — "
        f"KSh {top_market['Predicted Price (KSh)']:,.2f} on {top_market['Date']}."
    )
    st.info(
        "Note: This identifies the highest predicted gross selling price, not necessarily the most "
        "profitable market after transport, handling, and market fees."
    )

    # Combined Historical + 7-Day Predicted Chart
    hist_df = maize_df.copy()
    hist_df["Date"] = pd.to_datetime(hist_df["Date"])
    hist_df["Series"] = "Historical"
    hist_df = hist_df.rename(columns={"Price": "Price (KSh)"})

    pred_plot = forecast_df.copy()
    pred_plot["Date"] = pd.to_datetime(pred_plot["Date"])
    pred_plot["Series"] = "7-Day Forecast"
    pred_plot = pred_plot.rename(columns={"Predicted Price (KSh)": "Price (KSh)"})

    fig = go.Figure()
    for market in avg_pred["Market"].tolist():
        color = MARKET_COLORS.get(market, ACCENT_LEAF)
        m_hist = hist_df[hist_df["Market"] == market].sort_values("Date")
        m_pred = pred_plot[pred_plot["Market"] == market].sort_values("Date")

        if not m_hist.empty:
            fig.add_trace(
                go.Scatter(
                    x=m_hist["Date"],
                    y=m_hist["Price (KSh)"],
                    mode="lines+markers",
                    name=f"{market} (Historical)",
                    line=dict(color=color, width=2.5),
                )
            )
        if not m_pred.empty:
            if not m_hist.empty:
                x_vals = pd.concat([pd.Series([m_hist["Date"].iloc[-1]]), m_pred["Date"]], ignore_index=True)
                y_vals = pd.concat([pd.Series([m_hist["Price (KSh)"].iloc[-1]]), m_pred["Price (KSh)"]], ignore_index=True)
            else:
                x_vals = m_pred["Date"]
                y_vals = m_pred["Price (KSh)"]

            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="lines+markers",
                    name=f"{market} (Forecast)",
                    line=dict(color=color, width=2.5, dash="dash"),
                    marker=dict(symbol="diamond", size=7),
                )
            )

    fig.update_layout(title="Historical & Next 7 Days Maize Price Forecast by Market")
    st.plotly_chart(style_plotly_chart(fig, "Price (KSh)"), width="stretch")

    c_left, c_right = st.columns([1.3, 1])
    with c_left:
        st.subheader("7-Day Predicted Prices Table")
        st.dataframe(
            forecast_df[["Market", "Date", "Predicted Price (KSh)"]],
            width="stretch",
            hide_index=True,
        )
    with c_right:
        st.subheader("Predicted Market Comparison (Day +7)")
        fig_bar = px.bar(
            day7,
            x="Market",
            y="Predicted Price (KSh)",
            color="Market",
            text_auto=",.2f",
            title="Day +7 Predicted Selling Price (KSh)",
            color_discrete_map=MARKET_COLORS,
        )
        st.plotly_chart(style_plotly_chart(fig_bar, "Predicted Price (KSh)"), width="stretch")

    st.caption(
        "Limitation note: The maize prediction model extrapolates linear time trends from historical "
        "sample data and does not model harvest seasonality, rainfall shocks, or import policy changes."
    )


def render() -> None:
    """Combined predictions view when invoked directly."""
    tab_milk, tab_maize = st.tabs(["Milk AI Predictions", "Maize AI Predictions"])
    with tab_milk:
        render_milk_predictions()
    with tab_maize:
        render_maize_predictions()
