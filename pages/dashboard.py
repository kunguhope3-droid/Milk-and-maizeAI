"""Dashboard / Home overview page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.config import SUPPORTED_MARKETS
from modules.data_processing import load_farmers, load_maize_prices, load_milk_records
from modules.maize_management import get_highest_selling_market, get_latest_market_prices
from modules.maize_prediction import forecast_maize_prices, load_maize_models
from modules.milk_management import (
    get_daily_milk_totals,
    get_enriched_milk_records,
    get_milk_kpis,
)
from modules.milk_prediction import forecast_farmer_milk, load_milk_model
from modules.ui_theme import (
    MARKET_COLORS,
    SECONDARY_GREEN,
    render_page_header,
    render_sample_data_notice,
    style_plotly_chart,
)


def render() -> None:
    """Render the main Dashboard / Home overview."""
    render_page_header(
        "Milk and MaizeAI — Agricultural Intelligence Dashboard",
        "AI-powered daily milk production tracking and Kenyan maize market price forecasting for small-scale farmers and agricultural agents.",
    )
    render_sample_data_notice("milk production and maize market")

    farmers_df = load_farmers()
    milk_df = load_milk_records()
    maize_df = load_maize_prices()
    milk_kpis = get_milk_kpis(milk_df)

    # Top KPI row: Farmers and Milk statistics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registered Farmers", f"{len(farmers_df)}")
    c2.metric("Total Milk Recorded", f"{milk_kpis['total_litres']:,.1f} L")
    c3.metric("Avg Milk / Record", f"{milk_kpis['average_per_record']:,.2f} L")
    c4.metric("Milk Production Records", f"{milk_kpis['record_count']}")

    # Second KPI row: Latest Maize Market Prices + Highest Selling Market
    latest_maize = get_latest_market_prices(maize_df)
    highest_market = get_highest_selling_market(maize_df)

    st.subheader("Latest Maize Market Snapshot (KSh)")
    m1, m2, m3, m4 = st.columns(4)
    market_cols = [m1, m2, m3]
    for col, market in zip(market_cols, SUPPORTED_MARKETS):
        row = latest_maize[latest_maize["Market"] == market]
        if not row.empty:
            price = float(row["Price"].iloc[0])
            dt = str(row["Date"].iloc[0])
            col.metric(f"{market} Maize Price", f"KSh {price:,.0f}", f"Latest: {dt}")
        else:
            col.metric(f"{market} Maize Price", "No data", "Record price")

    if highest_market:
        m4.metric(
            "Highest Recorded Price",
            f"{highest_market['Market']}",
            f"KSh {highest_market['Price']:,.0f} ({highest_market['Date']})",
        )
    else:
        m4.metric("Highest Recorded Price", "No data", "Add maize prices")

    st.caption(
        "Note: The highest recorded selling price does not automatically mean the most profitable market after transport and selling costs."
    )

    st.divider()

    # Interactive visual overview side-by-side
    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.subheader("Daily Milk Production Trend")
        daily_milk = get_daily_milk_totals(milk_df)
        if not daily_milk.empty:
            fig_milk = px.line(
                daily_milk,
                x="Date",
                y="Litres",
                markers=True,
                title="Total Daily Milk Recorded (Litres)",
                color_discrete_sequence=[SECONDARY_GREEN],
            )
            st.plotly_chart(style_plotly_chart(fig_milk, "Litres"), width="stretch")
        else:
            st.info("No milk records available yet. Use 'Milk Production Records' to add entries.")

    with chart_right:
        st.subheader("Maize Price Trends Across Markets")
        if not maize_df.empty:
            maize_plot = maize_df.copy()
            maize_plot["Date"] = pd.to_datetime(maize_plot["Date"])
            fig_maize = px.line(
                maize_plot,
                x="Date",
                y="Price",
                color="Market",
                markers=True,
                title="Historical Maize Prices (KSh)",
                color_discrete_map=MARKET_COLORS,
            )
            st.plotly_chart(style_plotly_chart(fig_maize, "Price (KSh)"), width="stretch")
        else:
            st.info("No maize price records found yet. Use 'Maize Market Prices' to add prices.")

    # Latest available AI prediction results summary
    st.divider()
    st.subheader("Latest Available AI Prediction Summary (7-Day Horizon)")
    pred_col1, pred_col2 = st.columns(2)

    with pred_col1:
        st.markdown("**Milk Production AI Forecast**")
        milk_artifact, milk_err = load_milk_model()
        if milk_artifact and not farmers_df.empty and not milk_df.empty:
            # Pick farmer with most records so the dashboard summary shows an actionable sample
            counts = milk_df["Farmer ID"].value_counts()
            top_fid = str(counts.index[0])
            farmer_name = farmers_df.loc[farmers_df["Farmer ID"] == top_fid, "Name"]
            display_name = str(farmer_name.iloc[0]) if not farmer_name.empty else top_fid

            forecast_df, f_err = forecast_farmer_milk(top_fid, milk_df, milk_artifact)
            if forecast_df is not None:
                avg_pred = forecast_df["Predicted Milk (Litres)"].mean()
                total_pred = forecast_df["Predicted Milk (Litres)"].sum()
                mae_val = (milk_artifact.get("metrics") or {}).get("mae")
                mae_txt = f" | Model MAE: {mae_val:.2f} L" if mae_val is not None else ""
                st.success(
                    f"**{display_name} ({top_fid})**: 7-day projected total **{total_pred:,.1f} L** "
                    f"(avg **{avg_pred:,.2f} L/day**){mae_txt}."
                )
                st.dataframe(
                    forecast_df[["Day", "Date", "Predicted Milk (Litres)"]],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info(f_err or "Insufficient farmer records for preview forecast.")
        else:
            st.info(milk_err or "Register farmers, record milk, and train the milk model to see predictions.")

    with pred_col2:
        st.markdown("**Maize Market Price AI Forecast**")
        maize_models, maize_err = load_maize_models()
        if maize_models and not maize_df.empty:
            maize_pred = forecast_maize_prices(maize_df, maize_models)
            if not maize_pred.empty:
                day7 = (
                    maize_pred.sort_values("Date")
                    .groupby("Market", as_index=False)
                    .tail(1)
                    .sort_values("Predicted Price (KSh)", ascending=False)
                )
                top_pred = day7.iloc[0]
                st.success(
                    f"Highest Day-7 predicted selling price: **{top_pred['Market']}** at "
                    f"**KSh {top_pred['Predicted Price (KSh)']:,.2f}** ({top_pred['Date']})."
                )
                st.dataframe(
                    day7[["Market", "Date", "Predicted Price (KSh)"]],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No maize forecasts generated.")
        else:
            st.info(maize_err or "Train the maize models to preview 7-day market forecasts.")

    # Recent records table preview
    st.divider()
    st.subheader("Recent Milk Production Records")
    enriched = get_enriched_milk_records(milk_df, farmers_df)
    if not enriched.empty:
        st.dataframe(enriched.head(8), width="stretch", hide_index=True)
    else:
        st.info("No milk production records available yet.")
