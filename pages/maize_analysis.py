"""Maize Market Prices page: record prices, compare Eldoret/Kitale/Nakuru, and estimate net returns."""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.config import SUPPORTED_MARKETS
from modules.data_processing import load_maize_prices
from modules.maize_management import (
    calculate_net_market_returns,
    get_available_markets,
    get_comparative_market_analysis,
    get_highest_selling_market,
    get_latest_market_prices,
    record_maize_price,
)
from modules.ui_theme import (
    MARKET_COLORS,
    render_page_header,
    render_sample_data_notice,
    style_plotly_chart,
)


def render() -> None:
    """Render the Maize Market Price Management and Comparison page."""
    render_page_header(
        "Maize Market Prices — Eldoret, Kitale & Nakuru",
        "Record market prices in Kenyan Shillings (KSh), track historical price movements, and compare selling markets.",
    )
    render_sample_data_notice("maize market price")

    maize_df = load_maize_prices()
    latest_df = get_latest_market_prices(maize_df)
    highest_market = get_highest_selling_market(maize_df)

    # Top Market Metric Cards
    cols = st.columns(4)
    for idx, market in enumerate(SUPPORTED_MARKETS):
        m_row = latest_df[latest_df["Market"] == market]
        if not m_row.empty:
            cols[idx].metric(
                f"{market} (Latest)",
                f"KSh {float(m_row['Price'].iloc[0]):,.0f}",
                f"Date: {m_row['Date'].iloc[0]}",
            )
        else:
            cols[idx].metric(f"{market} (Latest)", "No data", "Record price")

    if highest_market:
        cols[3].metric(
            "Highest Selling Price",
            highest_market["Market"],
            f"KSh {highest_market['Price']:,.0f} ({highest_market['Date']})",
        )
    else:
        cols[3].metric("Highest Selling Price", "No data", "Add prices below")

    st.warning(
        "**Important Market Distinction:** The market with the **highest recorded selling price** "
        "is not necessarily the **most profitable market** for a farmer, because transport, loading, "
        "cess, and handling costs differ depending on distance from the farm."
    )

    st.divider()

    # Record new price + Latest bar comparison
    left_col, right_col = st.columns([1, 1.4])
    with left_col:
        st.subheader("Record Maize Market Price")
        with st.form("maize_price_form"):
            market_choice = st.selectbox("Market", SUPPORTED_MARKETS)
            price_date = st.date_input("Price Date", value=date.today())
            price = st.number_input(
                "Selling Price (KSh)",
                min_value=100.0,
                max_value=50000.0,
                value=3500.0,
                step=50.0,
                help="Enter the maize market price in Kenyan Shillings (KSh).",
            )
            submitted = st.form_submit_button("Save Maize Price", type="primary", width="stretch")
            if submitted:
                ok, msg, _ = record_maize_price(market_choice, price_date, price)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with right_col:
        st.subheader("Latest Price Comparison by Market")
        if not latest_df.empty:
            fig_bar = px.bar(
                latest_df,
                x="Market",
                y="Price",
                color="Market",
                text_auto=",.0f",
                title="Latest Recorded Maize Price (KSh)",
                color_discrete_map=MARKET_COLORS,
            )
            st.plotly_chart(style_plotly_chart(fig_bar, "Price (KSh)"), width="stretch")
        else:
            st.info("No maize prices recorded yet.")

    if maize_df.empty:
        return

    st.divider()
    st.subheader("Historical Maize Price Trends")
    available_markets = get_available_markets(maize_df)
    selected_markets = st.multiselect(
        "Filter Markets to Display",
        options=available_markets,
        default=available_markets,
    )
    filtered_maize = maize_df[maize_df["Market"].isin(selected_markets)].copy()
    if not filtered_maize.empty:
        filtered_maize["Date"] = pd.to_datetime(filtered_maize["Date"])
        fig_line = px.line(
            filtered_maize,
            x="Date",
            y="Price",
            color="Market",
            markers=True,
            title="Maize Price Trends Over Time (KSh)",
            color_discrete_map=MARKET_COLORS,
        )
        st.plotly_chart(style_plotly_chart(fig_line, "Price (KSh)"), width="stretch")

    st.subheader("Comparative Market Analysis Table")
    comp_df = get_comparative_market_analysis(maize_df)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    # Interactive Net Return Calculator (clarifies gross price vs net profit)
    st.divider()
    st.subheader("Net Return Estimator (Selling Price vs. Transport & Selling Costs)")
    st.caption(
        "Enter your estimated transport and market fees (KSh per unit) for each market to compare "
        "estimated net return rather than gross selling price alone."
    )
    cost_cols = st.columns(len(SUPPORTED_MARKETS))
    transport_costs: dict[str, float] = {}
    for col, mkt in zip(cost_cols, SUPPORTED_MARKETS):
        with col:
            transport_costs[mkt] = st.number_input(
                f"{mkt} Cost (KSh)",
                min_value=0.0,
                max_value=10000.0,
                value=0.0,
                step=50.0,
                key=f"transport_cost_{mkt}",
            )

    net_df = calculate_net_market_returns(latest_df, transport_costs)
    if not net_df.empty:
        top_net = net_df.iloc[0]
        st.info(
            f"Based on your entered transport/selling costs, **{top_net['Market']}** yields the "
            f"highest estimated net return at **KSh {top_net['Estimated Net Return (KSh)']:,.2f}** per unit."
        )
        st.dataframe(net_df, width="stretch", hide_index=True)
