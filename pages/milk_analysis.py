"""Milk Production Analysis page: farmer trends, totals, averages, and charts."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from modules.data_processing import load_farmers, load_milk_records
from modules.farmer_management import get_farmer_display_map
from modules.milk_management import (
    get_daily_milk_totals,
    get_farmer_milk_history,
    get_farmer_production_summary,
    get_milk_kpis,
)
from modules.ui_theme import (
    ACCENT_LEAF,
    SECONDARY_GREEN,
    render_page_header,
    render_sample_data_notice,
    style_plotly_chart,
)


def render() -> None:
    """Render the Milk Production Analysis page."""
    render_page_header(
        "Milk Production Analysis",
        "Inspect individual and aggregate dairy performance, daily production curves, and farmer benchmarks.",
    )
    render_sample_data_notice("milk production")

    farmers_df = load_farmers()
    milk_df = load_milk_records()

    if milk_df.empty:
        st.info("No milk production data available yet. Record milk production to unlock charts and analysis.")
        return

    kpis = get_milk_kpis(milk_df)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Milk Recorded", f"{kpis['total_litres']:,.2f} L")
    k2.metric("Average / Entry", f"{kpis['average_per_record']:,.2f} L")
    k3.metric("Average Daily Total", f"{kpis['average_daily_total']:,.2f} L")
    k4.metric("Total Records", f"{kpis['record_count']}")

    st.divider()

    # Interactive scope selector: All Farmers vs Individual Farmer
    label_map = get_farmer_display_map(farmers_df)
    scope_options = ["All Farmers (Aggregate)"] + list(label_map.keys())
    selected_scope = st.selectbox(
        "Analysis Scope",
        scope_options,
        format_func=lambda x: x if x == "All Farmers (Aggregate)" else label_map.get(x, x),
    )

    if selected_scope == "All Farmers (Aggregate)":
        daily_df = get_daily_milk_totals(milk_df)
        fig_line = px.line(
            daily_df,
            x="Date",
            y="Litres",
            markers=True,
            title="Aggregate Daily Milk Production Trend (All Farmers)",
            color_discrete_sequence=[SECONDARY_GREEN],
        )
        st.plotly_chart(style_plotly_chart(fig_line, "Litres"), width="stretch")
    else:
        farmer_hist = get_farmer_milk_history(selected_scope, milk_df)
        if farmer_hist.empty:
            st.warning(f"No milk records recorded yet for {label_map.get(selected_scope, selected_scope)}.")
        else:
            f_total = farmer_hist["Litres"].sum()
            f_avg = farmer_hist["Litres"].mean()
            f_max = farmer_hist["Litres"].max()
            s1, s2, s3 = st.columns(3)
            s1.metric("Farmer Total Milk", f"{f_total:,.2f} L")
            s2.metric("Farmer Daily Average", f"{f_avg:,.2f} L")
            s3.metric("Best Single Day", f"{f_max:,.2f} L")

            fig_ind = px.line(
                farmer_hist,
                x="Date",
                y="Litres",
                markers=True,
                title=f"Daily Milk Production Trend — {label_map.get(selected_scope, selected_scope)}",
                color_discrete_sequence=[ACCENT_LEAF],
            )
            st.plotly_chart(style_plotly_chart(fig_ind, "Litres"), width="stretch")

    st.divider()
    st.subheader("Per-Farmer Production Comparison")
    summary_df = get_farmer_production_summary(milk_df, farmers_df)
    if not summary_df.empty:
        c_chart, c_table = st.columns([1.05, 1.25])
        with c_chart:
            fig_bar = px.bar(
                summary_df,
                x="Name",
                y="Total Litres",
                color="Location",
                title="Total Milk Production by Farmer (Litres)",
                text_auto=".1f",
            )
            st.plotly_chart(style_plotly_chart(fig_bar, "Total Litres"), width="stretch")
        with c_table:
            st.dataframe(summary_df, width="stretch", hide_index=True)
