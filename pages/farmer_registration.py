"""Farmer Registration page: register, validate, search, and browse farmers."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from modules.data_processing import load_farmers, load_milk_records
from modules.farmer_management import register_farmer, search_farmers
from modules.ui_theme import SECONDARY_GREEN, render_page_header, style_plotly_chart


def render() -> None:
    """Render the Farmer Registration and Directory page."""
    render_page_header(
        "Farmer Registration & Directory",
        "Register small-scale dairy and maize farmers with validated inputs and automatically generated unique Farmer IDs.",
    )

    col_form, col_stats = st.columns([1.15, 1])

    with col_form:
        st.subheader("Register a New Farmer")
        with st.form("farmer_registration_form", clear_on_submit=True):
            name = st.text_input("Farmer's Full Name", placeholder="e.g. Grace Chebet")
            location = st.text_input("Farmer's Location / Sub-County", placeholder="e.g. Eldoret")
            submitted = st.form_submit_button("Register Farmer", type="primary", width="stretch")

            if submitted:
                success, message, _ = register_farmer(name, location)
                if success:
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)

    farmers_df = load_farmers()
    milk_df = load_milk_records()

    with col_stats:
        st.subheader("Registration Summary")
        m1, m2 = st.columns(2)
        m1.metric("Total Registered Farmers", len(farmers_df))
        unique_locs = int(farmers_df["Location"].nunique()) if not farmers_df.empty else 0
        m2.metric("Locations Represented", unique_locs)

        if not farmers_df.empty:
            loc_counts = (
                farmers_df["Location"]
                .value_counts()
                .reset_index()
            )
            loc_counts.columns = ["Location", "Farmers"]
            fig = px.bar(
                loc_counts,
                x="Location",
                y="Farmers",
                title="Registered Farmers by Location",
                color_discrete_sequence=[SECONDARY_GREEN],
            )
            st.plotly_chart(style_plotly_chart(fig, "Farmers"), width="stretch")
        else:
            st.info("No farmers registered yet.")

    st.divider()
    st.subheader("Registered Farmers Directory")

    search_col, loc_col = st.columns([2, 1])
    with search_col:
        query = st.text_input(
            "Search Farmers",
            placeholder="Search by Farmer ID (e.g. F004), Name, or Location...",
        )
    with loc_col:
        locations = ["All Locations"] + (
            sorted(farmers_df["Location"].unique().tolist()) if not farmers_df.empty else []
        )
        selected_loc = st.selectbox("Filter by Location", locations)

    filtered = search_farmers(query, farmers_df)
    if selected_loc != "All Locations" and not filtered.empty:
        filtered = filtered[filtered["Location"] == selected_loc].reset_index(drop=True)

    if not filtered.empty:
        # Enrich directory with each farmer's milk record count for clarity
        if not milk_df.empty:
            counts = milk_df.groupby("Farmer ID")["Litres"].agg(
                Milk_Records="count", Total_Litres="sum"
            ).reset_index()
            display_df = filtered.merge(counts, on="Farmer ID", how="left")
            display_df["Milk_Records"] = display_df["Milk_Records"].fillna(0).astype(int)
            display_df["Total_Litres"] = display_df["Total_Litres"].fillna(0.0).round(2)
            display_df = display_df.rename(
                columns={"Milk_Records": "Milk Records", "Total_Litres": "Total Milk (L)"}
            )
        else:
            display_df = filtered.copy()
            display_df["Milk Records"] = 0
            display_df["Total Milk (L)"] = 0.0

        st.dataframe(display_df, width="stretch", hide_index=True)
        st.caption(f"Showing {len(display_df)} of {len(farmers_df)} registered farmers.")
    else:
        st.info("No matching farmers found.")
