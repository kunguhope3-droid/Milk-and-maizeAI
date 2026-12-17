"""Milk Production Records page: record daily milk yields and inspect history."""

from __future__ import annotations

from datetime import date

import streamlit as st

from modules.data_processing import load_farmers, load_milk_records
from modules.farmer_management import get_farmer_display_map
from modules.milk_management import (
    get_enriched_milk_records,
    get_milk_kpis,
    record_milk_production,
)
from modules.ui_theme import render_page_header


def render() -> None:
    """Render the Milk Production Recording and History page."""
    render_page_header(
        "Milk Production Records",
        "Record daily milk production in litres for registered farmers and search historical milking logs.",
    )

    farmers_df = load_farmers()
    milk_df = load_milk_records()
    kpis = get_milk_kpis(milk_df)

    k1, k2, k3 = st.columns(3)
    k1.metric("Total Milk Recorded", f"{kpis['total_litres']:,.2f} L")
    k2.metric("Average per Entry", f"{kpis['average_per_record']:,.2f} L")
    k3.metric("Total Milk Entries", f"{kpis['record_count']}")

    st.divider()

    form_col, recent_col = st.columns([1, 1.4])

    with form_col:
        st.subheader("Record Daily Milk Production")
        if farmers_df.empty:
            st.warning("No registered farmers found. Please register a farmer before recording milk.")
        else:
            label_map = get_farmer_display_map(farmers_df)
            farmer_ids = list(label_map.keys())
            with st.form("milk_record_form"):
                selected_id = st.selectbox(
                    "Select Registered Farmer",
                    farmer_ids,
                    format_func=lambda fid: label_map.get(fid, fid),
                )
                record_date = st.date_input("Recording Date", value=date.today())
                litres = st.number_input(
                    "Milk Produced (Litres)",
                    min_value=0.1,
                    max_value=5000.0,
                    value=10.0,
                    step=0.5,
                    help="Enter a positive production volume in litres.",
                )
                save_clicked = st.form_submit_button(
                    "Save Milk Record", type="primary", width="stretch"
                )

                if save_clicked:
                    success, message, _ = record_milk_production(
                        selected_id, record_date, litres
                    )
                    if success:
                        st.success(message)
                        st.rerun()
                    else:
                        st.error(message)

    with recent_col:
        st.subheader("Historical Milk Production Log")
        enriched = get_enriched_milk_records(milk_df, farmers_df)
        if enriched.empty:
            st.info("No milk production records saved yet.")
        else:
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                filter_options = ["All Farmers"] + (
                    [f"{fid} - {farmers_df.loc[farmers_df['Farmer ID'] == fid, 'Name'].iloc[0]}"
                     for fid in farmers_df["Farmer ID"]]
                    if not farmers_df.empty
                    else []
                )
                selected_filter = st.selectbox("Filter by Farmer", filter_options)
            with f_col2:
                search_text = st.text_input("Search Records", placeholder="Name, location, or date...")

            view_df = enriched.copy()
            if selected_filter != "All Farmers":
                target_fid = selected_filter.split(" - ", 1)[0]
                view_df = view_df[view_df["Farmer ID"] == target_fid]

            if search_text.strip():
                term = search_text.strip().lower()
                mask = (
                    view_df["Farmer ID"].astype(str).str.lower().str.contains(term, na=False)
                    | view_df["Name"].astype(str).str.lower().str.contains(term, na=False)
                    | view_df["Location"].astype(str).str.lower().str.contains(term, na=False)
                    | view_df["Date"].astype(str).str.lower().str.contains(term, na=False)
                )
                view_df = view_df[mask]

            st.dataframe(view_df, width="stretch", hide_index=True)
            st.caption(f"Showing {len(view_df)} record(s).")
