"""Reports / Data Overview page: inspect datasets, export CSVs, and manage sample data."""

from __future__ import annotations

import streamlit as st

from modules.config import (
    FARMERS_FILE,
    MAIZE_FILE,
    MAIZE_MODEL_FILE,
    MILK_FILE,
    MILK_MODEL_FILE,
)
from modules.data_processing import (
    load_farmers,
    load_maize_prices,
    load_milk_records,
    merge_sample_datasets,
)
from modules.maize_management import get_comparative_market_analysis
from modules.maize_prediction import load_maize_models, train_maize_models
from modules.milk_management import get_enriched_milk_records, get_farmer_production_summary
from modules.milk_prediction import load_milk_model, train_milk_model
from modules.ui_theme import render_page_header, render_sample_data_notice


def render() -> None:
    """Render Section 8: Reports / Data Overview."""
    render_page_header(
        "Reports & Data Overview",
        "Inspect dataset integrity, export agricultural records and summaries, and manage demonstration datasets.",
    )
    render_sample_data_notice("stored CSV")

    farmers_df = load_farmers()
    milk_df = load_milk_records()
    maize_df = load_maize_prices()

    milk_artifact, _ = load_milk_model()
    maize_models, _ = load_maize_models()

    # System & Artifact Status Summary
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Farmers CSV", f"{len(farmers_df)} rows")
    s2.metric("Milk Records CSV", f"{len(milk_df)} rows")
    s3.metric("Maize Prices CSV", f"{len(maize_df)} rows")
    s4.metric("Milk Model (.pkl)", "Ready" if milk_artifact else "Not Trained")
    s5.metric("Maize Models (.pkl)", f"{len(maize_models)} Markets" if maize_models else "Not Trained")

    st.divider()

    # Demonstration Data Management
    st.subheader("Demonstration Sample Data & Model Utilities")
    u1, u2 = st.columns([1.4, 1])
    with u1:
        st.write(
            "You can safely load or restore the illustrative sample farmers, milk records, and maize prices "
            "without overwriting your manually entered records, then retrain both AI models."
        )
    with u2:
        if st.button("Load / Restore Sample Data & Retrain Models", width="stretch"):
            counts = merge_sample_datasets()
            try:
                train_milk_model()
                train_maize_models()
                st.success(
                    f"Sample data merged ({counts['farmers']} farmers, {counts['milk_records']} milk records, "
                    f"{counts['maize_prices']} maize prices) and both AI models retrained."
                )
            except ValueError as err:
                st.warning(f"Sample data merged, but training reported: {err}")
            st.rerun()

    st.divider()

    # Exportable Reports
    st.subheader("Export Datasets & Analytical Summaries")
    d1, d2, d3, d4 = st.columns(4)

    with d1:
        st.download_button(
            label="Download farmers.csv",
            data=farmers_df.to_csv(index=False).encode("utf-8"),
            file_name="farmers.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        st.download_button(
            label="Download milk_records.csv",
            data=milk_df.to_csv(index=False).encode("utf-8"),
            file_name="milk_records.csv",
            mime="text/csv",
            width="stretch",
        )
    with d3:
        st.download_button(
            label="Download maize_prices.csv",
            data=maize_df.to_csv(index=False).encode("utf-8"),
            file_name="maize_prices.csv",
            mime="text/csv",
            width="stretch",
        )
    with d4:
        summary_df = get_farmer_production_summary(milk_df, farmers_df)
        st.download_button(
            label="Download Farmer Milk Summary",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="farmer_milk_summary.csv",
            mime="text/csv",
            width="stretch",
        )

    st.divider()

    # Tabbed full data inspector
    t1, t2, t3, t4 = st.tabs([
        "Farmers Dataset",
        "Milk Production Dataset",
        "Maize Prices Dataset",
        "Comparative Maize Summary",
    ])
    with t1:
        st.caption(f"Storage path: `{FARMERS_FILE.name}` (inside `data/`)")
        st.dataframe(farmers_df, width="stretch", hide_index=True)
    with t2:
        st.caption(f"Storage path: `{MILK_FILE.name}` (inside `data/`)")
        st.dataframe(get_enriched_milk_records(milk_df, farmers_df), width="stretch", hide_index=True)
    with t3:
        st.caption(f"Storage path: `{MAIZE_FILE.name}` (inside `data/`)")
        st.dataframe(maize_df, width="stretch", hide_index=True)
    with t4:
        st.dataframe(get_comparative_market_analysis(maize_df), width="stretch", hide_index=True)

    st.caption(
        f"Model artifacts checked: `{MILK_MODEL_FILE.name}`, `{MAIZE_MODEL_FILE.name}`. "
        "Note: CSV storage on Streamlit Community Cloud is ephemeral across container restarts; "
        "a persistent cloud database such as PostgreSQL/Supabase is recommended for production deployment."
    )
