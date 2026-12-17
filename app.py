"""Main Streamlit entry point and navigation controller for Milk and MaizeAI."""

from __future__ import annotations

import streamlit as st

from modules.config import MAIZE_MODEL_FILE, MILK_MODEL_FILE, NAVIGATION_PAGES
from modules.data_processing import (
    initialize_data_files,
    load_farmers,
    load_maize_prices,
    load_milk_records,
)
from modules.ui_theme import apply_agritech_theme
from pages import (
    dashboard,
    farmer_registration,
    maize_analysis,
    milk_analysis,
    milk_records,
    predictions,
    reports,
)

st.set_page_config(
    page_title="Milk and MaizeAI",
    page_icon="🌽",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize_data_files()
apply_agritech_theme()


def _render_sidebar() -> str:
    """Render sidebar branding, 8-section navigation, and live system status."""
    with st.sidebar:
        st.markdown("## 🌽 Milk and MaizeAI")
        st.caption("AI-Based Agricultural Information & Forecasting Platform")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=NAVIGATION_PAGES,
            label_visibility="collapsed",
        )

        st.divider()
        farmers_count = len(load_farmers())
        milk_count = len(load_milk_records())
        maize_count = len(load_maize_prices())

        st.markdown("**System Status**")
        st.caption(
            f"Farmers: **{farmers_count}** | Milk Logs: **{milk_count}** | Maize Quotes: **{maize_count}**"
        )
        milk_ready = "Loaded" if MILK_MODEL_FILE.exists() else "Not trained"
        maize_ready = "Loaded" if MAIZE_MODEL_FILE.exists() else "Not trained"
        st.caption(f"Milk Model: **{milk_ready}** · Maize Models: **{maize_ready}**")

    return selected_page


def main() -> None:
    """Dispatch the selected navigation section to its modular page view."""
    page = _render_sidebar()

    routes = {
        "Dashboard / Home": dashboard.render,
        "Farmer Registration": farmer_registration.render,
        "Milk Production Records": milk_records.render,
        "Milk Production Analysis": milk_analysis.render,
        "Maize Market Prices": maize_analysis.render,
        "Milk AI Predictions": predictions.render_milk_predictions,
        "Maize AI Predictions": predictions.render_maize_predictions,
        "Reports / Data Overview": reports.render,
    }
    routes[page]()


if __name__ == "__main__":
    main()
