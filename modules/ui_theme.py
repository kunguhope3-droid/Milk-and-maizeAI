"""Consistent green agricultural theme, CSS styling, and Plotly layout helpers."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

PRIMARY_GREEN = "#1B5E20"
SECONDARY_GREEN = "#2E7D32"
ACCENT_LEAF = "#43A047"
SOFT_MINT = "#E8F5E9"
WARM_MAIZE = "#D97706"
SLATE_DARK = "#1E293B"
MUTED_TEXT = "#475569"

MARKET_COLORS = {
    "Eldoret": "#1B5E20",
    "Kitale": "#0284C7",
    "Nakuru": "#D97706",
}


def apply_agritech_theme() -> None:
    """Inject custom CSS for a clean, modern green agricultural dashboard."""
    st.markdown(
        """
        <style>
        /* Global typography and background polish */
        .stApp {
            background-color: #F7FAF7;
            color: #1E293B;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #123D17 0%, #1B5E20 60%, #236B29 100%);
            color: #FFFFFF;
        }
        section[data-testid="stSidebar"] * {
            color: #F1F8F1;
        }
        section[data-testid="stSidebar"] .stRadio label {
            padding: 0.35rem 0.6rem;
            border-radius: 8px;
            transition: background-color 0.2s ease;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background-color: rgba(255, 255, 255, 0.12);
        }
        /* Metric cards */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #D9EAD8;
            border-left: 5px solid #2E7D32;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            box-shadow: 0 2px 8px rgba(27, 94, 32, 0.06);
        }
        div[data-testid="stMetric"] label {
            color: #475569 !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #1B5E20 !important;
            font-weight: 700 !important;
        }
        /* Hero banner */
        .agri-hero {
            background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 55%, #388E3C 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(27, 94, 32, 0.18);
        }
        .agri-hero h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .agri-hero p {
            margin: 0.35rem 0 0 0;
            font-size: 0.98rem;
            color: #E8F5E9;
        }
        /* Sample data notice */
        .sample-badge {
            background-color: #FEF3C7;
            border: 1px solid #F59E0B;
            color: #92400E;
            padding: 0.55rem 0.9rem;
            border-radius: 8px;
            font-size: 0.88rem;
            margin-bottom: 1rem;
        }
        .section-card {
            background-color: #FFFFFF;
            border: 1px solid #E2EDE2;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        /* Primary buttons */
        .stButton > button, .stFormSubmitButton > button {
            border-radius: 8px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent green banner header for each dashboard section."""
    st.markdown(
        f"""
        <div class="agri-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sample_data_notice(context: str = "agricultural") -> None:
    """Render a clear disclosure that demonstration datasets are illustrative."""
    st.markdown(
        f"""
        <div class="sample-badge">
            <strong>Demonstration Notice:</strong> Built-in {context} records are
            illustrative sample data for academic demonstration and do not represent
            verified live market quotations or farm production audits.
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_chart(fig: go.Figure, y_title: str = "") -> go.Figure:
    """Apply consistent clean styling to Plotly charts."""
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#1E293B"),
        title_font=dict(size=16, color="#1B5E20"),
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        yaxis_title=y_title or fig.layout.yaxis.title.text,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EEF2EE")
    fig.update_yaxes(showgrid=True, gridcolor="#EEF2EE")
    return fig
