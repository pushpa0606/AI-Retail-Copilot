"""Main Streamlit entry point for AI Retail Copilot."""

from __future__ import annotations

import streamlit as st

import ai_service
import database as db
import ui_pages

st.set_page_config(
    page_title="AI Retail Copilot",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle professional styling for KPI cards and sidebar polish
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 12px 14px;
        }
        section[data-testid="stSidebar"] {
            border-right: 1px solid #E2E8F0;
        }
        .sidebar-brand {
            font-size: 1.25rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.15rem;
        }
        .sidebar-sub {
            font-size: 0.82rem;
            color: #64748B;
            margin-bottom: 1rem;
        }
        .status-pill {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .pill-ok {
            background-color: #DCFCE7;
            color: #166534;
        }
        .pill-warn {
            background-color: #FEF3C7;
            color: #92400E;
        }
        .pill-info {
            background-color: #DBEAFE;
            color: #1E40AF;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


PAGES = [
    "Dashboard",
    "Sales Entry",
    "Inventory",
    "AI Advisor",
    "Ask Business Data",
    "What-if Simulator",
    "Reports",
]


def main() -> None:
    db.init_db()
    products_df = db.get_products()
    sales_df = db.get_sales()
    sample_status = db.get_sample_data_status()
    ai_status = ai_service.get_ai_status()

    with st.sidebar:
        st.markdown('<div class="sidebar-brand">🛍️ AI Retail Copilot</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-sub">Sales • Inventory • Gemini Insights</div>',
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            PAGES,
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("System Status")
        if ai_status["available"]:
            st.markdown(
                f'<span class="status-pill pill-ok">● AI Ready ({ai_status["model"]})</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-pill pill-warn">● AI Unavailable (No Key)</span>',
                unsafe_allow_html=True,
            )

        if sample_status["sample_products"] > 0 or sample_status["sample_sales"] > 0:
            st.markdown(
                '<span class="status-pill pill-info">● Sample Data Loaded</span>',
                unsafe_allow_html=True,
            )

        st.caption(
            f"Products: {sample_status['total_products']} | Orders: {sample_status['total_sales']}\n\n"
            "Storage: Local SQLite (`data/retail_copilot.db`)"
        )

    if selected_page == "Dashboard":
        ui_pages.render_dashboard(products_df, sales_df, sample_status)
    elif selected_page == "Sales Entry":
        ui_pages.render_sales_entry(products_df, sales_df)
    elif selected_page == "Inventory":
        ui_pages.render_inventory(products_df, sales_df, sample_status)
    elif selected_page == "AI Advisor":
        ui_pages.render_ai_advisor(products_df, sales_df, sample_status)
    elif selected_page == "Ask Business Data":
        ui_pages.render_ask_business_data(products_df, sales_df, sample_status)
    elif selected_page == "What-if Simulator":
        ui_pages.render_what_if_simulator(products_df, sales_df, sample_status)
    elif selected_page == "Reports":
        ui_pages.render_reports(products_df, sales_df, sample_status)


if __name__ == "__main__":
    main()

