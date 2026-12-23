"""Reusable Plotly chart builders for AI Retail Copilot."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PRIMARY_BLUE = "#2563EB"
TEAL_ACCENT = "#0D9488"
AMBER_WARN = "#D97706"
RED_ALERT = "#DC2626"
SLATE_MUTED = "#64748B"


def _apply_clean_layout(fig: go.Figure, height: int = 340, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#0F172A")),
        height=height,
        margin=dict(l=20, r=20, t=50 if title else 24, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", color="#1E293B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified" if len(fig.data) > 1 else "closest",
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", zeroline=False)
    return fig


def revenue_trend_chart(daily_df: pd.DataFrame) -> go.Figure:
    """Plot daily revenue bars alongside a 7-day rolling average line."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=daily_df["sale_date"],
            y=daily_df["revenue"],
            name="Daily Revenue (₹)",
            marker_color=PRIMARY_BLUE,
            opacity=0.82,
            hovertemplate="Date: %{x|%d %b %Y}<br>Revenue: ₹%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["sale_date"],
            y=daily_df["rolling_7d_revenue"],
            name="7-Day Avg (Est.)",
            mode="lines",
            line=dict(color=TEAL_ACCENT, width=2.5),
            hovertemplate="7-Day Avg: ₹%{y:,.2f}<extra></extra>",
        )
    )
    fig = _apply_clean_layout(fig, height=360, title="Daily Revenue & 7-Day Average")
    fig.update_yaxes(tickprefix="₹", separatethousands=True)
    return fig


def category_revenue_chart(cat_df: pd.DataFrame) -> go.Figure:
    """Plot revenue contribution by product category."""
    fig = px.pie(
        cat_df,
        names="category",
        values="revenue",
        hole=0.52,
        color_discrete_sequence=["#2563EB", "#0D9488", "#F59E0B", "#7C3AED", "#EC4899"],
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="%{label}<br>Revenue: ₹%{value:,.2f}<br>Share: %{percent}<extra></extra>",
    )
    return _apply_clean_layout(fig, height=360, title="Revenue Share by Category")


def top_products_chart(top_df: pd.DataFrame, metric: str = "total_revenue") -> go.Figure:
    """Plot horizontal bar chart of top products by revenue or units."""
    ordered = top_df.sort_values(metric, ascending=True)
    is_revenue = metric == "total_revenue"
    x_label = "Revenue (₹)" if is_revenue else "Units Sold"
    color = PRIMARY_BLUE if is_revenue else TEAL_ACCENT

    fig = px.bar(
        ordered,
        x=metric,
        y="product_name",
        orientation="h",
        color_discrete_sequence=[color],
        labels={metric: x_label, "product_name": ""},
    )
    if is_revenue:
        fig.update_traces(
            hovertemplate="%{y}<br>Revenue: ₹%{x:,.2f}<extra></extra>"
        )
        fig.update_xaxes(tickprefix="₹", separatethousands=True)
    else:
        fig.update_traces(hovertemplate="%{y}<br>Units Sold: %{x:,}<extra></extra>")

    return _apply_clean_layout(
        fig,
        height=max(320, len(ordered) * 36 + 70),
        title=f"Top Products by {'Revenue' if is_revenue else 'Units Sold'}",
    )


def stock_vs_reorder_chart(health_df: pd.DataFrame) -> go.Figure:
    """Compare current stock against reorder levels for all products."""
    df = health_df.sort_values("stock_qty", ascending=True)
    colors = [
        RED_ALERT if s == "Out of Stock" else AMBER_WARN if s == "Low Stock" else TEAL_ACCENT
        for s in df["stock_status"]
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=df["name"],
            x=df["stock_qty"],
            name="Current Stock",
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>Current Stock: %{x} units<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            y=df["name"],
            x=df["reorder_level"],
            name="Reorder Level",
            mode="markers",
            marker=dict(color="#0F172A", size=9, symbol="line-ns-open", line=dict(width=2.5)),
            hovertemplate="%{y}<br>Reorder Level: %{x} units<extra></extra>",
        )
    )
    fig = _apply_clean_layout(
        fig,
        height=max(360, len(df) * 32 + 90),
        title="Current Stock vs Reorder Level",
    )
    fig.update_layout(hovermode="y unified")
    return fig


def reorder_simulation_chart(
    timeline_df: pd.DataFrame,
    reorder_level: int,
    lead_time_days: int,
) -> go.Figure:
    """Plot projected stock trajectory with vs without proposed reorder."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=timeline_df["date"],
            y=timeline_df["without_reorder"],
            name="Without Reorder (Est.)",
            mode="lines",
            line=dict(color=SLATE_MUTED, width=2, dash="dash"),
            hovertemplate="Date: %{x|%d %b %Y}<br>No Reorder: %{y:.1f} units<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=timeline_df["date"],
            y=timeline_df["with_reorder"],
            name="With Proposed Reorder (Est.)",
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.12)",
            line=dict(color=PRIMARY_BLUE, width=2.8),
            hovertemplate="Date: %{x|%d %b %Y}<br>With Reorder: %{y:.1f} units<extra></extra>",
        )
    )
    fig.add_hline(
        y=reorder_level,
        line_dash="dot",
        line_color=AMBER_WARN,
        annotation_text=f"Reorder Level ({reorder_level})",
        annotation_position="top right",
    )
    if lead_time_days > 0 and lead_time_days < len(timeline_df):
        arrival_date = timeline_df.iloc[lead_time_days]["date"]
        fig.add_shape(
            type="line",
            x0=arrival_date,
            x1=arrival_date,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color=TEAL_ACCENT, width=1.8, dash="dashdot"),
        )
        fig.add_annotation(
            x=arrival_date,
            y=1,
            yref="paper",
            text=f"Order Arrives (Day {lead_time_days})",
            showarrow=False,
            yshift=10,
            font=dict(color=TEAL_ACCENT, size=11),
        )

    fig = _apply_clean_layout(
        fig,
        height=390,
        title="Projected Stock Runway (Estimate)",
    )
    fig.update_yaxes(title_text="Estimated Units in Stock")
    return fig

