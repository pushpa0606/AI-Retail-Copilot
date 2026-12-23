"""Streamlit UI render functions for all 7 pages of AI Retail Copilot."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

import ai_service
import analytics
import charts
import database as db


def _inr(value: float) -> str:
    return f"₹{value:,.2f}"


def _show_sample_banner(sample_status: dict[str, int]) -> None:
    if sample_status["sample_products"] > 0 or sample_status["sample_sales"] > 0:
        st.info(
            f"**Sample Data Active:** This database currently contains "
            f"{sample_status['sample_products']} sample product(s) and "
            f"{sample_status['sample_sales']} sample sale order(s) for demo purposes. "
            "New entries you add are saved persistently in SQLite and tagged as **Live Entry**.",
            icon="ℹ️",
        )


def _show_ai_unavailable_banner(ai_status: dict[str, object]) -> None:
    st.warning(
        f"**AI Unavailable:** {ai_status['reason']}\n\n"
        "All non-AI features (Dashboard, Sales Entry, Inventory, What-if Simulator, and Reports) "
        "continue to work normally.\n\n"
        "To enable Gemini features locally:\n"
        "1. Copy `.env.example` to `.env`\n"
        "2. Set `GEMINI_API_KEY=your_real_api_key`\n"
        "3. Restart the app with `streamlit run app.py`",
        icon="⚠️",
    )


def render_dashboard(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    sample_status: dict[str, int],
) -> None:
    st.markdown("## Retail Dashboard")
    st.caption("Live summary calculated directly from your local SQLite database.")
    _show_sample_banner(sample_status)

    if sales_df.empty and products_df.empty:
        st.warning("No data found. Add products on the Inventory page to get started.")
        return

    # Optional quick date filter
    filter_col1, filter_col2 = st.columns([2, 1])
    with filter_col1:
        period = st.selectbox(
            "Date Range",
            ["All Time", "Last 30 Days", "Last 7 Days"],
            index=0,
        )
    with filter_col2:
        categories = ["All Categories"] + sorted(products_df["category"].unique().tolist())
        selected_cat = st.selectbox("Category Filter", categories, index=0)

    filtered_sales = sales_df.copy()
    filtered_products = products_df.copy()

    if selected_cat != "All Categories":
        filtered_sales = filtered_sales[filtered_sales["category"] == selected_cat]
        filtered_products = filtered_products[filtered_products["category"] == selected_cat]

    if not filtered_sales.empty and period != "All Time":
        days = 30 if period == "Last 30 Days" else 7
        cutoff = pd.Timestamp(date.today()) - pd.Timedelta(days=days - 1)
        sale_dt = pd.to_datetime(filtered_sales["sale_date"])
        filtered_sales = filtered_sales[sale_dt >= cutoff]

    kpis = analytics.compute_kpis(filtered_products, filtered_sales)

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Revenue", _inr(kpis["total_revenue"]))
    c2.metric("Total Orders", f"{kpis['total_orders']:,}")
    c3.metric("Units Sold", f"{kpis['total_units']:,}")
    c4.metric("Avg Order Value", _inr(kpis["avg_order_value"]))
    alert_total = kpis["low_stock_count"] + kpis["out_of_stock_count"]
    c5.metric(
        "Stock Alerts",
        f"{alert_total}",
        delta=f"{kpis['out_of_stock_count']} out of stock" if kpis["out_of_stock_count"] else "In stock",
        delta_color="inverse" if kpis["out_of_stock_count"] else "normal",
    )

    st.caption(
        f"Estimated Gross Profit (Revenue − recorded unit cost): **{_inr(kpis['estimated_gross_profit'])}** "
        f"| Inventory Retail Value: **{_inr(kpis['inventory_retail_value'])}**"
    )

    st.divider()

    if filtered_sales.empty:
        st.info("No sales match the selected filters.")
        return

    daily_df = analytics.daily_sales_summary(filtered_sales)
    cat_df = analytics.category_revenue_summary(filtered_sales)
    top_df = analytics.top_products_summary(filtered_sales, top_n=8)

    # Row 1 charts
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(charts.revenue_trend_chart(daily_df), width="stretch")
    with right:
        st.plotly_chart(charts.category_revenue_chart(cat_df), width="stretch")

    # Row 2 charts & top products
    metric_choice = st.radio(
        "Rank Top Products by",
        ["Revenue (₹)", "Units Sold"],
        horizontal=True,
    )
    metric_key = "total_revenue" if metric_choice == "Revenue (₹)" else "total_units"
    st.plotly_chart(charts.top_products_chart(top_df, metric=metric_key), width="stretch")

    # Recent sales table
    st.subheader("Recent Sales Orders")
    recent_view = filtered_sales.head(12).copy()
    recent_view["Data Source"] = recent_view["is_sample"].map(
        lambda x: "Sample" if int(x) == 1 else "Live Entry"
    )
    display_cols = [
        "id",
        "sale_date",
        "product_name",
        "category",
        "quantity",
        "total_amount",
        "payment_method",
        "customer_name",
        "Data Source",
    ]
    st.dataframe(
        recent_view[display_cols].rename(
            columns={
                "id": "Order #",
                "sale_date": "Date",
                "product_name": "Product",
                "category": "Category",
                "quantity": "Qty",
                "total_amount": "Total (₹)",
                "payment_method": "Payment",
                "customer_name": "Customer",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def render_sales_entry(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
) -> None:
    st.markdown("## Sales Entry")
    st.caption(
        "Record a new customer sale. Inventory stock and Dashboard metrics update immediately in SQLite."
    )

    # Persist confirmation banner across st.rerun()
    last_msg = st.session_state.pop("last_sale_message", None)
    if last_msg:
        st.success(last_msg)

    if products_df.empty:
        st.warning("Please add at least one product on the Inventory page before recording sales.")
        return

    product_options = {
        f"{row['name']} ({row['sku']}) — Stock: {row['stock_qty']} | {_inr(row['unit_price'])}": int(row["id"])
        for _, row in products_df.iterrows()
    }

    selected_label = st.selectbox("Select Product", list(product_options.keys()))
    selected_pid = product_options[selected_label]
    selected_row = products_df[products_df["id"] == selected_pid].iloc[0]
    available_stock = int(selected_row["stock_qty"])

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Available Stock", f"{available_stock} units")
    col_b.metric("Default Unit Price", _inr(float(selected_row["unit_price"])))
    col_c.metric("Reorder Level", f"{int(selected_row['reorder_level'])} units")

    if available_stock == 0:
        st.error(
            f"**{selected_row['name']}** is currently **Out of Stock**. "
            "Restock it on the Inventory page before recording a sale."
        )

    with st.form("record_sale_form", clear_on_submit=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            quantity = st.number_input(
                "Quantity",
                min_value=1,
                max_value=max(available_stock, 1),
                value=1,
                step=1,
            )
        with f2:
            sale_date = st.date_input("Sale Date", value=date.today(), max_value=date.today())
        with f3:
            payment_method = st.selectbox("Payment Method", db.PAYMENT_METHODS, index=0)

        f4, f5 = st.columns(2)
        with f4:
            unit_price = st.number_input(
                "Unit Selling Price (₹)",
                min_value=0.01,
                value=float(selected_row["unit_price"]),
                step=10.0,
                format="%.2f",
            )
        with f5:
            customer_name = st.text_input("Customer Name (optional)", value="Walk-in Customer")

        notes = st.text_input("Notes (optional)", placeholder="e.g., Festival offer, counter bill")

        preview_total = float(quantity) * float(unit_price)
        st.markdown(f"**Order Total Preview:** `{_inr(preview_total)}`")

        submitted = st.form_submit_button("Record Sale & Update Inventory", type="primary")
        if submitted:
            try:
                result = db.record_sale(
                    product_id=selected_pid,
                    quantity=int(quantity),
                    sale_date=sale_date,
                    customer_name=customer_name,
                    payment_method=payment_method,
                    unit_price_override=float(unit_price),
                    notes=notes,
                )
                st.session_state["last_sale_message"] = (
                    f"Sale #{result['sale_id']} saved! Sold {result['quantity']} × "
                    f"{result['product_name']} for {_inr(result['total_amount'])}. "
                    f"Updated remaining stock: {result['remaining_stock']} units."
                )
                st.rerun()
            except (db.InsufficientStockError, db.ValidationError) as exc:
                st.error(str(exc))

    st.divider()
    st.subheader("Latest Live & Sample Sales")
    if sales_df.empty:
        st.info("No sales recorded yet.")
    else:
        view = sales_df.head(10).copy()
        view["Data Source"] = view["is_sample"].map(
            lambda x: "Sample" if int(x) == 1 else "Live Entry"
        )
        st.dataframe(
            view[
                [
                    "id",
                    "sale_date",
                    "sku",
                    "product_name",
                    "quantity",
                    "unit_price",
                    "total_amount",
                    "payment_method",
                    "Data Source",
                ]
            ].rename(
                columns={
                    "id": "Order #",
                    "sale_date": "Date",
                    "sku": "SKU",
                    "product_name": "Product",
                    "quantity": "Qty",
                    "unit_price": "Unit Price (₹)",
                    "total_amount": "Total (₹)",
                    "payment_method": "Payment",
                }
            ),
            width="stretch",
            hide_index=True,
        )


def render_inventory(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    sample_status: dict[str, int],
) -> None:
    st.markdown("## Inventory Management")
    st.caption(
        "Track current stock, spot low-stock alerts, add new products, and restock items."
    )
    _show_sample_banner(sample_status)

    inv_msg = st.session_state.pop("last_inventory_message", None)
    if inv_msg:
        st.success(inv_msg)

    health_df = analytics.compute_inventory_health(products_df, sales_df, lookback_days=30)

    if not health_df.empty:
        out_df = health_df[health_df["stock_status"] == "Out of Stock"]
        low_df = health_df[health_df["stock_status"] == "Low Stock"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Products", len(health_df))
        m2.metric("Out of Stock", len(out_df))
        m3.metric("Low Stock Alerts", len(low_df))
        m4.metric("Inventory Value (Cost)", _inr(float(health_df["stock_value_cost"].sum())))

        if not out_df.empty:
            st.error(
                "**Out of Stock:** " + ", ".join(out_df["name"].tolist())
            )
        if not low_df.empty:
            st.warning(
                "**Low Stock (≤ Reorder Level):** " + ", ".join(low_df["name"].tolist())
            )

    tab_overview, tab_add, tab_restock = st.tabs(
        ["Stock Overview & Alerts", "Add New Product", "Restock / Adjust Threshold"]
    )

    with tab_overview:
        if health_df.empty:
            st.info("No products in inventory yet.")
        else:
            fc1, fc2 = st.columns(2)
            with fc1:
                cat_filter = st.selectbox(
                    "Filter by Category",
                    ["All Categories"] + sorted(health_df["category"].unique().tolist()),
                    key="inv_cat_filter",
                )
            with fc2:
                status_filter = st.selectbox(
                    "Filter by Stock Status",
                    ["All Statuses", "Out of Stock", "Low Stock", "Healthy"],
                    key="inv_status_filter",
                )

            filtered = health_df.copy()
            if cat_filter != "All Categories":
                filtered = filtered[filtered["category"] == cat_filter]
            if status_filter != "All Statuses":
                filtered = filtered[filtered["stock_status"] == status_filter]

            st.caption(
                "Note: **Avg Daily Sales**, **Days of Cover**, and **Suggested Reorder** are "
                "estimates based on the last 30 days of recorded sales."
            )
            display_df = filtered[
                [
                    "sku",
                    "name",
                    "category",
                    "stock_qty",
                    "reorder_level",
                    "stock_status",
                    "unit_price",
                    "unit_cost",
                    "avg_daily_sales",
                    "days_of_cover_estimate",
                    "suggested_reorder_qty",
                    "data_source",
                ]
            ].rename(
                columns={
                    "sku": "SKU",
                    "name": "Product",
                    "category": "Category",
                    "stock_qty": "Stock",
                    "reorder_level": "Reorder At",
                    "stock_status": "Status",
                    "unit_price": "Price (₹)",
                    "unit_cost": "Cost (₹)",
                    "avg_daily_sales": "Avg/Day (Est.)",
                    "days_of_cover_estimate": "Days Cover (Est.)",
                    "suggested_reorder_qty": "Suggested Order (Est.)",
                    "data_source": "Data Source",
                }
            )
            st.dataframe(display_df, width="stretch", hide_index=True)

            if not filtered.empty:
                st.plotly_chart(
                    charts.stock_vs_reorder_chart(filtered),
                    width="stretch",
                )

    with tab_add:
        st.subheader("Add a New Product")
        with st.form("add_product_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                sku = st.text_input("SKU Code*", placeholder="e.g., EL-104")
                name = st.text_input("Product Name*", placeholder="e.g., Wireless Mouse")
                category = st.selectbox("Category*", db.CATEGORIES)
            with c2:
                unit_price = st.number_input("Unit Selling Price (₹)*", min_value=1.0, value=499.0, step=10.0)
                unit_cost = st.number_input("Unit Cost (₹)*", min_value=0.0, value=250.0, step=10.0)
                stock_qty = st.number_input("Opening Stock Qty*", min_value=0, value=15, step=1)
            reorder_level = st.number_input("Low-Stock Reorder Level*", min_value=0, value=8, step=1)

            if unit_cost > unit_price:
                st.caption("⚠️ Heads up: Unit cost is currently higher than selling price (negative margin).")

            submitted = st.form_submit_button("Add Product", type="primary")
            if submitted:
                try:
                    new_id = db.add_product(
                        sku=sku,
                        name=name,
                        category=category,
                        unit_price=float(unit_price),
                        unit_cost=float(unit_cost),
                        stock_qty=int(stock_qty),
                        reorder_level=int(reorder_level),
                    )
                    st.session_state["last_inventory_message"] = (
                        f"Added new product '{name.strip()}' (ID #{new_id}, SKU: {sku.strip().upper()})."
                    )
                    st.rerun()
                except db.ValidationError as exc:
                    st.error(str(exc))

    with tab_restock:
        st.subheader("Restock Existing Product")
        if products_df.empty:
            st.info("No products available to restock.")
        else:
            options = {
                f"{row['name']} ({row['sku']}) — Current Stock: {row['stock_qty']}": int(row["id"])
                for _, row in products_df.iterrows()
            }
            pick_label = st.selectbox("Choose Product", list(options.keys()), key="restock_pick")
            pick_id = options[pick_label]
            pick_row = products_df[products_df["id"] == pick_id].iloc[0]

            with st.form("restock_form"):
                add_qty = st.number_input("Units to Add", min_value=1, value=10, step=1)
                new_reorder = st.number_input(
                    "Reorder Level",
                    min_value=0,
                    value=int(pick_row["reorder_level"]),
                    step=1,
                )
                if st.form_submit_button("Update Stock", type="primary"):
                    try:
                        updated = db.restock_product(
                            product_id=pick_id,
                            add_qty=int(add_qty),
                            new_reorder_level=int(new_reorder),
                        )
                        st.session_state["last_inventory_message"] = (
                            f"Restocked '{pick_row['name']}'. New stock: {updated} units "
                            f"(reorder level: {int(new_reorder)})."
                        )
                        st.rerun()
                    except db.ValidationError as exc:
                        st.error(str(exc))

    with st.expander("Demo Utility: Reset Local Database to Fresh Sample Data"):
        st.caption(
            "Use this only if you want to undo test entries and restore the clean demo dataset."
        )
        confirm = st.checkbox("Yes, delete current local records and re-seed sample data.")
        if st.button("Reset to Sample Data", disabled=not confirm):
            db.reset_to_sample_data()
            st.session_state.pop("ai_advisor_response", None)
            st.session_state.pop("ask_data_history", None)
            st.session_state["last_inventory_message"] = "Database reset to fresh sample data."
            st.rerun()


def render_ai_advisor(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    sample_status: dict[str, int],
) -> None:
    st.markdown("## AI Advisor")
    st.caption(
        "Uses Google Gemini to explain practical retail recommendations from your calculated SQLite metrics."
    )
    _show_sample_banner(sample_status)

    lookback = st.slider("Sales velocity lookback window (days)", min_value=7, max_value=60, value=30)
    context = analytics.build_data_context(products_df, sales_df, lookback_days=lookback)
    kpis = context["kpis"]

    st.subheader("Calculated Metrics Sent to Gemini (SQLite Source of Truth)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", _inr(kpis["total_revenue"]))
    c2.metric("Orders", f"{kpis['total_orders']:,}")
    c3.metric("Out of Stock", kpis["out_of_stock_count"])
    c4.metric("Low Stock", kpis["low_stock_count"])

    with st.expander("Inspect exact JSON metrics snapshot"):
        st.json(context)

    st.divider()
    ai_status = ai_service.get_ai_status()
    if not ai_status["available"]:
        _show_ai_unavailable_banner(ai_status)
        st.button("Generate AI Business Recommendations", disabled=True)
        return

    st.success(f"Gemini AI Ready — Model: `{ai_status['model']}`")
    if st.button("Generate AI Business Recommendations", type="primary"):
        with st.spinner("Analyzing calculated retail metrics with Gemini..."):
            ok, response = ai_service.generate_business_advice(context)
        if ok:
            st.session_state["ai_advisor_response"] = response
        else:
            st.error(response)

    if "ai_advisor_response" in st.session_state:
        st.markdown("### Gemini Recommendations *(AI-assisted estimate)*")
        st.markdown(st.session_state["ai_advisor_response"])


def render_ask_business_data(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    sample_status: dict[str, int],
) -> None:
    st.markdown("## Ask Business Data")
    st.caption(
        "Ask natural-language questions grounded strictly in your app's SQLite data. "
        "The assistant must state when the available data is insufficient."
    )
    _show_sample_banner(sample_status)

    ai_status = ai_service.get_ai_status()
    context = analytics.build_data_context(products_df, sales_df, lookback_days=30)

    st.markdown("**Example questions to try:**")
    examples = [
        "Which products are out of stock or low on stock right now?",
        "Which category generated the highest revenue and how many units?",
        "Which product had zero sales in the last 30 days?",
        "What was our Instagram ad spend last month?",
    ]
    ex_cols = st.columns(2)
    for idx, q in enumerate(examples):
        if ex_cols[idx % 2].button(q, key=f"ex_q_{idx}"):
            st.session_state["prefill_question"] = q

    if not ai_status["available"]:
        _show_ai_unavailable_banner(ai_status)
        st.text_input("Ask a question about your business data", disabled=True)
        st.button("Ask Gemini", disabled=True)
        with st.expander("What data is currently available in SQLite?"):
            st.json(context["sales_date_range"])
            st.write("**Known Data Limitations:**")
            for item in context["data_limitations"]:
                st.write(f"- {item}")
        return

    default_q = st.session_state.pop("prefill_question", "")
    question = st.text_input(
        "Your Question",
        value=default_q,
        placeholder="e.g., What are my top 3 products by revenue?",
    )

    if st.button("Ask Gemini", type="primary"):
        if not question.strip():
            st.warning("Please type a question first.")
        else:
            with st.spinner("Checking your app data with Gemini..."):
                ok, answer = ai_service.ask_business_data(question, context)
            if ok:
                history = st.session_state.setdefault("ask_data_history", [])
                history.insert(0, {"question": question.strip(), "answer": answer})
            else:
                st.error(answer)

    for item in st.session_state.get("ask_data_history", []):
        with st.container(border=True):
            st.markdown(f"**Q:** {item['question']}")
            st.markdown(f"**A:** {item['answer']}")


def render_what_if_simulator(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    sample_status: dict[str, int],
) -> None:
    st.markdown("## What-if Reorder Simulator")
    st.caption(
        "**Estimate only:** Projects how long inventory will last after a proposed reorder, "
        "based on historical average daily sales and your assumptions."
    )
    _show_sample_banner(sample_status)

    if products_df.empty:
        st.info("Add products on the Inventory page to run simulations.")
        return

    health_df = analytics.compute_inventory_health(products_df, sales_df, lookback_days=30)
    options = {
        f"{row['name']} ({row['sku']}) — Stock: {row['stock_qty']} | Est. Avg/Day: {row['avg_daily_sales']}": int(row["id"])
        for _, row in health_df.iterrows()
    }
    selected_label = st.selectbox("Select Product to Simulate", list(options.keys()))
    selected_pid = options[selected_label]
    row = health_df[health_df["id"] == selected_pid].iloc[0]

    hist_daily = float(row["avg_daily_sales"])
    current_stock = int(row["stock_qty"])
    reorder_level = int(row["reorder_level"])
    unit_cost = float(row["unit_cost"])
    unit_price = float(row["unit_price"])

    c_in1, c_in2 = st.columns(2)
    with c_in1:
        default_order = max(int(row["suggested_reorder_qty"]), 20)
        reorder_qty = st.number_input(
            "Proposed Reorder Quantity (units)",
            min_value=0,
            max_value=10000,
            value=default_order,
            step=5,
        )
        lead_time_days = st.slider(
            "Supplier Lead Time (days until order arrives)",
            min_value=0,
            max_value=30,
            value=3,
        )
    with c_in2:
        demand_multiplier = st.slider(
            "Demand Scenario Multiplier (1.0x = historical pace)",
            min_value=0.5,
            max_value=2.5,
            value=1.0,
            step=0.1,
        )
        use_manual = st.checkbox(
            "Override historical daily sales with a manual assumption",
            value=(hist_daily == 0),
        )
        if use_manual:
            base_daily_demand = st.number_input(
                "Assumed Avg Daily Sales (units/day)",
                min_value=0.0,
                max_value=500.0,
                value=hist_daily if hist_daily > 0 else 1.0,
                step=0.2,
            )
        else:
            base_daily_demand = hist_daily

    if hist_daily == 0 and not use_manual:
        st.warning(
            f"**{row['name']}** has **0 recorded sales** in the last 30 days. "
            "Enable the manual assumption checkbox above to simulate a hypothetical demand rate."
        )

    sim = analytics.simulate_reorder(
        current_stock=current_stock,
        reorder_qty=int(reorder_qty),
        avg_daily_sales=float(base_daily_demand),
        demand_multiplier=float(demand_multiplier),
        lead_time_days=int(lead_time_days),
        unit_cost=unit_cost,
        unit_price=unit_price,
    )

    st.divider()
    if not sim["sufficient_data"]:
        st.info(sim["message"])
        return

    st.caption(
        "⚠️ All numbers below are **estimates** assuming constant daily demand of "
        f"**{sim['adjusted_daily_demand']} units/day**. Actual demand may vary due to seasonality or promotions."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Stock Lasts (Est.)", f"{sim['current_days_left']} days")
    m2.metric("Total Runway With Reorder (Est.)", f"{sim['total_days_lasts']} days")
    m3.metric(
        "Projected Stockout Date (Est.)",
        sim["estimated_stockout_date"].strftime("%d %b %Y"),
    )
    m4.metric("Est. Reorder Cost", _inr(sim["estimated_reorder_cost"]))

    if sim["stockout_during_lead_time"]:
        st.error(
            f"**Lead-Time Stockout Risk (Est.):** At {sim['adjusted_daily_demand']} units/day, "
            f"current stock ({current_stock}) may run out before the reorder arrives in {lead_time_days} day(s)."
        )
    else:
        st.success(
            f"Estimated stock remaining right when order arrives (Day {lead_time_days}): "
            f"**{sim['stock_at_arrival']} units**. After adding {reorder_qty} units: "
            f"**{sim['projected_stock_after_arrival']} units**."
        )

    st.caption(
        f"Estimated Revenue Potential of Proposed Reorder (at {_inr(unit_price)}/unit): "
        f"**{_inr(sim['estimated_revenue_potential'])}**"
    )

    st.plotly_chart(
        charts.reorder_simulation_chart(
            sim["timeline_df"],
            reorder_level=reorder_level,
            lead_time_days=int(lead_time_days),
        ),
        width="stretch",
    )


def render_reports(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    sample_status: dict[str, int],
) -> None:
    st.markdown("## Reports & CSV Downloads")
    st.caption(
        "Preview and export clean CSV reports. Sample records and calculated estimates are clearly labeled."
    )
    _show_sample_banner(sample_status)

    tab_sales, tab_inv = st.tabs(["Sales Report", "Inventory & Low-Stock Reports"])

    with tab_sales:
        if sales_df.empty:
            st.info("No sales data available to export.")
        else:
            min_d = date.fromisoformat(str(sales_df["sale_date"].min()))
            max_d = date.fromisoformat(str(sales_df["sale_date"].max()))
            c1, c2 = st.columns(2)
            start_d = c1.date_input("From Date", value=min_d, min_value=min_d, max_value=max_d)
            end_d = c2.date_input("To Date", value=max_d, min_value=min_d, max_value=max_d)

            if start_d > end_d:
                st.error("'From Date' cannot be after 'To Date'.")
            else:
                sale_dates = pd.to_datetime(sales_df["sale_date"]).dt.date
                filtered_sales = sales_df[(sale_dates >= start_d) & (sale_dates <= end_d)]
                report_df = analytics.prepare_sales_report_df(filtered_sales)

                st.write(f"Showing **{len(report_df)}** sales record(s) from {start_d} to {end_d}.")
                st.dataframe(report_df, width="stretch", hide_index=True)

                csv_bytes = report_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Sales Report (CSV)",
                    data=csv_bytes,
                    file_name=f"retail_sales_report_{start_d}_{end_d}.csv",
                    mime="text/csv",
                    type="primary",
                )

    with tab_inv:
        if products_df.empty:
            st.info("No inventory data available to export.")
        else:
            health_df = analytics.compute_inventory_health(products_df, sales_df, lookback_days=30)
            inv_report = analytics.prepare_inventory_report_df(health_df)
            low_stock_report = inv_report[
                inv_report["Stock_Status"].isin(["Out of Stock", "Low Stock"])
            ]

            st.subheader("Full Inventory Report")
            st.dataframe(inv_report, width="stretch", hide_index=True)

            b1, b2 = st.columns(2)
            with b1:
                st.download_button(
                    label="Download Full Inventory Report (CSV)",
                    data=inv_report.to_csv(index=False).encode("utf-8"),
                    file_name=f"retail_inventory_report_{date.today()}.csv",
                    mime="text/csv",
                    type="primary",
                )
            with b2:
                st.download_button(
                    label=f"Download Low-Stock Alerts ({len(low_stock_report)} items) (CSV)",
                    data=low_stock_report.to_csv(index=False).encode("utf-8"),
                    file_name=f"retail_low_stock_alerts_{date.today()}.csv",
                    mime="text/csv",
                    disabled=low_stock_report.empty,
                )

