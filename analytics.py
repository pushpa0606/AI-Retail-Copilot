"""Pandas analytics, inventory health, and What-if reorder simulation."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd


def compute_kpis(products_df: pd.DataFrame, sales_df: pd.DataFrame) -> dict[str, Any]:
    """Calculate core retail KPIs from products and sales DataFrames."""
    if sales_df.empty:
        total_revenue = 0.0
        total_orders = 0
        total_units = 0
        avg_order_value = 0.0
        estimated_gross_profit = 0.0
        sample_sales_count = 0
    else:
        total_revenue = float(sales_df["total_amount"].sum())
        total_orders = int(len(sales_df))
        total_units = int(sales_df["quantity"].sum())
        avg_order_value = total_revenue / total_orders if total_orders > 0 else 0.0
        total_cost = float((sales_df["quantity"] * sales_df["unit_cost"]).sum())
        estimated_gross_profit = total_revenue - total_cost
        sample_sales_count = int(sales_df["is_sample"].sum()) if "is_sample" in sales_df else 0

    if products_df.empty:
        low_stock_count = 0
        out_of_stock_count = 0
        inventory_retail_value = 0.0
        inventory_cost_value = 0.0
        product_count = 0
        sample_products_count = 0
    else:
        product_count = int(len(products_df))
        out_of_stock_count = int((products_df["stock_qty"] == 0).sum())
        low_stock_count = int(
            (
                (products_df["stock_qty"] > 0)
                & (products_df["stock_qty"] <= products_df["reorder_level"])
            ).sum()
        )
        inventory_retail_value = float(
            (products_df["stock_qty"] * products_df["unit_price"]).sum()
        )
        inventory_cost_value = float(
            (products_df["stock_qty"] * products_df["unit_cost"]).sum()
        )
        sample_products_count = (
            int(products_df["is_sample"].sum()) if "is_sample" in products_df else 0
        )

    return {
        "total_revenue": round(total_revenue, 2),
        "total_orders": total_orders,
        "total_units": total_units,
        "avg_order_value": round(avg_order_value, 2),
        "estimated_gross_profit": round(estimated_gross_profit, 2),
        "product_count": product_count,
        "low_stock_count": low_stock_count,
        "out_of_stock_count": out_of_stock_count,
        "inventory_retail_value": round(inventory_retail_value, 2),
        "inventory_cost_value": round(inventory_cost_value, 2),
        "sample_sales_count": sample_sales_count,
        "sample_products_count": sample_products_count,
    }


def daily_sales_summary(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily revenue, orders, units, and 7-day rolling revenue."""
    columns = ["sale_date", "revenue", "orders", "units", "rolling_7d_revenue"]
    if sales_df.empty:
        return pd.DataFrame(columns=columns)

    df = sales_df.copy()
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    daily = (
        df.groupby("sale_date", as_index=False)
        .agg(
            revenue=("total_amount", "sum"),
            orders=("id", "count"),
            units=("quantity", "sum"),
        )
        .sort_values("sale_date")
    )
    daily["rolling_7d_revenue"] = daily["revenue"].rolling(window=7, min_periods=1).mean()
    return daily


def category_revenue_summary(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revenue and units sold per category."""
    columns = ["category", "revenue", "units", "orders"]
    if sales_df.empty:
        return pd.DataFrame(columns=columns)

    return (
        sales_df.groupby("category", as_index=False)
        .agg(
            revenue=("total_amount", "sum"),
            units=("quantity", "sum"),
            orders=("id", "count"),
        )
        .sort_values("revenue", ascending=False)
    )


def top_products_summary(sales_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Rank products by total revenue and units sold."""
    columns = [
        "product_id",
        "sku",
        "product_name",
        "category",
        "total_revenue",
        "total_units",
        "order_count",
        "avg_unit_price",
    ]
    if sales_df.empty:
        return pd.DataFrame(columns=columns)

    grouped = (
        sales_df.groupby(
            ["product_id", "sku", "product_name", "category"], as_index=False
        )
        .agg(
            total_revenue=("total_amount", "sum"),
            total_units=("quantity", "sum"),
            order_count=("id", "count"),
            avg_unit_price=("unit_price", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
        .head(top_n)
    )
    grouped["total_revenue"] = grouped["total_revenue"].round(2)
    grouped["avg_unit_price"] = grouped["avg_unit_price"].round(2)
    return grouped


def compute_inventory_health(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    lookback_days: int = 30,
    today: date | None = None,
) -> pd.DataFrame:
    """Combine stock levels with recent sales velocity and days-of-cover estimates."""
    if products_df.empty:
        return pd.DataFrame()

    ref_today = today or date.today()
    window = max(int(lookback_days), 1)
    cutoff = ref_today - timedelta(days=window - 1)

    health = products_df.copy()

    if sales_df.empty:
        velocity_df = pd.DataFrame(
            columns=["product_id", "units_sold_window", "revenue_window"]
        )
    else:
        recent = sales_df.copy()
        recent["sale_date_dt"] = pd.to_datetime(recent["sale_date"]).dt.date
        recent = recent[recent["sale_date_dt"] >= cutoff]
        velocity_df = recent.groupby("product_id", as_index=False).agg(
            units_sold_window=("quantity", "sum"),
            revenue_window=("total_amount", "sum"),
        )

    health = health.merge(
        velocity_df, left_on="id", right_on="product_id", how="left"
    )
    health["units_sold_window"] = health["units_sold_window"].fillna(0).astype(int)
    health["revenue_window"] = health["revenue_window"].fillna(0.0).round(2)
    health["avg_daily_sales"] = (health["units_sold_window"] / window).round(2)

    def _days_of_cover(row: pd.Series) -> float | None:
        if row["avg_daily_sales"] <= 0:
            return None
        return round(float(row["stock_qty"]) / float(row["avg_daily_sales"]), 1)

    def _status(row: pd.Series) -> str:
        if row["stock_qty"] == 0:
            return "Out of Stock"
        if row["stock_qty"] <= row["reorder_level"]:
            return "Low Stock"
        return "Healthy"

    def _suggested_reorder(row: pd.Series) -> int:
        # Target 30 days of estimated cover or reorder_level * 2, whichever is higher
        target = max(int(round(row["avg_daily_sales"] * 30)), int(row["reorder_level"]) * 2)
        if row["stock_qty"] <= row["reorder_level"]:
            return max(target - int(row["stock_qty"]), 0)
        return 0

    health["days_of_cover_estimate"] = health.apply(_days_of_cover, axis=1)
    health["stock_status"] = health.apply(_status, axis=1)
    health["suggested_reorder_qty"] = health.apply(_suggested_reorder, axis=1)
    health["stock_value_retail"] = (health["stock_qty"] * health["unit_price"]).round(2)
    health["stock_value_cost"] = (health["stock_qty"] * health["unit_cost"]).round(2)
    health["data_source"] = health["is_sample"].map(
        lambda x: "Sample" if int(x) == 1 else "Live Entry"
    )

    if "product_id" in health.columns:
        health = health.drop(columns=["product_id"])

    status_rank = {"Out of Stock": 0, "Low Stock": 1, "Healthy": 2}
    health["_rank"] = health["stock_status"].map(status_rank)
    health = health.sort_values(["_rank", "stock_qty", "name"]).drop(columns=["_rank"])
    return health.reset_index(drop=True)


def simulate_reorder(
    current_stock: int,
    reorder_qty: int,
    avg_daily_sales: float,
    demand_multiplier: float = 1.0,
    lead_time_days: int = 3,
    unit_cost: float = 0.0,
    unit_price: float = 0.0,
    today: date | None = None,
) -> dict[str, Any]:
    """Estimate how long stock lasts after a proposed reorder (deterministic model)."""
    ref_today = today or date.today()
    current_stock_i = max(int(current_stock), 0)
    reorder_qty_i = max(int(reorder_qty), 0)
    lead_time_i = max(int(lead_time_days), 0)
    adjusted_demand = round(max(float(avg_daily_sales), 0.0) * max(float(demand_multiplier), 0.0), 4)

    estimated_reorder_cost = round(reorder_qty_i * max(float(unit_cost), 0.0), 2)
    estimated_revenue_potential = round(reorder_qty_i * max(float(unit_price), 0.0), 2)

    if adjusted_demand <= 0:
        return {
            "sufficient_data": False,
            "message": (
                "Insufficient sales history (or 0 demand rate) to estimate days of cover. "
                "Try entering a manual daily demand assumption."
            ),
            "adjusted_daily_demand": 0.0,
            "current_days_left": None,
            "stock_at_arrival": current_stock_i,
            "projected_stock_after_arrival": current_stock_i + reorder_qty_i,
            "total_days_lasts": None,
            "days_after_arrival": None,
            "stockout_during_lead_time": False,
            "estimated_stockout_date": None,
            "estimated_reorder_cost": estimated_reorder_cost,
            "estimated_revenue_potential": estimated_revenue_potential,
            "timeline_df": pd.DataFrame(),
        }

    current_days_left = current_stock_i / adjusted_demand
    stockout_during_lead_time = lead_time_i > 0 and current_stock_i < (adjusted_demand * lead_time_i)
    stock_at_arrival = max(current_stock_i - (adjusted_demand * lead_time_i), 0.0)
    projected_stock_after_arrival = stock_at_arrival + reorder_qty_i
    days_after_arrival = projected_stock_after_arrival / adjusted_demand
    total_days_lasts = lead_time_i + days_after_arrival
    stockout_date = ref_today + timedelta(days=int(round(total_days_lasts)))

    # Build day-by-day projected stock curve for plotting (cap at 120 days for clean chart)
    horizon_days = min(max(int(total_days_lasts) + 5, lead_time_i + 15, 20), 120)
    rows: list[dict[str, Any]] = []
    stock_sim = float(current_stock_i)
    baseline_sim = float(current_stock_i)

    for day_idx in range(horizon_days + 1):
        sim_date = ref_today + timedelta(days=day_idx)
        if day_idx > 0:
            stock_sim = max(stock_sim - adjusted_demand, 0.0)
            baseline_sim = max(baseline_sim - adjusted_demand, 0.0)
            if day_idx == lead_time_i and reorder_qty_i > 0:
                stock_sim += reorder_qty_i
        elif lead_time_i == 0 and reorder_qty_i > 0:
            stock_sim += reorder_qty_i

        rows.append(
            {
                "day": day_idx,
                "date": sim_date,
                "with_reorder": round(stock_sim, 1),
                "without_reorder": round(baseline_sim, 1),
            }
        )

    return {
        "sufficient_data": True,
        "message": "Estimate assumes constant daily demand at the adjusted rate.",
        "adjusted_daily_demand": round(adjusted_demand, 2),
        "current_days_left": round(current_days_left, 1),
        "stock_at_arrival": round(stock_at_arrival, 1),
        "projected_stock_after_arrival": round(projected_stock_after_arrival, 1),
        "total_days_lasts": round(total_days_lasts, 1),
        "days_after_arrival": round(days_after_arrival, 1),
        "stockout_during_lead_time": bool(stockout_during_lead_time),
        "estimated_stockout_date": stockout_date,
        "estimated_reorder_cost": estimated_reorder_cost,
        "estimated_revenue_potential": estimated_revenue_potential,
        "timeline_df": pd.DataFrame(rows),
    }


def build_data_context(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    lookback_days: int = 30,
) -> dict[str, Any]:
    """Create a compact, accurate JSON-serializable snapshot for Gemini prompts."""
    kpis = compute_kpis(products_df, sales_df)
    cat_df = category_revenue_summary(sales_df)
    top_df = top_products_summary(sales_df, top_n=10)
    health_df = compute_inventory_health(products_df, sales_df, lookback_days=lookback_days)

    if sales_df.empty:
        date_range = {"min_date": None, "max_date": None}
        payment_breakdown: list[dict[str, Any]] = []
    else:
        date_range = {
            "min_date": str(sales_df["sale_date"].min()),
            "max_date": str(sales_df["sale_date"].max()),
        }
        pay_df = (
            sales_df.groupby("payment_method", as_index=False)
            .agg(orders=("id", "count"), revenue=("total_amount", "sum"))
            .sort_values("revenue", ascending=False)
        )
        pay_df["revenue"] = pay_df["revenue"].round(2)
        payment_breakdown = pay_df.to_dict(orient="records")

    def _clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
        if df.empty:
            return []
        return [
            {k: (None if pd.isna(v) else v) for k, v in row.items()}
            for row in df.to_dict(orient="records")
        ]

    low_or_out = (
        _clean_records(
            health_df[health_df["stock_status"].isin(["Out of Stock", "Low Stock"])][
                [
                    "sku",
                    "name",
                    "category",
                    "stock_qty",
                    "reorder_level",
                    "avg_daily_sales",
                    "days_of_cover_estimate",
                    "stock_status",
                    "suggested_reorder_qty",
                    "unit_cost",
                ]
            ]
        )
        if not health_df.empty
        else []
    )

    zero_sales_products = (
        _clean_records(
            health_df[health_df["units_sold_window"] == 0][
                ["sku", "name", "category", "stock_qty", "unit_price"]
            ]
        )
        if not health_df.empty
        else []
    )

    all_products_summary = (
        _clean_records(
            health_df[
                [
                    "sku",
                    "name",
                    "category",
                    "unit_price",
                    "unit_cost",
                    "stock_qty",
                    "reorder_level",
                    "stock_status",
                    "units_sold_window",
                    "revenue_window",
                    "avg_daily_sales",
                    "days_of_cover_estimate",
                ]
            ]
        )
        if not health_df.empty
        else []
    )

    return {
        "currency": "INR",
        "lookback_days_for_velocity": lookback_days,
        "sales_date_range": date_range,
        "contains_sample_data": bool(
            kpis["sample_sales_count"] > 0 or kpis["sample_products_count"] > 0
        ),
        "kpis": kpis,
        "category_performance": cat_df.round(2).to_dict(orient="records"),
        "top_products_all_time": top_df.to_dict(orient="records"),
        "payment_method_breakdown": payment_breakdown,
        "low_and_out_of_stock_items": low_or_out,
        "zero_sales_in_lookback_window": zero_sales_products,
        "all_products_inventory_and_velocity": all_products_summary,
        "data_limitations": [
            "No customer contact info, demographics, or loyalty history is stored.",
            "No marketing/ad spend, store footfall, or competitor pricing data is stored.",
            "No supplier lead-time actuals, returns/refunds, or tax breakdown is stored.",
            "Days of cover and gross profit are estimates based on recorded unit cost and average daily sales.",
        ],
    }


def prepare_sales_report_df(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Format sales DataFrame cleanly for CSV export."""
    if sales_df.empty:
        return pd.DataFrame()
    out = sales_df.copy()
    out["data_source"] = out["is_sample"].map(
        lambda x: "Sample" if int(x) == 1 else "Live Entry"
    )
    cols = [
        "id",
        "sale_date",
        "sku",
        "product_name",
        "category",
        "quantity",
        "unit_price",
        "total_amount",
        "customer_name",
        "payment_method",
        "notes",
        "data_source",
    ]
    return out[cols].rename(
        columns={
            "id": "Order_ID",
            "sale_date": "Sale_Date",
            "sku": "SKU",
            "product_name": "Product_Name",
            "category": "Category",
            "quantity": "Quantity",
            "unit_price": "Unit_Price_INR",
            "total_amount": "Total_Amount_INR",
            "customer_name": "Customer_Name",
            "payment_method": "Payment_Method",
            "notes": "Notes",
            "data_source": "Data_Source",
        }
    )


def prepare_inventory_report_df(health_df: pd.DataFrame) -> pd.DataFrame:
    """Format inventory health DataFrame cleanly for CSV export."""
    if health_df.empty:
        return pd.DataFrame()
    cols = [
        "sku",
        "name",
        "category",
        "stock_qty",
        "reorder_level",
        "stock_status",
        "unit_cost",
        "unit_price",
        "stock_value_cost",
        "stock_value_retail",
        "units_sold_window",
        "avg_daily_sales",
        "days_of_cover_estimate",
        "suggested_reorder_qty",
        "data_source",
    ]
    return health_df[cols].rename(
        columns={
            "sku": "SKU",
            "name": "Product_Name",
            "category": "Category",
            "stock_qty": "Current_Stock",
            "reorder_level": "Reorder_Level",
            "stock_status": "Stock_Status",
            "unit_cost": "Unit_Cost_INR",
            "unit_price": "Unit_Price_INR",
            "stock_value_cost": "Stock_Value_Cost_INR",
            "stock_value_retail": "Stock_Value_Retail_INR",
            "units_sold_window": "Units_Sold_Lookback",
            "avg_daily_sales": "Avg_Daily_Sales_Est",
            "days_of_cover_estimate": "Days_Of_Cover_Est",
            "suggested_reorder_qty": "Suggested_Reorder_Qty_Est",
            "data_source": "Data_Source",
        }
    )

