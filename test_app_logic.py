"""Automated unit and integration tests for AI Retail Copilot."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import ai_service
import analytics
import database as db


class TestRetailCopilot(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_retail.db"
        db.init_db(db_path=self.db_path, seed_sample=True)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_sample_seed_and_status(self) -> None:
        products = db.get_products(self.db_path)
        sales = db.get_sales(self.db_path)
        status = db.get_sample_data_status(self.db_path)

        self.assertEqual(len(products), 12)
        self.assertGreater(len(sales), 150)
        self.assertEqual(status["sample_products"], 12)
        self.assertEqual(status["sample_sales"], len(sales))
        # Ensure we seeded out-of-stock and low-stock demo cases
        self.assertGreaterEqual((products["stock_qty"] == 0).sum(), 1)
        self.assertGreaterEqual((products["stock_qty"] <= products["reorder_level"]).sum(), 3)

    def test_add_product_and_validation(self) -> None:
        new_id = db.add_product(
            sku="el-999",
            name="Test Wireless Mouse",
            category="Electronics",
            unit_price=799.0,
            unit_cost=400.0,
            stock_qty=20,
            reorder_level=5,
            db_path=self.db_path,
        )
        self.assertGreater(new_id, 0)

        # Duplicate SKU rejected
        with self.assertRaises(db.ValidationError):
            db.add_product(
                sku="EL-999",
                name="Duplicate",
                category="Electronics",
                unit_price=500.0,
                unit_cost=200.0,
                stock_qty=10,
                reorder_level=2,
                db_path=self.db_path,
            )

        # Non-positive price rejected
        with self.assertRaises(db.ValidationError):
            db.add_product(
                sku="EL-998",
                name="Bad Price",
                category="Electronics",
                unit_price=0.0,
                unit_cost=100.0,
                stock_qty=5,
                reorder_level=1,
                db_path=self.db_path,
            )

    def test_record_sale_updates_stock_atomically(self) -> None:
        products_before = db.get_products(self.db_path)
        target = products_before[products_before["stock_qty"] >= 5].iloc[0]
        pid = int(target["id"])
        before_stock = int(target["stock_qty"])

        result = db.record_sale(
            product_id=pid,
            quantity=3,
            sale_date=date.today(),
            customer_name="Test Buyer",
            payment_method="UPI",
            db_path=self.db_path,
        )
        self.assertEqual(result["remaining_stock"], before_stock - 3)

        products_after = db.get_products(self.db_path)
        after_stock = int(products_after[products_after["id"] == pid].iloc[0]["stock_qty"])
        self.assertEqual(after_stock, before_stock - 3)

        # Attempt oversell must fail without modifying stock
        with self.assertRaises(db.InsufficientStockError):
            db.record_sale(
                product_id=pid,
                quantity=after_stock + 10,
                sale_date=date.today(),
                db_path=self.db_path,
            )

        products_final = db.get_products(self.db_path)
        final_stock = int(products_final[products_final["id"] == pid].iloc[0]["stock_qty"])
        self.assertEqual(final_stock, after_stock)

    def test_future_sale_date_rejected(self) -> None:
        target = db.get_products(self.db_path).iloc[0]
        with self.assertRaises(db.ValidationError):
            db.record_sale(
                product_id=int(target["id"]),
                quantity=1,
                sale_date=date.today() + timedelta(days=2),
                db_path=self.db_path,
            )

    def test_restock_product(self) -> None:
        out_item = db.get_products(self.db_path)
        out_item = out_item[out_item["stock_qty"] == 0].iloc[0]
        new_stock = db.restock_product(
            product_id=int(out_item["id"]),
            add_qty=15,
            new_reorder_level=6,
            db_path=self.db_path,
        )
        self.assertEqual(new_stock, 15)

    def test_analytics_and_reports(self) -> None:
        products = db.get_products(self.db_path)
        sales = db.get_sales(self.db_path)
        kpis = analytics.compute_kpis(products, sales)
        self.assertGreater(kpis["total_revenue"], 0)
        self.assertEqual(kpis["total_orders"], len(sales))

        health = analytics.compute_inventory_health(products, sales, lookback_days=30)
        self.assertEqual(len(health), len(products))
        self.assertIn("Out of Stock", health["stock_status"].values)

        sales_rep = analytics.prepare_sales_report_df(sales)
        inv_rep = analytics.prepare_inventory_report_df(health)
        self.assertIn("Data_Source", sales_rep.columns)
        self.assertIn("Days_Of_Cover_Est", inv_rep.columns)

        ctx = analytics.build_data_context(products, sales, lookback_days=30)
        self.assertTrue(ctx["contains_sample_data"])
        self.assertIn("data_limitations", ctx)
        # Ensure context sent to Gemini is strict JSON (no NaN values)
        import json
        json.dumps(ctx, allow_nan=False)

    def test_what_if_simulator(self) -> None:
        sim = analytics.simulate_reorder(
            current_stock=6,
            reorder_qty=30,
            avg_daily_sales=2.0,
            demand_multiplier=1.0,
            lead_time_days=4,
            unit_cost=100.0,
            unit_price=200.0,
            today=date(2026, 12, 23),
        )
        self.assertTrue(sim["sufficient_data"])
        self.assertTrue(sim["stockout_during_lead_time"])
        self.assertEqual(sim["stock_at_arrival"], 0.0)
        self.assertEqual(sim["projected_stock_after_arrival"], 30.0)
        self.assertEqual(sim["total_days_lasts"], 19.0)
        self.assertEqual(sim["estimated_reorder_cost"], 3000.0)

        sim_zero = analytics.simulate_reorder(
            current_stock=10,
            reorder_qty=20,
            avg_daily_sales=0.0,
        )
        self.assertFalse(sim_zero["sufficient_data"])
        self.assertIsNone(sim_zero["total_days_lasts"])

    def test_ai_unavailable_when_key_missing(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with mock.patch("ai_service.load_dotenv"):
                status = ai_service.get_ai_status()
                self.assertFalse(status["available"])
                ok, msg = ai_service.generate_business_advice({"kpis": {}})
                self.assertFalse(ok)
                self.assertIn("AI Unavailable", msg)

                ok_q, msg_q = ai_service.ask_business_data("Top product?", {"kpis": {}})
                self.assertFalse(ok_q)
                self.assertIn("AI Unavailable", msg_q)


if __name__ == "__main__":
    unittest.main()

