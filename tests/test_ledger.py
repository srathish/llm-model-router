import unittest
from pathlib import Path

from router.ledger import Ledger, PriceBook

CONFIG = Path(__file__).resolve().parent.parent / "config" / "pricing.json"


class PriceBookTests(unittest.TestCase):
    def setUp(self):
        self.prices = PriceBook.load(CONFIG)

    def test_cost_math(self):
        # 1M input + 1M output on haiku at $1 / $5 per 1M tokens = $6.00.
        cost = self.prices.cost("claude-haiku-4-5-20251001", 1_000_000, 1_000_000)
        self.assertAlmostEqual(cost, 6.00, places=6)

    def test_baseline_model(self):
        self.assertEqual(self.prices.baseline_model, "claude-opus-4-8")


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = Ledger(PriceBook.load(CONFIG))

    def test_records_per_tier(self):
        self.ledger.record(
            model="claude-haiku-4-5-20251001",
            tier="small",
            input_tokens=1_000_000,
            output_tokens=1_000_000,
        )
        usage = self.ledger.usage_for("small")
        self.assertEqual(usage.requests, 1)
        self.assertEqual(usage.input_tokens, 1_000_000)
        self.assertAlmostEqual(usage.cost, 6.00, places=6)

    def test_savings_vs_baseline(self):
        # Same 1M/1M tokens: haiku actual $6, opus baseline $30 -> save $24.
        self.ledger.record(
            model="claude-haiku-4-5-20251001",
            tier="small",
            input_tokens=1_000_000,
            output_tokens=1_000_000,
        )
        self.assertAlmostEqual(self.ledger.actual_cost, 6.00, places=6)
        self.assertAlmostEqual(self.ledger.baseline_cost, 30.00, places=6)
        self.assertAlmostEqual(self.ledger.savings, 24.00, places=6)
        self.assertAlmostEqual(self.ledger.savings_pct, 80.0, places=6)

    def test_premium_request_yields_no_savings(self):
        self.ledger.record(
            model="claude-opus-4-8",
            tier="large",
            input_tokens=500_000,
            output_tokens=200_000,
        )
        self.assertAlmostEqual(self.ledger.actual_cost, self.ledger.baseline_cost, places=6)
        self.assertAlmostEqual(self.ledger.savings, 0.0, places=6)

    def test_savings_pct_zero_when_empty(self):
        self.assertEqual(self.ledger.savings_pct, 0.0)


if __name__ == "__main__":
    unittest.main()
