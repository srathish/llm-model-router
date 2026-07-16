import unittest
from pathlib import Path

from router.classify import HeuristicClassifier
from router.cli import _load_requests, render_report
from router.client import MockClient
from router.ledger import Ledger, PriceBook
from router.policy import TierConfig
from router.request import Request
from router.router import Router
from router.shadow import ShadowSampler

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"
TRAFFIC = ROOT / "examples" / "traffic.jsonl"


def build_router():
    tiers = TierConfig.load(CONFIG / "tiers.json")
    prices = PriceBook.load(CONFIG / "pricing.json")
    client = MockClient()
    ledger = Ledger(prices)
    shadow = ShadowSampler(
        client=client,
        premium_model=tiers.top.model,
        premium_tier=tiers.top.name,
        sample_rate=0.3,
        seed=1234,
    )
    router = Router(
        tiers=tiers,
        classifier=HeuristicClassifier(),
        client=client,
        ledger=ledger,
        shadow=shadow,
    )
    return router, tiers, ledger, shadow


class EndToEndTests(unittest.TestCase):
    def test_execute_meters_and_shadow_samples(self):
        router, tiers, ledger, shadow = build_router()
        requests = [
            Request(prompt="hi there", category="greeting"),
            Request(prompt="explain the trade-offs step by step and prove it",
                    category="reasoning"),
            Request(prompt="do a task", category="tooluse", tools=True),
        ]
        for request in requests:
            router.execute(request)

        self.assertEqual(ledger.requests, 3)
        self.assertGreater(ledger.actual_cost, 0.0)
        # The greeting is cheaper than premium, so there must be some savings.
        self.assertGreater(ledger.savings, 0.0)
        # The tool request is forced to premium and is not shadow-eligible.
        self.assertEqual(shadow.eligible, 2)

    def test_routing_of_known_requests(self):
        router, _, _, _ = build_router()
        self.assertEqual(router.route(Request(prompt="hi there")).tier, "small")
        self.assertEqual(
            router.route(Request(prompt="anything", tools=True)).tier, "large"
        )

    def test_simulate_on_example_fixture(self):
        router, tiers, ledger, shadow = build_router()
        requests = _load_requests(TRAFFIC)
        self.assertEqual(len(requests), 30)
        for request in requests:
            router.execute(request)

        self.assertEqual(ledger.requests, 30)
        self.assertGreater(ledger.savings, 0.0)
        self.assertGreater(ledger.savings_pct, 0.0)
        self.assertGreater(shadow.eligible, 0)

        report = render_report(router, tiers, ledger, shadow)
        self.assertIn("simulation report", report)
        self.assertIn("Savings", report)
        self.assertIn("Shadow quality checks", report)

    def test_deterministic_report(self):
        # Two identical runs must produce byte-identical reports.
        reports = []
        for _ in range(2):
            router, tiers, ledger, shadow = build_router()
            for request in _load_requests(TRAFFIC):
                router.execute(request)
            reports.append(render_report(router, tiers, ledger, shadow))
        self.assertEqual(reports[0], reports[1])


if __name__ == "__main__":
    unittest.main()
