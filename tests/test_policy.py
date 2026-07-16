import unittest
from pathlib import Path

from router.classify import Difficulty
from router.policy import TierConfig
from router.request import Request

CONFIG = Path(__file__).resolve().parent.parent / "config" / "tiers.json"


def _difficulty(score):
    return Difficulty(score=score, signals={})


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.tiers = TierConfig.load(CONFIG)

    def _decide(self, request, score):
        return self.tiers.decide(request, _difficulty(score))

    def test_low_score_routes_small(self):
        decision = self._decide(Request(prompt="quick question"), 0.10)
        self.assertEqual(decision.tier, "small")
        self.assertEqual(decision.model, "claude-haiku-4-5-20251001")

    def test_mid_score_routes_medium(self):
        decision = self._decide(Request(prompt="explain the trade-offs"), 0.50)
        self.assertEqual(decision.tier, "medium")
        self.assertEqual(decision.model, "claude-sonnet-5")

    def test_high_score_routes_large(self):
        decision = self._decide(Request(prompt="prove this theorem"), 0.90)
        self.assertEqual(decision.tier, "large")
        self.assertEqual(decision.model, "claude-opus-4-8")

    def test_boundary_goes_to_lower_tier(self):
        # A score at a tier's max_score stays in that tier (inclusive).
        boundary = self.tiers.bottom.max_score
        self.assertEqual(self._decide(Request(prompt="x"), boundary).tier, "small")
        self.assertEqual(
            self._decide(Request(prompt="x"), boundary + 0.01).tier, "medium"
        )

    def test_tools_override_forces_large(self):
        decision = self._decide(Request(prompt="do a small thing", tools=True), 0.05)
        self.assertEqual(decision.tier, "large")
        self.assertIn("tool use", decision.rationale)

    def test_json_schema_override_forces_large(self):
        req = Request(prompt="extract fields", system="return valid json schema")
        decision = self._decide(req, 0.05)
        self.assertEqual(decision.tier, "large")
        self.assertIn("JSON-schema", decision.rationale)

    def test_greeting_override_forces_small(self):
        decision = self._decide(Request(prompt="hi there"), 0.02)
        self.assertEqual(decision.tier, "small")
        self.assertIn("greeting", decision.rationale)

    def test_greeting_override_gated_on_low_score(self):
        # A greeting-prefixed but genuinely hard request is not downgraded.
        decision = self._decide(Request(prompt="hi, prove Fermat's theorem"), 0.90)
        self.assertEqual(decision.tier, "large")

    def test_tools_beat_greeting(self):
        decision = self._decide(Request(prompt="hi", tools=True), 0.02)
        self.assertEqual(decision.tier, "large")

    def test_token_budget_bumps_tier(self):
        # ~70k chars -> ~17.5k estimated tokens, over the small tier's 16k cap.
        big = Request(prompt="a" * 70000)
        decision = self._decide(big, 0.05)
        self.assertEqual(decision.tier, "medium")
        self.assertIn("input tokens require", decision.rationale)


if __name__ == "__main__":
    unittest.main()
