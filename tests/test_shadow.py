import unittest

from router.client import LLMResponse
from router.policy import Decision
from router.request import Request
from router.shadow import ShadowSampler, jaccard_similarity


class StubClient:
    """Returns a fixed premium answer and counts calls."""

    name = "stub"

    def __init__(self, answer="alpha beta gamma delta"):
        self.answer = answer
        self.calls = 0

    def complete(self, prompt, *, model, system=None, max_tokens=None):
        self.calls += 1
        return LLMResponse(text=self.answer, model=model, input_tokens=1, output_tokens=1)


def _decision(tier="small"):
    return Decision(model="m", tier=tier, score=0.1, rationale="")


def _sampler(client=None, **kwargs):
    return ShadowSampler(
        client=client or StubClient(),
        premium_model="claude-opus-4-8",
        premium_tier="large",
        **kwargs,
    )


class SimilarityTests(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(jaccard_similarity("a b c", "a b c"), 1.0)

    def test_disjoint(self):
        self.assertEqual(jaccard_similarity("a b c", "x y z"), 0.0)

    def test_partial(self):
        self.assertAlmostEqual(jaccard_similarity("a b c d", "a b x y"), 2 / 6)

    def test_both_empty(self):
        self.assertEqual(jaccard_similarity("", ""), 1.0)


class SamplingTests(unittest.TestCase):
    def test_premium_tier_is_not_eligible(self):
        sampler = _sampler(client=StubClient(), seed=1)
        result = sampler.consider(Request(prompt="x"), _decision("large"), "answer")
        self.assertIsNone(result)
        self.assertEqual(sampler.eligible, 0)

    def test_sampling_is_deterministic_with_seed(self):
        def pattern(seed):
            sampler = _sampler(client=StubClient(), sample_rate=0.5, seed=seed)
            picks = []
            for i in range(40):
                res = sampler.consider(Request(prompt=f"req {i}"), _decision("small"), "x")
                picks.append(res.sampled)
            return picks, sampler.sampled

        first, count_a = pattern(99)
        second, count_b = pattern(99)
        self.assertEqual(first, second)
        self.assertEqual(count_a, count_b)
        self.assertEqual(sum(first), count_a)
        # ~50% of 40 sampled, allowing for seeded variance.
        self.assertTrue(8 <= count_a <= 32)

    def test_different_seeds_differ(self):
        def picks(seed):
            sampler = _sampler(client=StubClient(), sample_rate=0.5, seed=seed)
            return [
                sampler.consider(Request(prompt=f"r{i}"), _decision("small"), "x").sampled
                for i in range(40)
            ]

        self.assertNotEqual(picks(1), picks(2))

    def test_full_sampling_visits_every_eligible(self):
        sampler = _sampler(client=StubClient(), sample_rate=1.0, seed=7)
        for i in range(10):
            sampler.consider(Request(prompt=f"r{i}"), _decision("medium"), "x")
        self.assertEqual(sampler.eligible, 10)
        self.assertEqual(sampler.sampled, 10)


class DisagreementTests(unittest.TestCase):
    def test_agreement_and_disagreement_accounting(self):
        client = StubClient(answer="alpha beta gamma")
        sampler = _sampler(client=client, sample_rate=1.0, threshold=0.6, seed=3)

        # Primary matches premium -> agree.
        sampler.consider(
            Request(prompt="q1", category="extraction"),
            _decision("small"),
            "alpha beta gamma",
        )
        # Primary disjoint from premium -> disagree.
        sampler.consider(
            Request(prompt="q2", category="reasoning"),
            _decision("small"),
            "totally different words here",
        )
        self.assertEqual(sampler.sampled, 2)
        self.assertEqual(sampler.disagreements, 1)
        self.assertAlmostEqual(sampler.disagreement_rate, 0.5)

        cats = {c.category: c for c in sampler.categories()}
        self.assertEqual(cats["extraction"].disagreements, 0)
        self.assertEqual(cats["reasoning"].disagreements, 1)
        self.assertAlmostEqual(cats["reasoning"].disagreement_rate, 1.0)

    def test_judge_can_rescue_a_low_similarity_pair(self):
        client = StubClient(answer="alpha beta gamma")
        judged = ShadowSampler(
            client=client,
            premium_model="claude-opus-4-8",
            premium_tier="large",
            sample_rate=1.0,
            threshold=0.6,
            seed=3,
            judge=lambda req, primary, premium: True,  # always agree
        )
        judged.consider(Request(prompt="q"), _decision("small"), "no overlap at all")
        self.assertEqual(judged.disagreements, 0)


if __name__ == "__main__":
    unittest.main()
