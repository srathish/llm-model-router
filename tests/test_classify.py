import unittest

from router.classify import (
    HeuristicClassifier,
    demands_json_schema,
    looks_like_greeting,
)
from router.request import Request


def _score(prompt, **kwargs):
    return HeuristicClassifier().score(Request(prompt=prompt, **kwargs)).score


class SignalTests(unittest.TestCase):
    def setUp(self):
        self.classifier = HeuristicClassifier()
        self.base = "please do the thing"
        self.base_score = _score(self.base)

    def test_empty_prompt_scores_zero(self):
        self.assertEqual(_score(""), 0.0)

    def test_length_signal_moves_score(self):
        long_prompt = " ".join(["word"] * 300)
        result = self.classifier.score(Request(prompt=long_prompt))
        self.assertGreater(result.signals["length"], 0.5)
        self.assertGreater(result.score, self.base_score)

    def test_code_fence_moves_score(self):
        prompt = self.base + "\n```python\nprint('hi')\n```"
        result = self.classifier.score(Request(prompt=prompt))
        self.assertEqual(result.signals["code"], 1.0)
        self.assertGreater(result.score, self.base_score)

    def test_reasoning_cue_moves_score(self):
        prompt = self.base + " explain why and prove it step by step"
        result = self.classifier.score(Request(prompt=prompt))
        self.assertGreater(result.signals["reasoning"], 0.0)
        self.assertGreater(result.score, self.base_score)

    def test_format_cue_moves_score(self):
        prompt = self.base + " return valid json only"
        result = self.classifier.score(Request(prompt=prompt))
        self.assertGreater(result.signals["format"], 0.0)
        self.assertGreater(result.score, self.base_score)

    def test_domain_cue_moves_score(self):
        prompt = self.base + " about kubernetes concurrency"
        result = self.classifier.score(Request(prompt=prompt))
        self.assertGreater(result.signals["domain"], 0.0)
        self.assertGreater(result.score, self.base_score)

    def test_score_stays_in_unit_interval(self):
        prompt = " ".join(["prove derive kubernetes json"] * 200) + "\n```code```"
        result = self.classifier.score(Request(prompt=prompt))
        self.assertGreaterEqual(result.score, 0.0)
        self.assertLessEqual(result.score, 1.0)

    def test_top_signal(self):
        result = self.classifier.score(Request(prompt="prove this theorem step by step"))
        self.assertEqual(result.top_signal(), "reasoning")


class DetectorTests(unittest.TestCase):
    def test_greeting_detection(self):
        for text in ["hi there", "good morning!", "hey, thanks", "hello", "thank you"]:
            self.assertTrue(looks_like_greeting(Request(prompt=text)), text)

    def test_non_greetings(self):
        for text in ["history of rome in detail", "help me refactor this module"]:
            self.assertFalse(looks_like_greeting(Request(prompt=text)), text)

    def test_json_schema_detection(self):
        req = Request(prompt="return json", system="conform to the schema")
        self.assertTrue(demands_json_schema(req))
        self.assertFalse(demands_json_schema(Request(prompt="write a poem")))


if __name__ == "__main__":
    unittest.main()
