import math
import unittest

from experiment.ppl import ReferenceTokenProcessor


class ReferenceProcessorTests(unittest.TestCase):
    def test_target_eos_does_not_stop(self):
        processor = ReferenceTokenProcessor([2, 0, 3], context_tokens=4)
        self.assertEqual(processor.target_ids, [2, 0, 3])
        self.assertEqual(processor.result(), (0.0, 0))

    def test_nonfinite_nll_is_failure(self):
        processor = ReferenceTokenProcessor([1], context_tokens=2)
        with self.assertRaises(ValueError):
            processor([[4, 5]], [[float("nan"), 0.0]])

from experiment.ppl import aggregate_ppl, compute_ppl, compute_token_nll, score_reference_ppl


class _Output:
    def __init__(self, logits):
        self.logits = logits


class _Model:
    def __init__(self, logits):
        self.logits = logits

    def __call__(self, input_ids, attention_mask=None):
        return _Output(self.logits)


class PplTests(unittest.TestCase):
    def test_known_logits_and_mask(self):
        logits = [[[math.log(0.8), math.log(0.2)], [math.log(0.25), math.log(0.75)]]]
        nll, count = compute_token_nll(logits, [[0, 1]], [[1, 0]])
        self.assertAlmostEqual(nll, -math.log(0.8), places=6)
        self.assertEqual(count, 1)

    def test_rejects_nonfinite_logits_and_empty_ppl(self):
        with self.assertRaises(ValueError):
            compute_token_nll([[[float("nan")]]], [[0]], [[1]])
        self.assertIsNone(compute_ppl(0.0, 0))

    def test_scores_only_reference_tokens_after_context(self):
        # Position 0 predicts token 1, position 1 predicts token 2.
        logits = [[[0.0, math.log(0.9), math.log(0.1)], [0.0, math.log(0.1), math.log(0.9)], [0.0, 0.0, 0.0]]]
        result = score_reference_ppl(_Model(logits), [[0, 1, 2]], 1)
        self.assertEqual(result["token_count"], 2)
        self.assertEqual(result["target_start"], 1)

    def test_aggregate_weights_by_token_count(self):
        rows = [
            {"sample_id": "a", "nll_sum": math.log(2), "token_count": 1, "ppl": 2.0},
            {"sample_id": "b", "nll_sum": math.log(16), "token_count": 4, "ppl": 4.0},
        ]
        result = aggregate_ppl(rows)
        self.assertEqual(result["token_count"], 5)
        self.assertAlmostEqual(result["ppl"], 32 ** (1 / 5), places=6)
        self.assertEqual(result["sample_count"], 2)

