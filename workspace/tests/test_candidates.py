import tempfile
import unittest
from pathlib import Path

from experiment.prepare.build_candidates import (
    normalize_longbench,
    normalize_qrecc,
    normalize_topiocqa,
    write_candidate_jsonl,
)


class CandidateTests(unittest.TestCase):
    def test_topiocqa_normalizes_identity_and_empty_history(self):
        row = normalize_topiocqa([{
            "Context": [], "Conversation_no": 3, "Turn_no": 2,
            "Question": "What happened?", "Answer": "An event.",
        }])[0]
        self.assertEqual(row["sample_id"], "topiocqa-3-2")
        self.assertEqual(row["session_id"], "topiocqa-3")
        self.assertEqual(row["checkpoint_id"], "turn-2")
        self.assertEqual(row["history_dependency_labels"], ["none"])

    def test_qrecc_prefers_rewrite_and_preserves_history(self):
        row = normalize_qrecc([{
            "Context": ["Earlier question"], "Conversation_no": "1", "Turn_no": "2",
            "Question": "Q", "Rewrite": "R", "Answer": "A",
        }])[0]
        self.assertEqual(row["prompt"], "R")
        self.assertEqual(row["history"], ["Earlier question"])
        self.assertEqual(row["history_dependency_labels"], ["conversation_history"])

    def test_longbench_requires_id_and_answer(self):
        row = normalize_longbench([{
            "input": "Who?", "context": "Ada", "answers": ["Ada"],
            "dataset": "hotpotqa", "_id": "lb-1",
        }])[0]
        self.assertEqual(row["dataset"], "longbench-hotpotqa")
        self.assertEqual(row["session_id"], "longbench-hotpotqa-lb-1")
        with self.assertRaises(ValueError):
            normalize_longbench([{**{
                "input": "Who?", "context": "Ada", "answers": [], "dataset": "hotpotqa"
            }, "_id": "lb-2"}])

    def test_candidate_jsonl_sort_is_input_order_independent(self):
        rows = normalize_topiocqa([
            {"Context": [], "Conversation_no": "2", "Turn_no": "1", "Question": "B", "Answer": "b"},
            {"Context": [], "Conversation_no": "1", "Turn_no": "1", "Question": "A", "Answer": "a"},
        ])
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "a.jsonl"
            second = Path(directory) / "b.jsonl"
            self.assertEqual(write_candidate_jsonl(rows, first), write_candidate_jsonl(reversed(rows), second))
            self.assertEqual(first.read_bytes(), second.read_bytes())
