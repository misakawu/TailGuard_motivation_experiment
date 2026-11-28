import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment.prepare.build_manifest import build_manifest, select_candidates, write_manifest
from experiment.prepare.render_prompt import render_prompt


class _Tokenizer:
    chat_template = "unit-template-v1"

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return self.encode(text) if tokenize else text


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "sample_id": "s1",
            "dataset": "topiocqa",
            "session_id": "session-1",
            "checkpoint_id": "checkpoint-1",
            "prompt": "Who was mentioned?",
            "reference_answer": "Ada",
            "evidence_turns": [1],
            "history_dependency_labels": ["coreference"],
        }

    def test_manifest_rejects_duplicate_samples(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_manifest([self.row, self.row], _Tokenizer())

    def test_manifest_requires_reference_fields(self):
        with self.assertRaisesRegex(ValueError, "reference_answer"):
            build_manifest([{key: value for key, value in self.row.items() if key != "reference_answer"}], _Tokenizer())

    def test_manifest_rejects_empty_prompt_or_history_labels(self):
        with self.assertRaisesRegex(ValueError, "prompt"):
            build_manifest([{**self.row, "prompt": "  "}], _Tokenizer())
        with self.assertRaisesRegex(ValueError, "history_dependency_labels"):
            build_manifest([{**self.row, "history_dependency_labels": []}], _Tokenizer())

    def test_manifest_token_hash_is_stable(self):
        first = build_manifest([self.row], _Tokenizer())
        second = build_manifest([self.row], _Tokenizer())
        self.assertEqual(first, second)
        self.assertEqual(first[0]["prompt_token_count"], len(first[0]["prompt_text"]))
        self.assertEqual(len(first[0]["prompt_token_ids_sha256"]), 64)

    def test_frozen_manifest_bytes_and_hash_are_stable(self):
        rows = build_manifest([self.row], _Tokenizer())
        with TemporaryDirectory() as directory:
            first_path = Path(directory) / "first.jsonl"
            second_path = Path(directory) / "second.jsonl"
            first_hash = write_manifest(rows, first_path)
            second_hash = write_manifest(rows, second_path)
            self.assertEqual(first_path.read_bytes(), second_path.read_bytes())
            self.assertEqual(first_hash, second_hash)

    def test_candidate_selection_caps_sessions_and_checkpoints_deterministically(self):
        candidates = [
            {"dataset": "topiocqa", "session_id": session, "checkpoint_id": str(checkpoint),
             "sample_id": f"{session}-{checkpoint}", "prompt_token_count": checkpoint * 1000}
            for session in ("s2", "s1") for checkpoint in range(5)
        ]
        selected = select_candidates(
            candidates,
            max_sessions={"topiocqa": 1},
            max_checkpoints={"topiocqa": 3},
        )
        self.assertEqual([row["sample_id"] for row in selected], ["s1-0", "s1-1", "s1-2"])

    def test_history_is_rendered_into_prompt_and_counted_separately(self):
        row = {**self.row, "prompt": "Who was mentioned?", "history": ["Earlier Ada was discussed."]}
        result = build_manifest([row], _Tokenizer())[0]
        self.assertIn("Earlier Ada was discussed.", result["prompt_text"])
        self.assertIn("Who was mentioned?", result["prompt_text"])
        self.assertGreater(result["history_token_count"], 0)
        self.assertGreater(result["prompt_token_count"], result["history_token_count"])

    def test_prompt_rendering_is_byte_stable_and_fingerprint_is_recorded(self):
        source = {**self.row, "history": ["Earlier Ada was discussed."]}
        first = render_prompt(source, _Tokenizer())
        second = render_prompt(source, _Tokenizer())
        self.assertEqual(first, second)
        self.assertEqual(len(first["prompt_token_ids_sha256"]), 64)
        self.assertTrue(first["chat_template_fingerprint"])

    def test_manifest_rejects_malformed_history_and_empty_question(self):
        with self.assertRaisesRegex(ValueError, "history"):
            build_manifest([{**self.row, "history": "not-a-list"}], _Tokenizer())
        with self.assertRaisesRegex(ValueError, "prompt"):
            build_manifest([{**self.row, "prompt": "", "history": []}], _Tokenizer())

