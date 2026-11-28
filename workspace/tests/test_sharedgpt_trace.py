import hashlib
import tempfile
import unittest

from experiment.prepare.build_sharedgpt_trace import prepare_sharedgpt_trace, build_trace_candidates, freeze_trace_targets
from experiment.prepare.validate_trace import validate_trace_rows


class _Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        self.assertions = (tokenize, add_generation_prompt)
        return [ord(char) for message in messages for char in message["content"]]


class SharedGPTTraceTests(unittest.TestCase):
    def _conversation(self, session_id="s1", turns=8, message_length=600):
        messages = []
        for index in range(turns):
            messages.extend([
                {"from": "human", "value": f"Q{index} " + "qwertyuiopasdfghjklzxcvbnm " * (message_length // 27)},
                {"from": "gpt", "value": f"A{index} " + "abcdefghijklmnopqrstuvwxyz " * (message_length // 26)},
            ])
        return {"id": session_id, "conversations": messages}

    def test_trace_filters_roles_and_generates_stable_token_hash(self):
        conversation = self._conversation()
        invalid = self._conversation("bad")
        invalid["conversations"][1]["from"] = "human"
        rows = prepare_sharedgpt_trace(
            [conversation, invalid],
            _Tokenizer(),
            samples_per_bucket=1,
            required_buckets=("8K-12K",),
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["sample_id"], row["request_id"])
        self.assertEqual(row["session_id"], "s1")
        self.assertIn("user: Q7", row["prompt_text"])
        self.assertNotIn("assistant: A7", row["prompt_text"])
        self.assertEqual(row["prompt_token_count"], len(row["prompt_token_ids"]))
        expected = hashlib.sha256(
            __import__("json").dumps(row["prompt_token_ids"], separators=(",", ":")).encode("ascii")
        ).hexdigest()
        self.assertEqual(row["prompt_token_ids_sha256"], expected)

    def test_target_ids_must_exist_in_selected_candidates(self):
        with self.assertRaisesRegex(ValueError, "target session"):
            prepare_sharedgpt_trace(
                [self._conversation()], _Tokenizer(), target_session_ids={"missing"},
                samples_per_bucket=1, required_buckets=("8K-12K",),
            )

    def test_validate_trace_rejects_duplicate_ids_bad_arrival_and_hash(self):
        row = {"sample_id": "s1", "request_id": "r1", "session_id": "s1", "arrival_index": 0,
               "prompt_text": "hello", "prompt_token_ids": [1, 2],
               "prompt_token_ids_sha256": hashlib.sha256(b"[1,2]").hexdigest()}
        validate_trace_rows([row], expected_sessions=1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_trace_rows([row, {**row, "arrival_index": 1}], expected_sessions=2)
        with self.assertRaisesRegex(ValueError, "arrival"):
            validate_trace_rows([{**row, "arrival_index": 1}, {**row, "request_id": "r2", "sample_id": "s2", "session_id": "s2", "arrival_index": 1}], expected_sessions=2)
        with self.assertRaisesRegex(ValueError, "hash"):
            validate_trace_rows([{**row, "prompt_token_ids_sha256": "0" * 64}])

    def test_freeze_trace_targets_is_stable_and_rejects_cross_trace_conflicts(self):
        import json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"sample_id": f"s{i}", "request_id": f"r{i}", "session_id": f"s{i}",
                     "arrival_index": i, "prompt_text": f"p{i}", "prompt_token_ids": [i],
                     "prompt_token_ids_sha256": hashlib.sha256(f"[{i}]".encode()).hexdigest()} for i in range(3)]
            candidates = root / "candidates.jsonl"
            candidates.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            target_ids = root / "targets.json"
            target_ids.write_text(json.dumps(["s1"]), encoding="utf-8")
            bg = root / "bg.jsonl"
            target = root / "target.jsonl"
            result = freeze_trace_targets(candidates, target_ids, bg, target)
            self.assertEqual(result["target_count"], 1)
            self.assertEqual(json.loads(target.read_text())["session_id"], "s1")

