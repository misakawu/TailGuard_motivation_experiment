import hashlib
import unittest

from experiment.prepare.build_sharedgpt_trace import prepare_sharedgpt_trace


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

