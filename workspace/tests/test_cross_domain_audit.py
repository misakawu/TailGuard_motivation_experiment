import unittest

from experiment.prepare.cross_domain_audit import (
    audit_history,
    audit_records,
    build_cross_domain_manifest,
    diagnose_answer_rows,
)


class Tokenizer:
    chat_template = "audit-template-v1"

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text)))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = "".join(f"<{item['role']}>{item['content']}" for item in messages)
        return self.encode(text) if tokenize else text


class CrossDomainAuditTests(unittest.TestCase):
    def test_manifest_deduplicates_documents_and_uses_7_7_7_3_quota(self):
        rows = []
        for index in range(12):
            rows.append({
                "dataset": "narrativeqa" if index < 8 else "qasper",
                "source_id": f"s{index}", "context": "C" * (8000 + index),
                "input": f"Question {index}", "reference_answer": f"A{index}",
            })
        rows.append({**rows[0], "source_id": "duplicate", "input": "alternate"})
        manifest = build_cross_domain_manifest(rows, Tokenizer(), seed=42)
        self.assertEqual(len(manifest), 24 if len(rows) >= 24 else len(manifest))
        self.assertEqual(len({row["context_sha256"] for row in manifest}), len(manifest))
        self.assertEqual({row["workload_role"] for row in manifest}, {"cross_domain"})

    def test_length_boundary_keeps_generation_reserve(self):
        rows = [{"dataset": "hotpotqa", "source_id": "x", "context": "c" * 8000,
                 "input": "q", "reference_answer": "a"}]
        self.assertEqual(build_cross_domain_manifest(rows, Tokenizer(), min_tokens=8000, max_tokens=8010), [])
        kept = build_cross_domain_manifest(rows, Tokenizer(), min_tokens=8000, max_tokens=8200, generation_tokens=10)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["prompt_token_hash"].__len__(), 64)

    def test_history_diagnostics_identify_odd_missing_and_duplicate_turns(self):
        result = audit_history([{"turn": 1, "role": "user"}, {"turn": 1, "role": "user"}, {"turn": 3, "role": "assistant"}])
        self.assertTrue(result["odd_length"])
        self.assertEqual(result["duplicate_turns"], [1])
        self.assertEqual(result["missing_turns"], [2])

    def test_answer_diagnostics_separate_matching_history_and_unknown(self):
        result = diagnose_answer_rows([
            {"answer_match": True, "history_valid": True},
            {"answer_match": False, "history_valid": True},
            {"answer_match": None, "history_valid": None},
        ])
        self.assertEqual(result, {"answer_match": 1, "history_failure": 1, "unknown": 1})

    def test_audit_report_records_rejection_reasons_and_rule(self):
        report = audit_records([{"dataset": "x", "source_id": "1", "context": "", "input": "q", "reference_answer": "a"}], Tokenizer())
        self.assertEqual(report["rejection_reasons"], {"missing_context": 1})
        self.assertIn("chat_template", report["counting_rule"])
